"""
Rookie Pass — Razorpay payment routes
======================================
Three endpoints:
  POST /orders                — create a Razorpay order, persist to Supabase
  POST /webhooks/razorpay     — verify signature, call grant_access()
  GET  /orders/{id}/status    — return DB status; self-heals missed webhooks
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel

# ── Config ─────────────────────────────────────────────────────────────────────
RZP_KEY_ID      = os.environ.get("RAZORPAY_KEY_ID",      "rzp_live_TjpVOv7iwJP6Mj")
RZP_KEY_SECRET  = os.environ.get("RAZORPAY_KEY_SECRET",  "LoI4wu4B0zn6ZvVMxVzx6qS8")
WEBHOOK_SECRET  = os.environ.get("RAZORPAY_WEBHOOK_SECRET", RZP_KEY_SECRET)

SUPABASE_URL    = os.environ.get("SUPABASE_URL", "https://rzcizwacjexolkjjczbt.supabase.co")
SUPABASE_KEY    = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")  # service role — set in env

RZP_BASE        = "https://api.razorpay.com/v1"

router = APIRouter()


# ── Supabase helpers (raw REST — no extra SDK) ─────────────────────────────────

def _sb_headers() -> dict[str, str]:
    return {
        "apikey":        SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type":  "application/json",
        "Prefer":        "return=representation",
    }


async def _sb_get(path: str, params: dict | None = None) -> Any:
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{SUPABASE_URL}/rest/v1/{path}",
                        headers=_sb_headers(), params=params or {})
    r.raise_for_status()
    return r.json()


async def _sb_post(path: str, body: dict) -> Any:
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{SUPABASE_URL}/rest/v1/{path}",
                         headers=_sb_headers(), json=body)
    r.raise_for_status()
    return r.json()


async def _sb_rpc(fn: str, body: dict) -> Any:
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{SUPABASE_URL}/rest/v1/rpc/{fn}",
                         headers=_sb_headers(), json=body)
    r.raise_for_status()
    return r.json()


# ── Razorpay helpers ───────────────────────────────────────────────────────────

def _rzp_auth() -> tuple[str, str]:
    return (RZP_KEY_ID, RZP_KEY_SECRET)


async def _rzp_create_order(amount: int, receipt: str, notes: dict) -> dict:
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{RZP_BASE}/orders",
            auth=_rzp_auth(),
            json={"amount": amount, "currency": "INR",
                  "receipt": receipt, "notes": notes},
        )
    if r.status_code != 200:
        raise HTTPException(502, f"Razorpay error: {r.text}")
    return r.json()


async def _rzp_fetch_payments(rp_order_id: str) -> list[dict]:
    """Return list of payment entities for a Razorpay order."""
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{RZP_BASE}/orders/{rp_order_id}/payments",
                        auth=_rzp_auth())
    if r.status_code != 200:
        return []
    return r.json().get("items", [])


# ── Endpoint 1: Create order ───────────────────────────────────────────────────

FALLBACK_PLANS: dict[str, dict[str, Any]] = {
    "rookie_pass_yearly": {
        "id": "rookie_pass_yearly",
        "display_name": "Rookie pass yearly",
        "price_paise": 99900,  # ₹999 base price (60% discount ₹399 during welcome/custom sale)
        "duration_days": 365,
        "currency": "INR",
        "active": True,
    },
    "rookie_pass_4m": {
        "id": "rookie_pass_4m",
        "display_name": "Rookie Pass — 4 Months",
        "price_paise": 49900,  # ₹499
        "duration_days": 120,
        "currency": "INR",
        "active": True,
    },
    "rookie_pass_1m": {
        "id": "rookie_pass_1m",
        "display_name": "Rookie Pass — 1 Month",
        "price_paise": 19900,  # ₹199
        "duration_days": 30,
        "currency": "INR",
        "active": True,
    },
}


class OrderIn(BaseModel):
    plan_id:  str = "rookie_pass_yearly"
    user_id:  str          # UUID — sent by the Next.js server route after auth
    email:    str | None = None
    custom_price_paise: int | None = None


async def get_user_effective_price(
    user_id: str,
    plan_id: str,
    base_price_paise: int,
    passed_custom_price: int | None = None,
) -> int:
    """
    Computes effective price in paise for a user:
    1. Direct override if valid passed_custom_price > 0 (server route verified).
    2. Active custom sale in public.user_custom_sales?
    3. User signed up within last 48 hours (welcome offer 60% off = 39900 paise = ₹399)?
    4. Otherwise base_price_paise (99900 paise = ₹999).
    """
    if plan_id != "rookie_pass_yearly":
        return base_price_paise

    now_ts = datetime.now(timezone.utc)
    now_iso = now_ts.isoformat()

    # 1. Check passed custom price if provided by authenticated Next.js proxy
    if passed_custom_price and passed_custom_price > 0:
        print(f"[get_user_effective_price] Using passed custom price: {passed_custom_price} paise")
        return int(passed_custom_price)

    # 2. Check active custom sale in user_custom_sales
    try:
        sales = await _sb_get("user_custom_sales", {
            "user_id": f"eq.{user_id}",
            "is_active": "eq.true",
            "expires_at": f"gt.{now_iso}",
            "order": "created_at.desc",
            "limit": "1",
        })
        if sales and isinstance(sales, list) and len(sales) > 0:
            custom_paise = sales[0].get("custom_price_paise")
            if custom_paise and int(custom_paise) > 0:
                print(f"[get_user_effective_price] Applied custom sale for user {user_id}: {custom_paise} paise")
                return int(custom_paise)
    except Exception as e:
        print(f"[get_user_effective_price] user_custom_sales lookup exception: {e}")

    # 3. Check 48h welcome sale from users table
    try:
        users = await _sb_get("users", {
            "id": f"eq.{user_id}",
            "select": "created_at",
            "limit": "1",
        })
        if users and isinstance(users, list) and len(users) > 0 and users[0].get("created_at"):
            raw_ts = str(users[0]["created_at"]).replace("Z", "+00:00")
            created_dt = datetime.fromisoformat(raw_ts)
            elapsed_sec = (now_ts - created_dt).total_seconds()
            if 0 <= elapsed_sec < 48 * 3600:
                print(f"[get_user_effective_price] User {user_id} in 48h welcome window ({elapsed_sec:.0f}s elapsed). Price: 39900 paise (₹399)")
                return 39900  # 60% off welcome sale
    except Exception as e:
        print(f"[get_user_effective_price] welcome sale check exception: {e}")

    # 4. Standard base price (99900 paise = ₹999)
    print(f"[get_user_effective_price] Standard base price applied for user {user_id}: {base_price_paise} paise")
    return base_price_paise


@router.post("/orders")
async def create_order(body: OrderIn) -> dict:
    # 1. Fetch plan from Supabase
    try:
        plans = await _sb_get("plans", {"id": f"eq.{body.plan_id}", "select": "*"})
    except Exception as e:
        print(f"[create_order] Supabase plans fetch error: {e}")
        plans = None

    if not plans:
        if body.plan_id in FALLBACK_PLANS:
            plan = FALLBACK_PLANS[body.plan_id]
        else:
            raise HTTPException(404, "Plan not found")
    else:
        plan = plans[0]

    # Resolve effective price dynamically (custom sale -> 48h welcome sale -> base price ₹999)
    base_price = plan.get("price_paise", 99900)
    effective_price = await get_user_effective_price(
        body.user_id, body.plan_id, base_price, body.custom_price_paise
    )

    # 2. Create Razorpay order
    order_id = str(uuid.uuid4())
    rp = await _rzp_create_order(
        amount=effective_price,
        receipt=order_id,
        notes={
            "user_id": body.user_id,
            "plan_id": body.plan_id,
            "product_name": "Rookie pass yearly",
            "name": "Rookie.AI",
        },
    )

    # 3. Persist to Supabase orders table
    await _sb_post("orders", {
        "id":                 order_id,
        "user_id":            body.user_id,
        "plan_id":            body.plan_id,
        "razorpay_order_id":  rp["id"],
        "amount":             effective_price,
        "currency":           "INR",
        "status":             "created",
    })

    return {
        "order_id":  rp["id"],   # Razorpay order id (rzp_...)
        "key_id":    RZP_KEY_ID,
        "amount":    effective_price,
        "currency":  "INR",
    }


# ── Endpoint 2: Webhook — the ONLY thing that grants access ───────────────────

@router.post("/webhooks/razorpay")
async def razorpay_webhook(request: Request, bg: BackgroundTasks) -> dict:
    raw = await request.body()
    sig = request.headers.get("X-Razorpay-Signature", "")

    expected = hmac.new(
        WEBHOOK_SECRET.encode(), raw, hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(expected, sig):
        raise HTTPException(400, "Invalid signature")

    event = json.loads(raw)
    ev_type = event.get("event", "")

    if ev_type in ("order.paid", "payment.captured"):
        payment = event["payload"]["payment"]["entity"]
        bg.add_task(_settle, payment)

    return {"ok": True}


async def _settle(payment: dict) -> None:
    """Background: verify captured, then call grant_access()."""
    if payment.get("status") != "captured":
        return
    rp_order_id   = payment.get("order_id", "")
    rp_payment_id = payment.get("id", "")
    if not rp_order_id:
        return
    try:
        await _sb_rpc("grant_access", {
            "p_rp_order":   rp_order_id,
            "p_rp_payment": rp_payment_id,
        })
    except Exception as e:
        print(f"[settle] grant_access failed: {e}")


# ── Endpoint 3: Status (poll + self-heal) ─────────────────────────────────────

@router.get("/orders/{rp_order_id}/status")
async def order_status(rp_order_id: str, bg: BackgroundTasks) -> dict:
    """
    Returns our DB status for a Razorpay order.
    If still 'created' and Razorpay shows a captured payment,
    triggers settle() in the background so a delayed webhook is harmless.
    """
    rows = await _sb_get("orders", {
        "razorpay_order_id": f"eq.{rp_order_id}",
        "select": "status,paid_at",
    })
    if not rows:
        raise HTTPException(404, "Order not found")

    row = rows[0]
    if row["status"] == "created":
        # Self-heal: check Razorpay directly
        payments = await _rzp_fetch_payments(rp_order_id)
        for p in payments:
            if p.get("status") == "captured":
                bg.add_task(_settle, p)
                break

    return {"status": row["status"], "paid_at": row.get("paid_at")}
