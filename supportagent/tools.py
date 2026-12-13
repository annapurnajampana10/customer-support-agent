"""Order tools the agent can call. Every tool needs order_id + phone_last4 (verification).

Failures return a generic error so the tool never reveals whether an order id exists.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from . import config

# Mirrors data/docs/returns_and_refunds.md ("Return windows"); a test keeps them in sync.
RETURN_WINDOW_DAYS = {"Apparel": 30, "Home and Kitchen": 30, "Footwear": 15, "Electronics": 10}
CANCELLABLE = {"Processing", "Packed"}
ORDER_ID_RE = re.compile(r"^KG\d{6}$")
VERIFY_ERROR = {"ok": False, "error": "verification_failed",
                "message": "Order not found or details do not match. Check the order ID and the last 4 digits of the phone number."}


class OrderStore:
    def __init__(self, orders_path: Path = None, tickets_path: Path = None, today: date = None):
        self.orders = {o["order_id"]: o for o in json.loads(Path(orders_path or config.ORDERS_PATH).read_text(encoding="utf-8"))}
        self.tickets_path = Path(tickets_path or config.TICKETS_PATH)
        self.today = today or date.today()
        self.cancelled: set[str] = set()

    # -- helpers -----------------------------------------------------------
    def _verify(self, order_id, phone_last4):
        o = self.orders.get(str(order_id).strip().upper())
        if not o or str(phone_last4).strip() != o["phone_last4"]:
            return None
        return o

    def _d(self, days_ago):
        return self.today - timedelta(days=days_ago)

    def _status(self, o):
        return "Cancelled" if o["order_id"] in self.cancelled else o["status"]

    # -- tools -------------------------------------------------------------
    def check_order_status(self, order_id: str, phone_last4: str) -> dict:
        o = self._verify(order_id, phone_last4)
        if not o:
            return dict(VERIFY_ERROR)
        out = {"ok": True, "order_id": o["order_id"], "status": self._status(o),
               "placed_on": self._d(o["placed_days_ago"]).isoformat(),
               "items": [f'{i["qty"]} x {i["name"]}' for i in o["items"]],
               "payment_method": o["payment_method"], "carrier": o.get("carrier"), "tracking_id": o.get("tracking_id")}
        if "delivered_days_ago" in o:
            out["delivered_on"] = self._d(o["delivered_days_ago"]).isoformat()
        if "expected_delivery_in_days" in o:
            out["expected_delivery"] = (self.today + timedelta(days=o["expected_delivery_in_days"])).isoformat()
        if "refund" in o:
            r = o["refund"]
            out["refund"] = {"status": r["status"], "method": r["method"],
                             "started_on": self._d(r["days_ago"]).isoformat(), "expected": r["expected"]}
        return out

    def get_return_eligibility(self, order_id: str, phone_last4: str) -> dict:
        o = self._verify(order_id, phone_last4)
        if not o:
            return dict(VERIFY_ERROR)
        if self._status(o) != "Delivered":
            return {"ok": True, "order_id": o["order_id"], "eligible": False,
                    "reason": f'Order status is {self._status(o)}; only delivered orders can be returned.'}
        results = []
        for it in o["items"]:
            window = RETURN_WINDOW_DAYS.get(it["category"])
            if it["final_sale"] or window is None:
                results.append({"item": it["name"], "eligible": False, "reason": "Final-sale item; cannot be returned."})
                continue
            deadline = self._d(o["delivered_days_ago"]) + timedelta(days=window)
            left = (deadline - self.today).days
            results.append({"item": it["name"], "eligible": left >= 0, "window_days": window,
                            "return_by": deadline.isoformat(),
                            "reason": f"{left} day(s) left in the {window}-day window." if left >= 0
                            else f"The {window}-day window ended {-left} day(s) ago."})
        pickup_fee = 0 if sum(i["price"] * i["qty"] for i in o["items"]) >= 499 else 60
        return {"ok": True, "order_id": o["order_id"], "eligible": any(r["eligible"] for r in results),
                "items": results, "pickup_fee_inr": pickup_fee}

    def cancel_order(self, order_id: str, phone_last4: str, confirmed: bool = False) -> dict:
        o = self._verify(order_id, phone_last4)
        if not o:
            return dict(VERIFY_ERROR)
        st = self._status(o)
        if st not in CANCELLABLE:
            return {"ok": False, "error": "not_cancellable", "message": f"Order is {st}; only Processing or Packed orders can be cancelled."}
        if confirmed is not True:
            return {"ok": False, "error": "confirmation_required",
                    "message": "Ask the customer to confirm the cancellation, then call again with confirmed=true."}
        self.cancelled.add(o["order_id"])
        refund = "Prepaid refund in 3-5 business days." if o["payment_method"] != "COD" else "COD order: nothing to refund."
        return {"ok": True, "order_id": o["order_id"], "status": "Cancelled", "note": refund}

    def create_ticket(self, summary: str, priority: str = "standard", order_id: str = "") -> dict:
        priority = priority if priority in ("standard", "high") else "standard"
        n = 10001
        if self.tickets_path.exists():
            n += sum(1 for _ in self.tickets_path.open(encoding="utf-8"))
        rec = {"ticket_id": f"TCK-{n}", "priority": priority, "order_id": order_id,
               "summary": summary[:500], "created_at": datetime.now().isoformat(timespec="seconds")}
        self.tickets_path.parent.mkdir(parents=True, exist_ok=True)
        with self.tickets_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        sla = "within 4 business hours" if priority == "high" else "within 24 hours"
        return {"ok": True, "ticket_id": rec["ticket_id"], "priority": priority, "first_response": sla}

    def call(self, name: str, args: dict) -> dict:
        fn = {"check_order_status": self.check_order_status, "get_return_eligibility": self.get_return_eligibility,
              "cancel_order": self.cancel_order, "create_ticket": self.create_ticket}.get(name)
        if not fn:
            return {"ok": False, "error": "unknown_tool"}
        try:
            return fn(**args)
        except TypeError as e:
            return {"ok": False, "error": "bad_arguments", "message": str(e)}


_ORDER_PARAMS = {
    "order_id": {"type": "STRING", "description": "Order ID such as KG100201"},
    "phone_last4": {"type": "STRING", "description": "Last 4 digits of the phone number on the order"},
}

# Provider-neutral tool descriptions (converted by each LLM client).
TOOL_SPECS = [
    {"name": "check_order_status",
     "description": "Look up an order's status, delivery dates and refund status. Needs the order ID and phone last 4 digits from the customer.",
     "properties": dict(_ORDER_PARAMS), "required": ["order_id", "phone_last4"]},
    {"name": "get_return_eligibility",
     "description": "Check whether each item of a delivered order can still be returned, and the return deadline.",
     "properties": dict(_ORDER_PARAMS), "required": ["order_id", "phone_last4"]},
    {"name": "cancel_order",
     "description": "Cancel an order. First ask the customer to confirm, and only then call with confirmed=true.",
     "properties": {**_ORDER_PARAMS, "confirmed": {"type": "BOOLEAN", "description": "True only after the customer explicitly confirmed"}},
     "required": ["order_id", "phone_last4"]},
    {"name": "create_ticket",
     "description": "Create a support ticket for a human agent when you cannot resolve the issue.",
     "properties": {"summary": {"type": "STRING", "description": "Short summary of the issue"},
                    "priority": {"type": "STRING", "description": "standard or high"},
                    "order_id": {"type": "STRING", "description": "Related order ID, if any"}},
     "required": ["summary"]},
]
