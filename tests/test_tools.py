import re
from datetime import date

import pytest

from supportagent import config
from supportagent.tools import RETURN_WINDOW_DAYS, OrderStore

TODAY = date(2026, 12, 13)


@pytest.fixture
def s(tmp_path):
    return OrderStore(tickets_path=tmp_path / "t.jsonl", today=TODAY)


def test_return_windows_match_doc():
    doc = (config.DOCS_DIR / "returns_and_refunds.md").read_text(encoding="utf-8")
    for cat, days in RETURN_WINDOW_DAYS.items():
        assert f"{cat}: {days} days" in doc


def test_wrong_phone_and_unknown_order_give_same_error(s):
    a = s.check_order_status("KG100201", "0000")
    b = s.check_order_status("KG999999", "4821")
    assert a == b and a["error"] == "verification_failed"


def test_status_ok(s):
    r = s.check_order_status("kg100204", "9054")
    assert r["ok"] and r["status"] == "Shipped" and r["expected_delivery"] == "2026-12-15"


def test_eligible_electronics_within_window(s):
    r = s.get_return_eligibility("KG100201", "4821")  # delivered 5 days ago, window 10
    assert r["eligible"] and r["items"][0]["return_by"] == "2026-12-18"


def test_electronics_outside_window(s):
    assert not s.get_return_eligibility("KG100202", "7710")["eligible"]  # 12 days ago


def test_mixed_order_per_item(s):
    r = s.get_return_eligibility("KG100203", "3306")  # delivered 20 days ago
    by = {i["item"]: i["eligible"] for i in r["items"]}
    assert by == {"Cotton Kurta": True, "Running Shoes": False}


def test_final_sale_not_returnable(s):
    assert not s.get_return_eligibility("KG100208", "8836")["eligible"]


def test_not_delivered_not_returnable(s):
    assert not s.get_return_eligibility("KG100204", "9054")["eligible"]


def test_cancel_requires_confirmation(s):
    assert s.cancel_order("KG100205", "1189")["error"] == "confirmation_required"
    assert s.check_order_status("KG100205", "1189")["status"] == "Processing"
    assert s.cancel_order("KG100205", "1189", confirmed="yes")["error"] == "confirmation_required"
    assert s.cancel_order("KG100205", "1189", confirmed=True)["ok"]
    assert s.check_order_status("KG100205", "1189")["status"] == "Cancelled"


def test_cannot_cancel_shipped(s):
    assert s.cancel_order("KG100204", "9054", confirmed=True)["error"] == "not_cancellable"


def test_ticket_ids_increment(s):
    a = s.create_ticket("x", "high")
    b = s.create_ticket("y")
    assert (a["ticket_id"], b["ticket_id"]) == ("TCK-10001", "TCK-10002")
    assert a["first_response"] == "within 4 business hours"


def test_call_dispatch_and_bad_args(s):
    assert s.call("nope", {})["error"] == "unknown_tool"
    assert s.call("check_order_status", {"order_id": "KG100201"})["error"] == "bad_arguments"
