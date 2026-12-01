from datetime import date

from backend import db
from backend.tools import execute
from data.seed import TODAY, build_dataset


def test_seed_is_deterministic():
    assert build_dataset() == build_dataset()


def test_acme_exactly_two_open_urgent_tickets():
    t = db.table("tickets")
    acme = [x for x in t.values() if x["customer_id"] == "CUS-007"]
    open_urgent = sorted(x["id"] for x in acme if x["status"] == "open" and x["priority"] == "urgent")
    assert open_urgent == ["TCK-1042", "TCK-1077"]
    # không có ticket urgent nào đang chờ (pending) để tránh mơ hồ
    assert not [x for x in acme if x["status"] == "pending" and x["priority"] == "urgent"]
    # nhiễu: có ticket urgent đã đóng và ticket open mức high
    assert any(x["status"] == "closed" and x["priority"] == "urgent" for x in acme)
    assert any(x["status"] == "open" and x["priority"] == "high" for x in acme)
    assert t["TCK-1042"]["subject"] == "Không đăng nhập được SSO"
    assert t["TCK-1077"]["subject"] == "Webhook trả lỗi 500"
    assert t["TCK-1042"]["assignee_id"] == "AGT-03" and t["TCK-1042"]["sla_status"] == "breached"


def test_acme_latest_invoice_overdue_12_days_and_total_debt():
    inv = [i for i in db.table("invoices").values() if i["customer_id"] == "CUS-007"]
    latest = max(inv, key=lambda i: i["issued_at"])
    assert latest["id"] == "INV-2291"
    assert latest["amount_usd"] == 4800 and latest["issued_at"] == "2025-12-04" and latest["due_at"] == "2026-01-03"
    assert latest["status"] == "overdue"
    assert (TODAY - date.fromisoformat(latest["due_at"])).days == 12
    assert sum(1 for i in inv if i["status"] == "paid") >= 2
    unpaid = [i for i in inv if i["status"] in ("open", "overdue")]
    assert [i["id"] for i in unpaid] == ["INV-2291"]
    assert execute("get_account_balance", {"customer_id": "CUS-007"})["outstanding_usd"] == 4800
    assert execute("get_invoice", {"invoice_id": "INV-2291"})["days_overdue"] == 12


def test_acme_deal_and_subscription():
    deals = [d for d in db.table("deals").values() if d["customer_id"] == "CUS-007"]
    open_deals = [d for d in deals if d["stage"] not in ("closed_won", "closed_lost")]
    assert [d["id"] for d in open_deals] == ["DEAL-0312"]
    assert open_deals[0]["stage"] == "negotiation" and open_deals[0]["value_usd"] == 36000
    s = db.table("subscriptions")["SUB-0007"]
    assert s["customer_id"] == "CUS-007" and s["plan"] == "enterprise" and s["status"] == "active"
    assert db.table("customers")["CUS-007"]["name"] == "ACME Corp"
    assert db.table("customers")["CUS-007"]["tier"] == "enterprise"


def test_no_urgent_customer_has_tickets_but_none_open_urgent():
    rows = [t for t in db.table("tickets").values() if t["customer_id"] == "CUS-023"]
    assert rows
    assert not [t for t in rows if t["priority"] == "urgent" and t["status"] != "closed"]


def test_counts():
    assert len(db.table("customers")) == 50
    assert len(db.table("tickets")) == 200
    assert len(db.table("deals")) == 80 and len(db.table("contacts")) == 120 and len(db.table("activities")) == 200
    assert len(db.table("invoices")) == 150 and len(db.table("payments")) == 120
    assert len(db.table("subscriptions")) == 50 and len(db.table("refunds")) == 30
    assert min(db.table("invoices")) == "INV-2150" and max(db.table("invoices")) == "INV-2299"


def test_reset_restores_after_write():
    r = execute("escalate_ticket", {"ticket_id": "TCK-1077", "level": 2, "reason": "test"})
    assert r["escalation_level"] == 2
    execute("close_ticket", {"ticket_id": "TCK-1042", "resolution": "x"})
    execute("create_ticket", {"customer_id": "CUS-007", "subject": "new"})
    assert db.table("tickets")["TCK-1042"]["status"] == "closed"
    db.reset()
    assert db.table("tickets")["TCK-1077"]["escalation_level"] == 0
    assert db.table("tickets")["TCK-1042"]["status"] == "open"
    assert len(db.table("tickets")) == 200
