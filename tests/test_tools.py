import json

from backend.tools import TOOLS, build_catalog, execute
from metrics.tokens import count_tokens

EXPECTED = {
    "support": "get_ticket list_tickets_by_customer search_tickets list_open_tickets list_urgent_tickets create_ticket "
               "update_ticket_status update_ticket_priority assign_ticket unassign_ticket add_ticket_comment "
               "list_ticket_comments escalate_ticket close_ticket reopen_ticket merge_tickets link_tickets "
               "get_sla_status list_sla_breaches list_ticket_tags add_ticket_tag remove_ticket_tag get_ticket_history "
               "list_agents get_agent_workload get_ticket_stats_by_customer list_tickets_by_agent get_csat_score "
               "search_kb_articles get_kb_article",
    "crm": "get_customer search_customers list_customers_by_tier update_customer_tier get_account_health "
           "get_account_owner list_contacts get_contact create_contact update_contact search_contacts get_deal "
           "list_deals_by_customer search_deals create_deal update_deal_stage update_deal_value close_deal_won "
           "close_deal_lost list_opportunities get_pipeline_summary log_activity list_activities get_last_activity "
           "schedule_follow_up list_follow_ups add_customer_note list_customer_notes get_renewal_forecast "
           "list_churn_risks",
    "billing": "get_invoice list_invoices_by_customer get_latest_invoice list_overdue_invoices search_invoices "
               "send_invoice_reminder void_invoice get_payment get_payment_status list_payments_by_customer "
               "record_payment retry_payment list_failed_payments issue_refund get_refund list_refunds "
               "get_subscription list_subscriptions_by_customer change_subscription_plan cancel_subscription "
               "pause_subscription resume_subscription apply_coupon list_coupons get_dunning_status "
               "get_account_balance list_payment_methods update_billing_email get_tax_info get_mrr_summary",
}


def test_exactly_90_tools_30_per_domain_with_exact_names():
    assert len(TOOLS) == 90
    for domain, names in EXPECTED.items():
        names = names.split()
        assert len(names) == 30
        actual = sorted(n for n, s in TOOLS.items() if s.domain == domain)
        assert actual == sorted(names), domain


def test_ollama_tool_format():
    for name, spec in TOOLS.items():
        d = spec.definition
        assert d["type"] == "function"
        assert set(d["function"]) == {"name", "description", "parameters"}
        assert d["function"]["name"] == name
        assert d["function"]["parameters"]["type"] == "object"


def test_catalog_size_in_target_range():
    total = count_tokens(json.dumps([s.definition for s in TOOLS.values()], ensure_ascii=False))
    assert 26_000 <= total <= 36_000, total


def test_scale_adds_distractors_not_copies():
    cat = build_catalog(300)
    assert len(cat) == 300
    extra = [s for n, s in cat.items() if n not in TOOLS]
    assert len(extra) == 210
    assert all(s.domain not in ("support", "crm", "billing") for s in extra)
    assert execute(extra[0].name, {}, cat).get("ok") is True or "error" in execute(extra[0].name, {}, cat)


def test_handlers_basic():
    r = execute("list_tickets_by_customer", {"customer_id": "CUS-007", "status": "open", "priority": "urgent"})
    assert sorted(t["id"] for t in r["tickets"]) == ["TCK-1042", "TCK-1077"]
    r = execute("get_latest_invoice", {"customer_id": "CUS-007"})
    assert r["invoice"]["id"] == "INV-2291" and r["invoice"]["status"] == "overdue"
    r = execute("get_sla_status", {"ticket_id": "TCK-1042"})
    assert r["assignee_id"] == "AGT-03" and r["sla_status"] == "breached"
    r = execute("search_customers", {"query": "ACME"})
    assert r["customers"][0]["id"] == "CUS-007"
    r = execute("list_deals_by_customer", {"customer_id": "CUS-007", "open_only": True})
    assert [d["id"] for d in r["deals"]] == ["DEAL-0312"]


def test_handler_errors_do_not_raise():
    r = execute("get_ticket", {"ticket_id": "TCK-9999"})
    assert "error" in r and "hint" in r
    r = execute("get_ticket", {"ticket_id": "1042"})  # sai pattern
    assert r["error"].startswith("invalid arguments")
    r = execute("get_customer", {"customer_id": "CUS-007", "foo": 1})  # field lạ
    assert "unknown field" in r["hint"]
