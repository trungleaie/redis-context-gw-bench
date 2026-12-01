"""Bộ 90 tool của backend giả: 30 support + 30 crm + 30 billing.

Mỗi tool gồm:
- definition: đúng format tool của Ollama {"type": "function", "function": {...}}
- handler: hàm thật đọc/ghi vào backend.db, trả về dict JSON gọn
- domain: support / crm / billing

Lỗi nghiệp vụ trả về {"error": ..., "hint": ...}, không ném exception ra vòng lặp agent.
`execute()` là cổng dùng chung cho cả 2 chế độ: kiểm tra tên + schema rồi mới gọi handler.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable

from jsonschema import Draft202012Validator

from backend import db
from backend.db import TODAY

Handler = Callable[[dict], dict]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    domain: str
    definition: dict
    handler: Handler


# --------------------------------------------------------------------------------------
# Thư viện tham số dùng chung (JSON schema)
# --------------------------------------------------------------------------------------

def _s(desc: str, **kw) -> dict:
    return {"type": "string", "description": desc, **kw}


def _i(desc: str, **kw) -> dict:
    return {"type": "integer", "description": desc, **kw}


def _n(desc: str, **kw) -> dict:
    return {"type": "number", "description": desc, **kw}


def _b(desc: str) -> dict:
    return {"type": "boolean", "description": desc}


CUSTOMER_ID = _s("Customer identifier in the form CUS-007 (prefix CUS- and three digits). Company names are NOT "
                 "accepted; if you only know the name, call search_customers first to resolve the id.",
                 pattern=r"^CUS-\d{3}$", examples=["CUS-007"])
TICKET_ID = _s("Support ticket identifier in the form TCK-1042 (prefix TCK- and four digits).", pattern=r"^TCK-\d{4}$", examples=["TCK-1042"])
AGENT_ID = _s("Support agent identifier in the form AGT-03 (prefix AGT- and two digits). Use list_agents to see "
              "all agents and their ids.", pattern=r"^AGT-\d{2}$", examples=["AGT-03"])
REP_ID = _s("Sales representative (account owner) identifier in the form REP-02.", pattern=r"^REP-\d{2}$", examples=["REP-02"])
INVOICE_ID = _s("Invoice identifier in the form INV-2291 (prefix INV- and four digits).", pattern=r"^INV-\d{4}$", examples=["INV-2291"])
PAYMENT_ID = _s("Payment identifier in the form PAY-0042 (prefix PAY- and four digits).", pattern=r"^PAY-\d{4}$", examples=["PAY-0101"])
REFUND_ID = _s("Refund identifier in the form REF-0005 (prefix REF- and four digits).", pattern=r"^REF-\d{4}$", examples=["REF-0004"])
SUB_ID = _s("Subscription identifier in the form SUB-0007 (prefix SUB- and four digits). Every customer has "
            "exactly one subscription; use list_subscriptions_by_customer if you only know the customer id.",
            pattern=r"^SUB-\d{4}$", examples=["SUB-0007"])
DEAL_ID = _s("Deal identifier in the form DEAL-0312 (prefix DEAL- and four digits).", pattern=r"^DEAL-\d{4}$", examples=["DEAL-0312"])
CONTACT_ID = _s("Contact identifier in the form CON-0015 (prefix CON- and four digits).", pattern=r"^CON-\d{4}$", examples=["CON-0015"])
KB_ID = _s("Knowledge base article identifier in the form KB-003.", pattern=r"^KB-\d{3}$", examples=["KB-003"])
LIMIT = _i("Maximum number of rows to return, between 1 and 50. Defaults to 20. Results are sorted newest first; "
           "if you need fewer rows, narrow the filters instead of raising the limit.", minimum=1, maximum=50)
TICKET_STATUS = _s("Ticket lifecycle status. 'open' = waiting on our team, 'pending' = waiting on the customer, "
                   "'closed' = resolved. Omit this field to include every status.", enum=["open", "pending", "closed"])
PRIORITY = _s("Ticket priority. SLA targets: low 120h, medium 72h, high 24h, urgent 8h (urgent is the highest "
              "level). Omit this field to include every priority.",
              enum=["low", "medium", "high", "urgent"])
TIER = _s("Customer tier: 'free' = self-serve, 'pro' = paid team plan, 'enterprise' = contract customer with a "
          "dedicated account owner.", enum=["free", "pro", "enterprise"])
DEAL_STAGE = _s("Sales pipeline stage. Order: prospecting -> qualification -> proposal -> negotiation, then "
                "closed_won or closed_lost.",
                enum=["prospecting", "qualification", "proposal", "negotiation", "closed_won", "closed_lost"])
INVOICE_STATUS = _s("Invoice status: 'open' = issued and not yet due, 'overdue' = past due date and unpaid, "
                    "'paid' = fully settled, 'void' = cancelled. Omit to include every status.", enum=["open", "overdue", "paid", "void"])
PLAN = _s("Subscription plan and its monthly price: 'free' 0 USD, 'pro' 490 USD, 'enterprise' 4800 USD.",
          enum=["free", "pro", "enterprise"])
ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"


def _params(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


_READ_PREFIXES = ("get_", "list_", "search_")


def _policy(name: str, domain: str) -> str:
    """Câu mô tả quyền truy cập, tác dụng phụ và hợp đồng lỗi — thông tin mà tool production thường ghi rõ."""
    if name.startswith(_READ_PREFIXES):
        access = (f"Access: read-only (scope {domain}:read), no side effects, safe to call repeatedly and cheap "
                  f"enough to call again with different filters")
    else:
        access = (f"Access: modifies data (scope {domain}:write), every call is written to the audit log and is not "
                  f"idempotent, so never repeat it after a successful response")
    return access + ("; invalid or unknown values never raise, the tool returns an object with 'error' and 'hint' "
                     "fields that explain how to correct the call.")


def _def(name: str, description: str, props: dict, required: list[str] | None = None, domain: str = "") -> dict:
    description = f"{description} {_policy(name, domain)}"
    return {"type": "function",
            "function": {"name": name, "description": description, "parameters": _params(props, required)}}


# --------------------------------------------------------------------------------------
# Hàm tiện ích cho handler
# --------------------------------------------------------------------------------------

def _err(error: str, hint: str) -> dict:
    return {"error": error, "hint": hint}


def _limit(args: dict, default: int = 20) -> int:
    return int(args.get("limit") or default)


def _need(table: str, key: str, label: str, finder_hint: str) -> tuple[dict | None, dict | None]:
    """Lấy record theo id; trả (record, None) hoặc (None, error)."""
    rec = db.table(table).get(key)
    if rec is None:
        return None, _err(f"{label} {key} not found", finder_hint)
    return rec, None


def _customer(cid: str) -> tuple[dict | None, dict | None]:
    return _need("customers", cid, "Customer", "Use search_customers with the company name to find the correct "
                                               "CUS-xxx id.")


def _ticket(tid: str) -> tuple[dict | None, dict | None]:
    return _need("tickets", tid, "Ticket", "Check the id format TCK-xxxx or use search_tickets / "
                                           "list_tickets_by_customer.")


def _ticket_summary(t: dict) -> dict:
    return {k: t[k] for k in ("id", "customer_id", "subject", "status", "priority", "assignee_id",
                              "sla_status", "created_at")}


def _history(tid: str, event: str, by: str = "api") -> None:
    db.table("ticket_history").setdefault(tid, []).append({"at": TODAY.isoformat(), "event": event, "by": by})


def _days_overdue(inv: dict) -> int:
    if inv["status"] in ("paid", "void"):
        return 0
    return max(0, (TODAY - date.fromisoformat(inv["due_at"])).days)


def _invoice_view(inv: dict) -> dict:
    return {**inv, "days_overdue": _days_overdue(inv)}


def _newest(rows: list[dict], key: str) -> list[dict]:
    return sorted(rows, key=lambda r: (r.get(key) or "", r.get("id", "")), reverse=True)


def _match(text: str, query: str) -> bool:
    words = [w for w in query.lower().split() if len(w) > 1]
    text = text.lower()
    return any(w in text for w in words) if words else False


# ======================================================================================
# SUPPORT (30)
# ======================================================================================

def h_get_ticket(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    cust = db.table("customers").get(t["customer_id"], {})
    return {**t, "customer_name": cust.get("name")}


def h_list_tickets_by_customer(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [t for t in db.table("tickets").values() if t["customer_id"] == a["customer_id"]]
    if a.get("status"):
        rows = [t for t in rows if t["status"] == a["status"]]
    if a.get("priority"):
        rows = [t for t in rows if t["priority"] == a["priority"]]
    rows = _newest(rows, "created_at")[: _limit(a)]
    return {"customer_id": a["customer_id"], "count": len(rows), "tickets": [_ticket_summary(t) for t in rows]}


def h_search_tickets(a):
    rows = [t for t in db.table("tickets").values() if _match(t["subject"] + " " + " ".join(t["tags"]), a["query"])]
    if a.get("status"):
        rows = [t for t in rows if t["status"] == a["status"]]
    rows = _newest(rows, "created_at")[: _limit(a)]
    return {"query": a["query"], "count": len(rows), "tickets": [_ticket_summary(t) for t in rows]}


def h_list_open_tickets(a):
    rows = [t for t in db.table("tickets").values() if t["status"] == "open"]
    if a.get("priority"):
        rows = [t for t in rows if t["priority"] == a["priority"]]
    if a.get("assignee_id"):
        rows = [t for t in rows if t["assignee_id"] == a["assignee_id"]]
    rows = _newest(rows, "created_at")[: _limit(a)]
    return {"count": len(rows), "tickets": [_ticket_summary(t) for t in rows]}


def h_list_urgent_tickets(a):
    rows = [t for t in db.table("tickets").values() if t["priority"] == "urgent"]
    rows = [t for t in rows if t["status"] == a["status"]] if a.get("status") else \
        [t for t in rows if t["status"] != "closed"]
    rows = _newest(rows, "created_at")[: _limit(a)]
    return {"count": len(rows), "tickets": [_ticket_summary(t) for t in rows]}


def h_create_ticket(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    tid = db.next_id("tickets", "TCK-", 4)
    t = {"id": tid, "customer_id": a["customer_id"], "subject": a["subject"], "status": "open",
         "priority": a.get("priority", "medium"), "assignee_id": None, "created_at": TODAY.isoformat(),
         "updated_at": TODAY.isoformat(), "sla_target_hours": {"low": 120, "medium": 72, "high": 24, "urgent": 8}[
             a.get("priority", "medium")], "sla_status": "ok", "tags": [], "escalation_level": 0, "csat": None,
         "linked_ticket_ids": [], "merged_into": None, "description": a.get("description", "")}
    db.table("tickets")[tid] = t
    _history(tid, "created")
    return {"created": True, "ticket": _ticket_summary(t)}


def _update_ticket_field(field: str, arg: str):
    def handler(a):
        t, e = _ticket(a["ticket_id"])
        if e:
            return e
        old = t[field]
        t[field] = a[arg]
        t["updated_at"] = TODAY.isoformat()
        _history(t["id"], f"{field}: {old} -> {a[arg]}")
        return {"updated": True, "ticket_id": t["id"], field: t[field], f"previous_{field}": old}
    return handler


def h_assign_ticket(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    if a["agent_id"] not in db.table("agents"):
        return _err(f"Agent {a['agent_id']} not found", "Call list_agents to get valid AGT-xx ids.")
    old = t["assignee_id"]
    t["assignee_id"] = a["agent_id"]
    _history(t["id"], f"assigned {old} -> {a['agent_id']}")
    return {"updated": True, "ticket_id": t["id"], "assignee_id": a["agent_id"], "previous_assignee_id": old}


def h_unassign_ticket(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    old, t["assignee_id"] = t["assignee_id"], None
    _history(t["id"], f"unassigned {old}")
    return {"updated": True, "ticket_id": t["id"], "assignee_id": None, "previous_assignee_id": old}


def h_add_ticket_comment(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    cid = db.next_id("ticket_comments", "CMT-", 5)
    c = {"id": cid, "ticket_id": t["id"], "author": "api", "body": a["body"],
         "internal": bool(a.get("internal", False)), "created_at": TODAY.isoformat()}
    db.table("ticket_comments")[cid] = c
    _history(t["id"], "comment added")
    return {"created": True, "comment": c}


def h_list_ticket_comments(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    rows = [c for c in db.table("ticket_comments").values() if c["ticket_id"] == t["id"]]
    if not a.get("include_internal", True):
        rows = [c for c in rows if not c["internal"]]
    return {"ticket_id": t["id"], "count": len(rows), "comments": rows}


def h_escalate_ticket(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    if t["status"] == "closed":
        return _err(f"Ticket {t['id']} is closed", "Reopen it with reopen_ticket before escalating.")
    level = int(a.get("level", t["escalation_level"] + 1))
    old = t["escalation_level"]
    t["escalation_level"] = level
    t["escalated"] = True
    t["updated_at"] = TODAY.isoformat()
    _history(t["id"], f"escalated level {old} -> {level}: {a['reason']}")
    return {"updated": True, "ticket_id": t["id"], "status": t["status"], "priority": t["priority"],
            "escalation_level": level, "previous_escalation_level": old, "reason": a["reason"]}


def h_close_ticket(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    old, t["status"] = t["status"], "closed"
    t["resolution"] = a["resolution"]
    _history(t["id"], f"closed (was {old})")
    return {"updated": True, "ticket_id": t["id"], "status": "closed", "previous_status": old}


def h_reopen_ticket(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    if t["status"] != "closed":
        return _err(f"Ticket {t['id']} is not closed (status={t['status']})", "Only closed tickets can be reopened.")
    t["status"] = "open"
    _history(t["id"], f"reopened: {a['reason']}")
    return {"updated": True, "ticket_id": t["id"], "status": "open"}


def h_merge_tickets(a):
    src, e = _ticket(a["source_ticket_id"])
    if e:
        return e
    dst, e = _ticket(a["target_ticket_id"])
    if e:
        return e
    if src["id"] == dst["id"]:
        return _err("Cannot merge a ticket into itself", "Pass two different ticket ids.")
    src["status"], src["merged_into"] = "closed", dst["id"]
    _history(src["id"], f"merged into {dst['id']}")
    return {"merged": True, "source_ticket_id": src["id"], "target_ticket_id": dst["id"]}


def h_link_tickets(a):
    t1, e = _ticket(a["ticket_id"])
    if e:
        return e
    t2, e = _ticket(a["related_ticket_id"])
    if e:
        return e
    for x, y in ((t1, t2), (t2, t1)):
        if y["id"] not in x["linked_ticket_ids"]:
            x["linked_ticket_ids"].append(y["id"])
    return {"linked": True, "ticket_id": t1["id"], "linked_ticket_ids": t1["linked_ticket_ids"]}


def h_get_sla_status(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    agent = db.table("agents").get(t["assignee_id"] or "", {})
    return {"ticket_id": t["id"], "priority": t["priority"], "status": t["status"],
            "sla_target_hours": t["sla_target_hours"], "sla_status": t["sla_status"],
            "assignee_id": t["assignee_id"], "assignee_name": agent.get("name")}


def h_list_sla_breaches(a):
    rows = [t for t in db.table("tickets").values() if t["sla_status"] == "breached" and t["status"] != "closed"]
    if a.get("customer_id"):
        rows = [t for t in rows if t["customer_id"] == a["customer_id"]]
    rows = _newest(rows, "created_at")[: _limit(a)]
    return {"count": len(rows), "tickets": [_ticket_summary(t) for t in rows]}


def h_list_ticket_tags(a):
    t, e = _ticket(a["ticket_id"])
    return e or {"ticket_id": t["id"], "tags": t["tags"]}


def h_add_ticket_tag(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    tag = a["tag"].lower()
    if tag not in t["tags"]:
        t["tags"] = sorted(t["tags"] + [tag])
    return {"updated": True, "ticket_id": t["id"], "tags": t["tags"]}


def h_remove_ticket_tag(a):
    t, e = _ticket(a["ticket_id"])
    if e:
        return e
    tag = a["tag"].lower()
    if tag not in t["tags"]:
        return _err(f"Tag '{tag}' is not on {t['id']}", f"Current tags: {t['tags']}")
    t["tags"] = [x for x in t["tags"] if x != tag]
    return {"updated": True, "ticket_id": t["id"], "tags": t["tags"]}


def h_get_ticket_history(a):
    t, e = _ticket(a["ticket_id"])
    return e or {"ticket_id": t["id"], "events": db.table("ticket_history").get(t["id"], [])}


def h_list_agents(a):
    rows = list(db.table("agents").values())
    if a.get("team"):
        rows = [r for r in rows if r["team"] == a["team"]]
    return {"count": len(rows), "agents": rows}


def h_get_agent_workload(a):
    ag, e = _need("agents", a["agent_id"], "Agent", "Call list_agents to get valid AGT-xx ids.")
    if e:
        return e
    rows = [t for t in db.table("tickets").values() if t["assignee_id"] == ag["id"] and t["status"] != "closed"]
    by_p = {p: sum(1 for t in rows if t["priority"] == p) for p in ("low", "medium", "high", "urgent")}
    return {"agent_id": ag["id"], "name": ag["name"], "active_tickets": len(rows), "by_priority": by_p,
            "sla_breached": sum(1 for t in rows if t["sla_status"] == "breached")}


def h_get_ticket_stats_by_customer(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [t for t in db.table("tickets").values() if t["customer_id"] == a["customer_id"]]
    return {"customer_id": a["customer_id"], "total": len(rows),
            "by_status": {s: sum(1 for t in rows if t["status"] == s) for s in ("open", "pending", "closed")},
            "by_priority": {p: sum(1 for t in rows if t["priority"] == p) for p in ("low", "medium", "high", "urgent")},
            "sla_breached_open": sum(1 for t in rows if t["sla_status"] == "breached" and t["status"] != "closed")}


def h_list_tickets_by_agent(a):
    ag, e = _need("agents", a["agent_id"], "Agent", "Call list_agents to get valid AGT-xx ids.")
    if e:
        return e
    rows = [t for t in db.table("tickets").values() if t["assignee_id"] == ag["id"]]
    if a.get("status"):
        rows = [t for t in rows if t["status"] == a["status"]]
    rows = _newest(rows, "created_at")[: _limit(a)]
    return {"agent_id": ag["id"], "count": len(rows), "tickets": [_ticket_summary(t) for t in rows]}


def h_get_csat_score(a):
    rows = [t for t in db.table("tickets").values() if t["csat"] is not None]
    if a.get("customer_id"):
        rows = [t for t in rows if t["customer_id"] == a["customer_id"]]
    if a.get("agent_id"):
        rows = [t for t in rows if t["assignee_id"] == a["agent_id"]]
    avg = round(sum(t["csat"] for t in rows) / len(rows), 2) if rows else None
    return {"customer_id": a.get("customer_id"), "agent_id": a.get("agent_id"), "responses": len(rows),
            "average_csat": avg, "scale": "1-5"}


def h_search_kb_articles(a):
    rows = [k for k in db.table("kb_articles").values() if _match(k["title"] + " " + " ".join(k["tags"]), a["query"])]
    return {"query": a["query"], "count": len(rows),
            "articles": [{"id": k["id"], "title": k["title"], "tags": k["tags"]} for k in rows[: _limit(a, 10)]]}


def h_get_kb_article(a):
    k, e = _need("kb_articles", a["article_id"], "Article", "Use search_kb_articles to find article ids.")
    return e or k


SUPPORT_TOOLS = [
    ("get_ticket", "Fetch the full record of one support ticket by its ticket id. Use it when you already know the "
     "exact id (for example TCK-1042) and need subject, status, priority, assignee, SLA state, tags and escalation "
     "level in one call. Do not use it to find tickets of a customer; use list_tickets_by_customer for that, or "
     "search_tickets for keyword search. Example input: {\"ticket_id\": \"TCK-1042\"}. Returns the ticket object plus "
     "customer_name, or an error with a hint if the id does not exist.",
     {"ticket_id": TICKET_ID}, ["ticket_id"], h_get_ticket),
    ("list_tickets_by_customer", "List the support tickets that belong to one customer, optionally filtered by "
     "status and priority. This is the right tool for questions like 'does customer X have open urgent tickets'. "
     "It needs a customer id (CUS-xxx), not a company name; resolve names with search_customers first. Do not use "
     "list_open_tickets or list_urgent_tickets for a single customer, because those scan every customer. Example "
     "input: {\"customer_id\": \"CUS-007\", \"status\": \"open\", \"priority\": \"urgent\"}. Returns count and a list "
     "of ticket summaries (id, subject, status, priority, assignee_id, sla_status, created_at).",
     {"customer_id": CUSTOMER_ID, "status": TICKET_STATUS, "priority": PRIORITY, "limit": LIMIT},
     ["customer_id"], h_list_tickets_by_customer),
    ("search_tickets", "Keyword search across ticket subjects and tags for all customers. Use it when you know "
     "what the problem is about (for example 'sso login' or 'webhook') but not the ticket id or the customer. Do "
     "not use it to list a known customer's tickets; list_tickets_by_customer is exact and cheaper. Matching is "
     "case-insensitive on any word of the query. Example input: {\"query\": \"webhook 500\", \"status\": \"open\"}. "
     "Returns count and matching ticket summaries, newest first.",
     {"query": _s("Free-text keywords to match against ticket subject and tags, e.g. 'sso login'."),
      "status": TICKET_STATUS, "limit": LIMIT}, ["query"], h_search_tickets),
    ("list_open_tickets", "List open tickets across all customers, optionally filtered by priority or assignee. "
     "Use it for queue-level views such as 'what is open for agent AGT-02 right now'. Pending and closed tickets "
     "are excluded. For one specific customer use list_tickets_by_customer instead, and for urgent tickets "
     "including pending ones use list_urgent_tickets. Example input: {\"priority\": \"high\", \"limit\": 10}. Returns "
     "count and ticket summaries sorted newest first.",
     {"priority": PRIORITY, "assignee_id": AGENT_ID, "limit": LIMIT}, [], h_list_open_tickets),
    ("list_urgent_tickets", "List tickets with priority 'urgent' across the whole company. By default it returns "
     "urgent tickets that are not closed (open or pending); pass status to narrow it. Use it for an on-call or "
     "management overview. It does not filter by customer, so for one customer call list_tickets_by_customer with "
     "priority='urgent'. Example input: {\"status\": \"open\"}. Returns count and ticket summaries with assignee and "
     "SLA status.",
     {"status": TICKET_STATUS, "limit": LIMIT}, [], h_list_urgent_tickets),
    ("create_ticket", "Create a new support ticket for a customer. Use it only when the user explicitly asks to "
     "open or log a new issue; never create tickets just to look something up. The ticket starts in status 'open' "
     "and unassigned, and its SLA target is derived from the priority. Example input: {\"customer_id\": \"CUS-007\", "
     "\"subject\": \"Cannot export CSV\", \"priority\": \"high\"}. Returns created=true and the new ticket summary "
     "including the generated TCK id.",
     {"customer_id": CUSTOMER_ID, "subject": _s("Short title of the problem, under 120 characters."),
      "priority": PRIORITY, "description": _s("Optional longer description of the issue and steps to reproduce.")},
     ["customer_id", "subject"], h_create_ticket),
    ("update_ticket_status", "Change the lifecycle status of a ticket to open, pending or closed. Use it for "
     "generic status changes such as moving a ticket to 'pending' while waiting on the customer. To close with a "
     "resolution note prefer close_ticket, and to bring back a closed ticket prefer reopen_ticket, because those "
     "record the reason in history. Example input: {\"ticket_id\": \"TCK-1077\", \"status\": \"pending\"}. Returns "
     "the new and previous status.",
     {"ticket_id": TICKET_ID, "status": TICKET_STATUS}, ["ticket_id", "status"],
     _update_ticket_field("status", "status")),
    ("update_ticket_priority", "Change the priority of a ticket (low, medium, high, urgent). Use it when the "
     "business impact of an issue has changed. Raising priority does not escalate the ticket to a higher support "
     "tier; use escalate_ticket for that. Changing priority also changes which SLA target applies in reports. "
     "Example input: {\"ticket_id\": \"TCK-1058\", \"priority\": \"urgent\"}. Returns the new and previous priority.",
     {"ticket_id": TICKET_ID, "priority": PRIORITY}, ["ticket_id", "priority"],
     _update_ticket_field("priority", "priority")),
    ("assign_ticket", "Assign a ticket to a support agent, replacing any current assignee. Use list_agents or "
     "get_agent_workload first if you need to pick someone with capacity. Do not use it to find out who owns a "
     "ticket; get_ticket or get_sla_status already return the assignee. Example input: {\"ticket_id\": "
     "\"TCK-1042\", \"agent_id\": \"AGT-06\"}. Returns the new assignee_id and the previous one.",
     {"ticket_id": TICKET_ID, "agent_id": AGENT_ID}, ["ticket_id", "agent_id"], h_assign_ticket),
    ("unassign_ticket", "Remove the current assignee from a ticket so it goes back to the shared queue. Use it "
     "when an agent is unavailable or the ticket was assigned by mistake. To move the ticket directly to another "
     "agent, call assign_ticket instead; unassigning first is not required. Example input: {\"ticket_id\": "
     "\"TCK-1077\"}. Returns assignee_id=null and the previous assignee id.",
     {"ticket_id": TICKET_ID}, ["ticket_id"], h_unassign_ticket),
    ("add_ticket_comment", "Add a comment to a ticket conversation. Set internal=true for a private note visible "
     "only to staff; otherwise the customer sees it. Use it to record findings or reply to the customer, not to "
     "change status or priority. Example input: {\"ticket_id\": \"TCK-1042\", \"body\": \"SSO certificate renewed\", "
     "\"internal\": true}. Returns the created comment with its CMT id and timestamp.",
     {"ticket_id": TICKET_ID, "body": _s("Comment text, plain text or markdown."),
      "internal": _b("True for a staff-only note, false (default) for a public reply.")},
     ["ticket_id", "body"], h_add_ticket_comment),
    ("list_ticket_comments", "List all comments on a ticket in chronological order, including internal notes "
     "unless include_internal is false. Use it to read the conversation or investigation notes. For status "
     "changes and assignment events use get_ticket_history instead, because comments do not contain them. "
     "Example input: {\"ticket_id\": \"TCK-1042\"}. Returns count and a list of comments with author, body, "
     "internal flag and created_at.",
     {"ticket_id": TICKET_ID, "include_internal": _b("Include staff-only notes. Defaults to true.")},
     ["ticket_id"], h_list_ticket_comments),
    ("escalate_ticket", "Escalate a ticket to a higher support tier (level 1 to 3) and record the reason. Use it "
     "when the first-line team cannot resolve the issue or the customer impact is severe. It does not change the "
     "ticket priority or status; use update_ticket_priority for that. Closed tickets must be reopened first. "
     "Example input: {\"ticket_id\": \"TCK-1077\", \"level\": 2, \"reason\": \"payment webhooks failing\"}. Returns "
     "the new escalation_level, the previous level, and the current status and priority.",
     {"ticket_id": TICKET_ID, "level": _i("Target escalation level: 1 = team lead, 2 = tier 2 engineers, 3 = "
                                          "engineering on-call. Defaults to current level + 1.", minimum=1, maximum=3),
      "reason": _s("Why the ticket is being escalated; stored in the ticket history.")},
     ["ticket_id", "reason"], h_escalate_ticket),
    ("close_ticket", "Close a ticket as resolved and store the resolution summary. Use it when the issue is fixed "
     "and confirmed. To close a duplicate, prefer merge_tickets so the history points to the surviving ticket. "
     "Closing stops the SLA clock and allows the customer to leave a CSAT rating. Example input: {\"ticket_id\": "
     "\"TCK-1058\", \"resolution\": \"Cache tuned, dashboard back under 2s\"}. Returns status=closed and the "
     "previous status.",
     {"ticket_id": TICKET_ID, "resolution": _s("Short summary of how the issue was resolved.")},
     ["ticket_id", "resolution"], h_close_ticket),
    ("reopen_ticket", "Reopen a closed ticket because the problem came back or was not really fixed. It only "
     "works on closed tickets; for open or pending tickets use update_ticket_status. The reason is written to the "
     "ticket history so reporting can count reopen rates. Example input: {\"ticket_id\": \"TCK-1013\", \"reason\": "
     "\"customer reports data missing again\"}. Returns status=open.",
     {"ticket_id": TICKET_ID, "reason": _s("Why the ticket is reopened.")}, ["ticket_id", "reason"], h_reopen_ticket),
    ("merge_tickets", "Merge a duplicate ticket (source) into another ticket (target). The source is closed and "
     "marked merged_into the target, so all follow-up happens on the target. Use it for duplicates only; to keep "
     "two related but different issues open, use link_tickets. Example input: {\"source_ticket_id\": \"TCK-1100\", "
     "\"target_ticket_id\": \"TCK-1042\"}. Returns merged=true with both ids.",
     {"source_ticket_id": _s("Duplicate ticket that will be closed, form TCK-xxxx.", pattern=r"^TCK-\d{4}$"),
      "target_ticket_id": _s("Ticket that stays open and receives the merge, form TCK-xxxx.",
                             pattern=r"^TCK-\d{4}$")},
     ["source_ticket_id", "target_ticket_id"], h_merge_tickets),
    ("link_tickets", "Create a two-way 'related' link between two tickets without closing either of them. Use it "
     "when two issues share a root cause, for example an SSO outage affecting two customers. To combine true "
     "duplicates, use merge_tickets instead. Linking is idempotent; linking twice has no extra effect. Example "
     "input: {\"ticket_id\": \"TCK-1042\", \"related_ticket_id\": \"TCK-1077\"}. Returns the updated list of "
     "linked_ticket_ids.",
     {"ticket_id": TICKET_ID, "related_ticket_id": _s("The other ticket, form TCK-xxxx.", pattern=r"^TCK-\d{4}$")},
     ["ticket_id", "related_ticket_id"], h_link_tickets),
    ("get_sla_status", "Get the SLA state of one ticket: target response hours, whether it is ok, at_risk or "
     "breached, and who it is assigned to (id and name). Use it for questions like 'is ticket X breaching SLA and "
     "who owns it'. For a list of all breaching tickets use list_sla_breaches instead. Example input: "
     "{\"ticket_id\": \"TCK-1042\"}. Returns ticket_id, priority, status, sla_target_hours, sla_status, assignee_id "
     "and assignee_name.",
     {"ticket_id": TICKET_ID}, ["ticket_id"], h_get_sla_status),
    ("list_sla_breaches", "List tickets that are not closed and have already breached their SLA, optionally for "
     "one customer. Use it for escalation reviews and daily SLA reports. For the SLA status of one known ticket "
     "use get_sla_status, which also returns the assignee name. Example input: {\"customer_id\": \"CUS-007\"}. "
     "Returns count and ticket summaries with sla_status='breached'.",
     {"customer_id": CUSTOMER_ID, "limit": LIMIT}, [], h_list_sla_breaches),
    ("list_ticket_tags", "Return the tags currently attached to a ticket, such as 'sso', 'api' or 'billing'. Tags "
     "are used for routing and reporting. Use add_ticket_tag or remove_ticket_tag to change them, and "
     "search_tickets to find tickets by tag. Example input: {\"ticket_id\": \"TCK-1077\"}. Returns ticket_id and a "
     "sorted list of lowercase tags.",
     {"ticket_id": TICKET_ID}, ["ticket_id"], h_list_ticket_tags),
    ("add_ticket_tag", "Attach a tag to a ticket for routing or reporting. Tags are lowercase single words such "
     "as 'sso', 'api', 'billing' or 'security'; adding an existing tag is a no-op. Do not use tags to change "
     "priority or status. Example input: {\"ticket_id\": \"TCK-1042\", \"tag\": \"security\"}. Returns the full "
     "updated tag list.",
     {"ticket_id": TICKET_ID, "tag": _s("Tag to add, lowercase single word, e.g. 'sso'.")},
     ["ticket_id", "tag"], h_add_ticket_tag),
    ("remove_ticket_tag", "Remove a tag from a ticket. Returns an error with the current tags if the tag is not "
     "present, so you can correct the spelling. Use list_ticket_tags first if you are unsure which tags exist. "
     "Example input: {\"ticket_id\": \"TCK-1042\", \"tag\": \"bug\"}. Returns the updated tag list.",
     {"ticket_id": TICKET_ID, "tag": _s("Tag to remove, lowercase.")}, ["ticket_id", "tag"], h_remove_ticket_tag),
    ("get_ticket_history", "Return the audit trail of a ticket: creation, status and priority changes, "
     "assignments, escalations and merges, each with date and actor. Use it to answer 'what happened to this "
     "ticket and when'. Conversation text is not included; use list_ticket_comments for that. Example input: "
     "{\"ticket_id\": \"TCK-1077\"}. Returns ticket_id and a chronological list of events.",
     {"ticket_id": TICKET_ID}, ["ticket_id"], h_get_ticket_history),
    ("list_agents", "List support agents with their id, name, team (tier1 or tier2) and email. Use it to "
     "translate an agent id like AGT-03 into a name, or to choose someone to assign. For how busy an agent is, "
     "use get_agent_workload, and for the tickets they own use list_tickets_by_agent. Example input: {\"team\": "
     "\"tier2\"}. Returns count and the agent list.",
     {"team": _s("Optional team filter.", enum=["tier1", "tier2"])}, [], h_list_agents),
    ("get_agent_workload", "Summarise the current workload of one support agent: number of active (not closed) "
     "tickets, breakdown by priority and how many of them breach SLA. Use it before assigning new work. It does "
     "not list the tickets themselves; use list_tickets_by_agent for that. Example input: {\"agent_id\": "
     "\"AGT-03\"}. Returns agent_id, name, active_tickets, by_priority and sla_breached.",
     {"agent_id": AGENT_ID}, ["agent_id"], h_get_agent_workload),
    ("get_ticket_stats_by_customer", "Return aggregate ticket counts for one customer: total, by status, by "
     "priority and number of open SLA breaches. Use it for account reviews and health checks where you need "
     "numbers rather than individual tickets. To see the actual tickets, call list_tickets_by_customer. Example "
     "input: {\"customer_id\": \"CUS-007\"}. Returns customer_id, total, by_status, by_priority and "
     "sla_breached_open.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_ticket_stats_by_customer),
    ("list_tickets_by_agent", "List tickets assigned to one support agent, optionally filtered by status. Use it "
     "for agent queue reviews and hand-overs. For numbers only (counts by priority) use get_agent_workload; for a "
     "customer's tickets use list_tickets_by_customer. Example input: {\"agent_id\": \"AGT-03\", \"status\": "
     "\"open\"}. Returns agent_id, count and ticket summaries newest first.",
     {"agent_id": AGENT_ID, "status": TICKET_STATUS, "limit": LIMIT}, ["agent_id"], h_list_tickets_by_agent),
    ("get_csat_score", "Compute the average customer satisfaction (CSAT, 1 to 5) from rated closed tickets. "
     "Filter by customer_id, by agent_id, or neither for the company-wide score. Use it for quality reviews; it "
     "is not an account health score, which comes from get_account_health in CRM. Example input: "
     "{\"customer_id\": \"CUS-007\"}. Returns number of responses and average_csat (null when there are no "
     "ratings).",
     {"customer_id": CUSTOMER_ID, "agent_id": AGENT_ID}, [], h_get_csat_score),
    ("search_kb_articles", "Search the internal knowledge base for help articles by keyword, for example 'sso "
     "okta' or 'webhook errors'. Use it to find troubleshooting guides you can send to a customer. It does not "
     "search tickets; use search_tickets for that. Example input: {\"query\": \"configure SSO\"}. Returns matching "
     "articles with id, title and tags; call get_kb_article to read one in full.",
     {"query": _s("Keywords describing the topic, e.g. 'reset password'."), "limit": LIMIT},
     ["query"], h_search_kb_articles),
    ("get_kb_article", "Fetch the full text of one knowledge base article by id. Use it after search_kb_articles "
     "when you need the actual instructions to quote or send. Article ids look like KB-003. Example input: "
     "{\"article_id\": \"KB-003\"}. Returns id, title, tags, body and updated_at.",
     {"article_id": KB_ID}, ["article_id"], h_get_kb_article),
]


# ======================================================================================
# CRM (30)
# ======================================================================================

def h_get_customer(a):
    c, e = _customer(a["customer_id"])
    return e or c


def h_search_customers(a):
    q = a["query"].lower().strip()
    rows = [c for c in db.table("customers").values()
            if q in c["name"].lower() or q in c["email"].lower() or _match(c["name"], q)]
    rows.sort(key=lambda c: (q not in c["name"].lower(), c["id"]))
    return {"query": a["query"], "count": len(rows[: _limit(a, 10)]),
            "customers": [{k: c[k] for k in ("id", "name", "email", "tier")} for c in rows[: _limit(a, 10)]]}


def h_list_customers_by_tier(a):
    rows = [c for c in db.table("customers").values() if c["tier"] == a["tier"]][: _limit(a, 50)]
    return {"tier": a["tier"], "count": len(rows), "customers": [{k: c[k] for k in ("id", "name", "tier")} for c in rows]}


def h_update_customer_tier(a):
    c, e = _customer(a["customer_id"])
    if e:
        return e
    old, c["tier"] = c["tier"], a["tier"]
    return {"updated": True, "customer_id": c["id"], "tier": c["tier"], "previous_tier": old,
            "note": "Billing plan is unchanged; use change_subscription_plan to change what the customer pays."}


def h_get_account_health(a):
    c, e = _customer(a["customer_id"])
    if e:
        return e
    tickets = [t for t in db.table("tickets").values() if t["customer_id"] == c["id"] and t["status"] != "closed"]
    overdue = [i for i in db.table("invoices").values() if i["customer_id"] == c["id"] and i["status"] == "overdue"]
    score = c["health_score"]
    return {"customer_id": c["id"], "health_score": score,
            "band": "healthy" if score >= 75 else "watch" if score >= 50 else "at_risk",
            "signals": {"active_tickets": len(tickets),
                        "urgent_active_tickets": sum(1 for t in tickets if t["priority"] == "urgent"),
                        "overdue_invoices": len(overdue)}}


def h_get_account_owner(a):
    c, e = _customer(a["customer_id"])
    if e:
        return e
    rep = db.table("reps")[c["account_owner_id"]]
    return {"customer_id": c["id"], "owner_id": rep["id"], "owner_name": rep["name"], "owner_email": rep["email"]}


def h_list_contacts(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [x for x in db.table("contacts").values() if x["customer_id"] == a["customer_id"]]
    return {"customer_id": a["customer_id"], "count": len(rows), "contacts": rows}


def h_get_contact(a):
    x, e = _need("contacts", a["contact_id"], "Contact", "Use list_contacts or search_contacts to find ids.")
    return e or x


def h_create_contact(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    cid = db.next_id("contacts", "CON-", 4)
    x = {"id": cid, "customer_id": a["customer_id"], "name": a["name"], "email": a["email"],
         "phone": a.get("phone"), "role": a.get("role", "Other")}
    db.table("contacts")[cid] = x
    return {"created": True, "contact": x}


def h_update_contact(a):
    x, e = _need("contacts", a["contact_id"], "Contact", "Use list_contacts or search_contacts to find ids.")
    if e:
        return e
    changed = {k: a[k] for k in ("email", "phone", "role", "name") if k in a}
    if not changed:
        return _err("Nothing to update", "Pass at least one of: name, email, phone, role.")
    x.update(changed)
    return {"updated": True, "contact": x}


def h_search_contacts(a):
    q = a["query"].lower()
    rows = [x for x in db.table("contacts").values()
            if q in x["name"].lower() or q in x["email"].lower() or q in x["role"].lower()]
    return {"query": a["query"], "count": len(rows[: _limit(a)]), "contacts": rows[: _limit(a)]}


def h_get_deal(a):
    d, e = _need("deals", a["deal_id"], "Deal", "Use list_deals_by_customer or search_deals to find ids.")
    return e or d


def h_list_deals_by_customer(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [d for d in db.table("deals").values() if d["customer_id"] == a["customer_id"]]
    if a.get("open_only"):
        rows = [d for d in rows if d["stage"] not in ("closed_won", "closed_lost")]
    return {"customer_id": a["customer_id"], "count": len(rows), "deals": _newest(rows, "expected_close")}


def h_search_deals(a):
    rows = list(db.table("deals").values())
    if a.get("query"):
        rows = [d for d in rows if _match(d["name"], a["query"])]
    if a.get("stage"):
        rows = [d for d in rows if d["stage"] == a["stage"]]
    if a.get("min_value_usd") is not None:
        rows = [d for d in rows if d["value_usd"] >= a["min_value_usd"]]
    rows = _newest(rows, "expected_close")[: _limit(a)]
    return {"count": len(rows), "deals": rows}


def h_create_deal(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    did = db.next_id("deals", "DEAL-", 4)
    d = {"id": did, "customer_id": a["customer_id"], "name": a["name"], "stage": a.get("stage", "prospecting"),
         "value_usd": a["value_usd"], "expected_close": a.get("expected_close", (TODAY + timedelta(days=90)).isoformat()),
         "owner_id": db.table("customers")[a["customer_id"]]["account_owner_id"]}
    db.table("deals")[did] = d
    return {"created": True, "deal": d}


def _deal_update(field: str, value_fn):
    def handler(a):
        d, e = _need("deals", a["deal_id"], "Deal", "Use list_deals_by_customer or search_deals to find ids.")
        if e:
            return e
        old = d[field]
        d[field] = value_fn(a)
        if field == "stage" and old in ("closed_won", "closed_lost") and a.get("stage") not in ("closed_won",
                                                                                                 "closed_lost"):
            d["reopened"] = True
        if "reason" in a:
            d["lost_reason"] = a["reason"]
        return {"updated": True, "deal_id": d["id"], field: d[field], f"previous_{field}": old}
    return handler


def h_list_opportunities(a):
    rows = [d for d in db.table("deals").values() if d["stage"] not in ("closed_won", "closed_lost")]
    if a.get("owner_id"):
        rows = [d for d in rows if d["owner_id"] == a["owner_id"]]
    if a.get("stage"):
        rows = [d for d in rows if d["stage"] == a["stage"]]
    rows = sorted(rows, key=lambda d: -d["value_usd"])[: _limit(a)]
    return {"count": len(rows), "opportunities": rows}


def h_get_pipeline_summary(a):
    rows = list(db.table("deals").values())
    if a.get("owner_id"):
        rows = [d for d in rows if d["owner_id"] == a["owner_id"]]
    out = {}
    for d in rows:
        s = out.setdefault(d["stage"], {"count": 0, "value_usd": 0})
        s["count"] += 1
        s["value_usd"] += d["value_usd"]
    open_value = sum(v["value_usd"] for k, v in out.items() if k not in ("closed_won", "closed_lost"))
    return {"owner_id": a.get("owner_id"), "by_stage": out, "open_pipeline_usd": open_value}


def h_log_activity(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    aid = db.next_id("activities", "ACT-", 4)
    x = {"id": aid, "customer_id": a["customer_id"], "type": a["type"], "summary": a["summary"],
         "date": a.get("date", TODAY.isoformat()), "by": "api"}
    db.table("activities")[aid] = x
    return {"created": True, "activity": x}


def h_list_activities(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [x for x in db.table("activities").values() if x["customer_id"] == a["customer_id"]]
    if a.get("type"):
        rows = [x for x in rows if x["type"] == a["type"]]
    rows = _newest(rows, "date")[: _limit(a)]
    return {"customer_id": a["customer_id"], "count": len(rows), "activities": rows}


def h_get_last_activity(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = _newest([x for x in db.table("activities").values() if x["customer_id"] == a["customer_id"]], "date")
    if not rows:
        return {"customer_id": a["customer_id"], "last_activity": None, "days_since": None}
    last = rows[0]
    return {"customer_id": a["customer_id"], "last_activity": last,
            "days_since": (TODAY - date.fromisoformat(last["date"])).days}


def h_schedule_follow_up(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    fid = db.next_id("follow_ups", "FUP-", 4)
    x = {"id": fid, "customer_id": a["customer_id"], "due": a["due"], "note": a["note"], "done": False}
    db.table("follow_ups")[fid] = x
    return {"created": True, "follow_up": x}


def h_list_follow_ups(a):
    rows = list(db.table("follow_ups").values())
    if a.get("customer_id"):
        rows = [x for x in rows if x["customer_id"] == a["customer_id"]]
    if not a.get("include_done", False):
        rows = [x for x in rows if not x["done"]]
    rows = sorted(rows, key=lambda x: x["due"])[: _limit(a)]
    return {"count": len(rows), "follow_ups": [{**x, "overdue": x["due"] < TODAY.isoformat()} for x in rows]}


def h_add_customer_note(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    nid = db.next_id("customer_notes", "NOTE-", 4)
    x = {"id": nid, "customer_id": a["customer_id"], "author": "api", "body": a["body"],
         "created_at": TODAY.isoformat()}
    db.table("customer_notes")[nid] = x
    return {"created": True, "note": x}


def h_list_customer_notes(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = _newest([x for x in db.table("customer_notes").values() if x["customer_id"] == a["customer_id"]],
                   "created_at")
    return {"customer_id": a["customer_id"], "count": len(rows), "notes": rows}


def h_get_renewal_forecast(a):
    days = int(a.get("days_ahead", 90))
    end = (TODAY + timedelta(days=days)).isoformat()
    subs = [s for s in db.table("subscriptions").values()
            if s["status"] in ("active", "past_due") and TODAY.isoformat() <= s["renewal_date"] <= end]
    subs.sort(key=lambda s: s["renewal_date"])
    return {"window_days": days, "count": len(subs), "renewing_mrr_usd": sum(s["mrr_usd"] for s in subs),
            "renewals": [{k: s[k] for k in ("id", "customer_id", "plan", "mrr_usd", "renewal_date")} for s in subs]}


def h_list_churn_risks(a):
    th = int(a.get("max_health_score", 50))
    rows = [c for c in db.table("customers").values() if c["health_score"] < th]
    rows.sort(key=lambda c: c["health_score"])
    return {"threshold": th, "count": len(rows),
            "customers": [{k: c[k] for k in ("id", "name", "tier", "health_score")} for c in rows[: _limit(a)]]}


CRM_TOOLS = [
    ("get_customer", "Fetch the master record of one customer account by id: company name, tier, contact and "
     "billing emails, account owner id, health score, country and tax id. Use it when you have a CUS id and need "
     "basic account facts. If you only know the company name, call search_customers first. For billing balance "
     "use get_account_balance, and for health signals use get_account_health. Example input: {\"customer_id\": "
     "\"CUS-007\"}. Returns the customer object.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_customer),
    ("search_customers", "Find customer accounts by company name or email fragment and return their CUS ids. "
     "This is the only way to turn a company name such as 'ACME Corp' into a customer id, which almost every "
     "other tool requires. Matching is case-insensitive and partial. Do not use it to search contacts (people); "
     "use search_contacts for that. Example input: {\"query\": \"ACME\"}. Returns count and a list of customers "
     "with id, name, email and tier, best match first.",
     {"query": _s("Company name or part of it, or an email/domain fragment, e.g. 'acme'."), "limit": LIMIT},
     ["query"], h_search_customers),
    ("list_customers_by_tier", "List all customers on a given tier: free, pro or enterprise. Use it for segment "
     "reports and campaigns, for example 'which enterprise customers do we have'. It does not include revenue; "
     "for MRR use get_mrr_summary in billing. Example input: {\"tier\": \"enterprise\"}. Returns tier, count and "
     "customers with id, name and tier.",
     {"tier": TIER, "limit": LIMIT}, ["tier"], h_list_customers_by_tier),
    ("update_customer_tier", "Change the CRM tier label of a customer (free, pro, enterprise). This only updates "
     "the account classification used for routing and reporting; it does not change billing. To change what the "
     "customer pays, call change_subscription_plan in billing. Example input: {\"customer_id\": \"CUS-012\", "
     "\"tier\": \"pro\"}. Returns the new and previous tier and a reminder about billing.",
     {"customer_id": CUSTOMER_ID, "tier": TIER}, ["customer_id", "tier"], h_update_customer_tier),
    ("get_account_health", "Return the account health score (0 to 100) of a customer with a band (healthy, "
     "watch, at_risk) and the live signals behind it: active tickets, urgent active tickets and overdue invoices. "
     "Use it for account reviews and churn conversations about one customer. For a list of risky customers use "
     "list_churn_risks. Example input: {\"customer_id\": \"CUS-007\"}. Returns customer_id, health_score, band and "
     "signals.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_account_health),
    ("get_account_owner", "Return the sales representative who owns a customer account, with id, name and "
     "email. Use it to know whom to loop in about renewals, deals or escalations. This is not the support agent "
     "of a ticket; the ticket assignee comes from get_ticket or get_sla_status. Example input: {\"customer_id\": "
     "\"CUS-007\"}. Returns customer_id, owner_id, owner_name and owner_email.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_account_owner),
    ("list_contacts", "List the people (contacts) recorded for one customer account with name, role, email and "
     "phone. Use it to find who to talk to at a customer, for example the CFO for an invoice dispute. To find a "
     "person across all accounts by name or email, use search_contacts. Example input: {\"customer_id\": "
     "\"CUS-007\"}. Returns customer_id, count and contacts.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_list_contacts),
    ("get_contact", "Fetch one contact person by contact id (CON-xxxx), including which customer they belong "
     "to, role, email and phone. Use it after list_contacts or search_contacts when you need a single record. "
     "Customer accounts are fetched with get_customer, not this tool. Example input: {\"contact_id\": "
     "\"CON-0015\"}. Returns the contact object or a not-found error with a hint.",
     {"contact_id": CONTACT_ID}, ["contact_id"], h_get_contact),
    ("create_contact", "Add a new contact person to a customer account. Use it only when the user asks to record "
     "a new person; do not create contacts to look something up. Name and email are required, role and phone are "
     "optional. Example input: {\"customer_id\": \"CUS-007\", \"name\": \"Tran Van A\", \"email\": "
     "\"a@acme.example.com\", \"role\": \"CFO\"}. Returns created=true and the new contact with its CON id.",
     {"customer_id": CUSTOMER_ID, "name": _s("Full name of the person."),
      "email": _s("Work email address.", format="email"), "phone": _s("Phone number with country code."),
      "role": _s("Job title or role, e.g. 'CFO', 'IT Admin'.")},
     ["customer_id", "name", "email"], h_create_contact),
    ("update_contact", "Update fields of an existing contact person: name, email, phone or role. Only the fields "
     "you pass are changed. Use it to correct contact data; to change the billing email of an account use "
     "update_billing_email in billing instead. Example input: {\"contact_id\": \"CON-0015\", \"phone\": "
     "\"+84 912345678\"}. Returns the updated contact.",
     {"contact_id": CONTACT_ID, "name": _s("New full name."), "email": _s("New email address.", format="email"),
      "phone": _s("New phone number."), "role": _s("New job title.")}, ["contact_id"], h_update_contact),
    ("search_contacts", "Search contact persons across all customer accounts by name, email or role fragment, "
     "for example 'CFO' or 'nguyen'. Use it when you do not know which customer a person belongs to. It does not "
     "search companies; use search_customers to find accounts. Example input: {\"query\": \"CFO\"}. Returns count "
     "and contacts with their customer_id.",
     {"query": _s("Name, email or role fragment, case-insensitive."), "limit": LIMIT}, ["query"], h_search_contacts),
    ("get_deal", "Fetch one sales deal by id: customer, name, stage, value in USD, expected close date and "
     "owner. Use it when you know the DEAL id. To find the deals of a customer use list_deals_by_customer; to "
     "search by name, stage or size use search_deals. Example input: {\"deal_id\": \"DEAL-0312\"}. Returns the "
     "deal object.",
     {"deal_id": DEAL_ID}, ["deal_id"], h_get_deal),
    ("list_deals_by_customer", "List the sales deals of one customer, newest expected close first. Set "
     "open_only=true to hide closed_won and closed_lost deals, which answers 'what deal is currently in progress "
     "with this customer and at which stage'. For pipeline-wide views use list_opportunities or "
     "get_pipeline_summary. Example input: {\"customer_id\": \"CUS-007\", \"open_only\": true}. Returns "
     "customer_id, count and deals with stage and value_usd.",
     {"customer_id": CUSTOMER_ID, "open_only": _b("Only deals that are not closed. Defaults to false.")},
     ["customer_id"], h_list_deals_by_customer),
    ("search_deals", "Search deals across all customers by name keyword, stage and minimum value. Use it for "
     "questions like 'large deals in negotiation' or 'renewal deals'. For one customer's deals use "
     "list_deals_by_customer, which is exact. Example input: {\"stage\": \"negotiation\", \"min_value_usd\": "
     "20000}. Returns count and matching deals sorted by expected close date.",
     {"query": _s("Keyword in the deal name, e.g. 'renewal'."), "stage": DEAL_STAGE,
      "min_value_usd": _n("Only deals worth at least this many USD.", minimum=0), "limit": LIMIT},
     [], h_search_deals),
    ("create_deal", "Create a new sales deal for a customer. Use it only when the user explicitly asks to open "
     "an opportunity. The owner is copied from the customer's account owner and the stage defaults to "
     "prospecting. Example input: {\"customer_id\": \"CUS-007\", \"name\": \"Add 50 seats\", \"value_usd\": 12000}. "
     "Returns created=true and the deal with its new DEAL id.",
     {"customer_id": CUSTOMER_ID, "name": _s("Short deal name."),
      "value_usd": _n("Expected contract value in USD.", minimum=0), "stage": DEAL_STAGE,
      "expected_close": _s("Expected close date YYYY-MM-DD.", pattern=ISO_DATE)},
     ["customer_id", "name", "value_usd"], h_create_deal),
    ("update_deal_stage", "Move a deal to another pipeline stage such as qualification, proposal or "
     "negotiation. For closing a deal prefer close_deal_won or close_deal_lost, which make the outcome explicit "
     "and store a loss reason. Example input: {\"deal_id\": \"DEAL-0312\", \"stage\": \"proposal\"}. Returns the "
     "new and previous stage.",
     {"deal_id": DEAL_ID, "stage": DEAL_STAGE}, ["deal_id", "stage"], _deal_update("stage", lambda a: a["stage"])),
    ("update_deal_value", "Change the expected value (USD) of a deal after a new quote or scope change. It does "
     "not change the stage. Use get_deal first if you need the current value for comparison. Example input: "
     "{\"deal_id\": \"DEAL-0312\", \"value_usd\": 40000}. Returns the new and previous value_usd.",
     {"deal_id": DEAL_ID, "value_usd": _n("New expected value in USD.", minimum=0)},
     ["deal_id", "value_usd"], _deal_update("value_usd", lambda a: a["value_usd"])),
    ("close_deal_won", "Mark a deal as won (stage closed_won). Use it when the customer has signed. It does not "
     "create a subscription or invoice; billing changes are separate tools. Example input: {\"deal_id\": "
     "\"DEAL-0312\"}. Returns stage=closed_won and the previous stage.",
     {"deal_id": DEAL_ID}, ["deal_id"], _deal_update("stage", lambda a: "closed_won")),
    ("close_deal_lost", "Mark a deal as lost (stage closed_lost) and store the reason, for example 'price' or "
     "'chose competitor'. Use it when the customer declined. Example input: {\"deal_id\": \"DEAL-0331\", "
     "\"reason\": \"budget frozen\"}. Returns stage=closed_lost and the previous stage.",
     {"deal_id": DEAL_ID, "reason": _s("Why the deal was lost.")}, ["deal_id", "reason"],
     _deal_update("stage", lambda a: "closed_lost")),
    ("list_opportunities", "List open deals (not closed) across all customers, largest first, optionally "
     "filtered by owner or stage. Use it for pipeline reviews of a sales rep or a stage. For one customer use "
     "list_deals_by_customer, and for totals per stage use get_pipeline_summary. Example input: {\"owner_id\": "
     "\"REP-02\"}. Returns count and opportunities.",
     {"owner_id": REP_ID, "stage": DEAL_STAGE, "limit": LIMIT}, [], h_list_opportunities),
    ("get_pipeline_summary", "Aggregate the sales pipeline by stage: number of deals and total USD value per "
     "stage, plus total open pipeline value. Optionally restrict to one owner. Use it for forecasts and "
     "dashboards when you need totals, not individual deals. Example input: {\"owner_id\": \"REP-02\"}. Returns "
     "by_stage and open_pipeline_usd.",
     {"owner_id": REP_ID}, [], h_get_pipeline_summary),
    ("log_activity", "Record a sales or account activity for a customer: a call, email, meeting or demo with a "
     "short summary. Use it when the user asks to log an interaction. It is not a support ticket comment; use "
     "add_ticket_comment for ticket conversations. Example input: {\"customer_id\": \"CUS-007\", \"type\": "
     "\"call\", \"summary\": \"Discussed renewal pricing\"}. Returns the created activity.",
     {"customer_id": CUSTOMER_ID, "type": _s("Kind of interaction.", enum=["call", "email", "meeting", "demo"]),
      "summary": _s("One-line summary of what happened."), "date": _s("Date YYYY-MM-DD, defaults to today.",
                                                                       pattern=ISO_DATE)},
     ["customer_id", "type", "summary"], h_log_activity),
    ("list_activities", "List recent sales activities (calls, emails, meetings, demos) for one customer, newest "
     "first, optionally by type. Use it to review the relationship history. For only the most recent touchpoint "
     "use get_last_activity. Example input: {\"customer_id\": \"CUS-007\", \"type\": \"meeting\"}. Returns "
     "customer_id, count and activities.",
     {"customer_id": CUSTOMER_ID, "type": _s("Optional type filter.", enum=["call", "email", "meeting", "demo"]),
      "limit": LIMIT}, ["customer_id"], h_list_activities),
    ("get_last_activity", "Return the most recent sales activity with a customer and how many days ago it "
     "happened. Use it to spot neglected accounts quickly. For the full history use list_activities. Example "
     "input: {\"customer_id\": \"CUS-007\"}. Returns last_activity (or null) and days_since.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_last_activity),
    ("schedule_follow_up", "Create a follow-up task for a customer with a due date and note, for example 'send "
     "quote'. Use it when the user asks to be reminded to contact a customer. It is not a calendar invite and "
     "does not notify the customer. Example input: {\"customer_id\": \"CUS-007\", \"due\": \"2026-01-20\", "
     "\"note\": \"Call CFO about INV-2291\"}. Returns the created follow-up.",
     {"customer_id": CUSTOMER_ID, "due": _s("Due date YYYY-MM-DD.", pattern=ISO_DATE),
      "note": _s("What needs to be done.")}, ["customer_id", "due", "note"], h_schedule_follow_up),
    ("list_follow_ups", "List follow-up tasks, optionally for one customer, sorted by due date, with an overdue "
     "flag. Completed tasks are hidden unless include_done=true. Use it for a rep's to-do list. Example input: "
     "{\"customer_id\": \"CUS-007\"}. Returns count and follow_ups.",
     {"customer_id": CUSTOMER_ID, "include_done": _b("Also return completed tasks. Defaults to false."),
      "limit": LIMIT}, [], h_list_follow_ups),
    ("add_customer_note", "Attach a free-text internal note to a customer account, for example preferences or "
     "context from a meeting. Notes are account-level; for a ticket-level note use add_ticket_comment with "
     "internal=true. Example input: {\"customer_id\": \"CUS-007\", \"body\": \"Prefers email over phone\"}. "
     "Returns the created note.",
     {"customer_id": CUSTOMER_ID, "body": _s("Note text.")}, ["customer_id", "body"], h_add_customer_note),
    ("list_customer_notes", "List internal account notes for one customer, newest first. Use it to get context "
     "before a call. Ticket comments are not included; use list_ticket_comments for those. Example input: "
     "{\"customer_id\": \"CUS-007\"}. Returns customer_id, count and notes with author and date.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_list_customer_notes),
    ("get_renewal_forecast", "Forecast upcoming subscription renewals within a time window (default 90 days): "
     "which customers renew, on which date, and the MRR at stake. Use it for renewal planning across the "
     "company. For one customer's renewal date use get_subscription in billing. Example input: {\"days_ahead\": "
     "60}. Returns count, renewing_mrr_usd and the list of renewals.",
     {"days_ahead": _i("Size of the window in days from today, 1 to 365. Defaults to 90.", minimum=1, maximum=365)},
     [], h_get_renewal_forecast),
    ("list_churn_risks", "List customers whose account health score is below a threshold (default 50), lowest "
     "first. Use it to prioritise retention work. For details about one customer use get_account_health. Example "
     "input: {\"max_health_score\": 60}. Returns threshold, count and customers with health_score.",
     {"max_health_score": _i("Return customers with health score strictly below this value. Defaults to 50.",
                             minimum=1, maximum=100), "limit": LIMIT}, [], h_list_churn_risks),
]


# ======================================================================================
# BILLING (30)
# ======================================================================================

def _invoice(iid: str):
    return _need("invoices", iid, "Invoice", "Use list_invoices_by_customer or search_invoices to find ids.")


def _sub(sid: str):
    return _need("subscriptions", sid, "Subscription", "Use list_subscriptions_by_customer to find the SUB id.")


def h_get_invoice(a):
    inv, e = _invoice(a["invoice_id"])
    return e or _invoice_view(inv)


def h_list_invoices_by_customer(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [i for i in db.table("invoices").values() if i["customer_id"] == a["customer_id"]]
    if a.get("status"):
        rows = [i for i in rows if i["status"] == a["status"]]
    rows = _newest(rows, "issued_at")[: _limit(a)]
    return {"customer_id": a["customer_id"], "count": len(rows), "invoices": [_invoice_view(i) for i in rows]}


def h_get_latest_invoice(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = _newest([i for i in db.table("invoices").values()
                    if i["customer_id"] == a["customer_id"] and i["status"] != "void"], "issued_at")
    if not rows:
        return {"customer_id": a["customer_id"], "invoice": None}
    return {"customer_id": a["customer_id"], "invoice": _invoice_view(rows[0])}


def h_list_overdue_invoices(a):
    rows = [i for i in db.table("invoices").values() if i["status"] == "overdue"]
    if a.get("customer_id"):
        rows = [i for i in rows if i["customer_id"] == a["customer_id"]]
    rows = [_invoice_view(i) for i in rows]
    if a.get("min_days_overdue"):
        rows = [i for i in rows if i["days_overdue"] >= a["min_days_overdue"]]
    rows.sort(key=lambda i: -i["days_overdue"])
    rows = rows[: _limit(a)]
    return {"count": len(rows), "total_overdue_usd": sum(i["amount_usd"] for i in rows), "invoices": rows}


def h_search_invoices(a):
    rows = list(db.table("invoices").values())
    if a.get("status"):
        rows = [i for i in rows if i["status"] == a["status"]]
    if a.get("min_amount_usd") is not None:
        rows = [i for i in rows if i["amount_usd"] >= a["min_amount_usd"]]
    if a.get("max_amount_usd") is not None:
        rows = [i for i in rows if i["amount_usd"] <= a["max_amount_usd"]]
    if a.get("issued_after"):
        rows = [i for i in rows if i["issued_at"] >= a["issued_after"]]
    if a.get("issued_before"):
        rows = [i for i in rows if i["issued_at"] <= a["issued_before"]]
    rows = _newest(rows, "issued_at")[: _limit(a)]
    return {"count": len(rows), "invoices": [_invoice_view(i) for i in rows]}


def h_send_invoice_reminder(a):
    inv, e = _invoice(a["invoice_id"])
    if e:
        return e
    if inv["status"] in ("paid", "void"):
        return _err(f"Invoice {inv['id']} is {inv['status']}", "Reminders can only be sent for open or overdue invoices.")
    inv["reminders_sent"] += 1
    to = db.table("customers")[inv["customer_id"]]["billing_email"]
    return {"sent": True, "invoice_id": inv["id"], "to": to, "reminders_sent": inv["reminders_sent"]}


def h_void_invoice(a):
    inv, e = _invoice(a["invoice_id"])
    if e:
        return e
    if inv["status"] == "paid":
        return _err(f"Invoice {inv['id']} is already paid", "Use issue_refund on the payment instead of voiding.")
    old, inv["status"] = inv["status"], "void"
    inv["void_reason"] = a["reason"]
    return {"updated": True, "invoice_id": inv["id"], "status": "void", "previous_status": old}


def h_get_payment(a):
    p, e = _need("payments", a["payment_id"], "Payment", "Use list_payments_by_customer to find PAY ids.")
    return e or p


def h_get_payment_status(a):
    inv, e = _invoice(a["invoice_id"])
    if e:
        return e
    pays = [p for p in db.table("payments").values() if p["invoice_id"] == inv["id"]]
    paid = sum(p["amount_usd"] for p in pays if p["status"] == "succeeded")
    return {"invoice_id": inv["id"], "invoice_status": inv["status"], "amount_usd": inv["amount_usd"],
            "paid_usd": paid, "remaining_usd": max(0, inv["amount_usd"] - paid) if inv["status"] != "void" else 0,
            "days_overdue": _days_overdue(inv), "payments": pays}


def h_list_payments_by_customer(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = _newest([p for p in db.table("payments").values() if p["customer_id"] == a["customer_id"]], "date")
    if a.get("status"):
        rows = [p for p in rows if p["status"] == a["status"]]
    return {"customer_id": a["customer_id"], "count": len(rows[: _limit(a)]), "payments": rows[: _limit(a)]}


def h_record_payment(a):
    inv, e = _invoice(a["invoice_id"])
    if e:
        return e
    if inv["status"] in ("paid", "void"):
        return _err(f"Invoice {inv['id']} is {inv['status']}", "Payments can only be recorded on open/overdue invoices.")
    pid = db.next_id("payments", "PAY-", 4)
    p = {"id": pid, "invoice_id": inv["id"], "customer_id": inv["customer_id"], "amount_usd": a["amount_usd"],
         "date": TODAY.isoformat(), "status": "succeeded", "failure_reason": None,
         "method_id": a.get("method_id") or f"PM-{int(inv['customer_id'][4:]):04d}"}
    db.table("payments")[pid] = p
    paid = sum(x["amount_usd"] for x in db.table("payments").values()
               if x["invoice_id"] == inv["id"] and x["status"] == "succeeded")
    if paid >= inv["amount_usd"]:
        inv["status"] = "paid"
    return {"created": True, "payment": p, "invoice_status": inv["status"]}


def h_retry_payment(a):
    p, e = _need("payments", a["payment_id"], "Payment", "Use list_failed_payments to find failed PAY ids.")
    if e:
        return e
    if p["status"] != "failed":
        return _err(f"Payment {p['id']} is {p['status']}", "Only failed payments can be retried.")
    p["status"], p["failure_reason"] = "pending", None
    return {"updated": True, "payment_id": p["id"], "status": "pending",
            "note": "Retry submitted to the payment processor; check get_payment later."}


def h_list_failed_payments(a):
    rows = [p for p in db.table("payments").values() if p["status"] == "failed"]
    if a.get("customer_id"):
        rows = [p for p in rows if p["customer_id"] == a["customer_id"]]
    rows = _newest(rows, "date")[: _limit(a)]
    return {"count": len(rows), "payments": rows}


def h_issue_refund(a):
    p, e = _need("payments", a["payment_id"], "Payment", "Use list_payments_by_customer to find PAY ids.")
    if e:
        return e
    if p["status"] != "succeeded":
        return _err(f"Payment {p['id']} is {p['status']}", "Only succeeded payments can be refunded.")
    if a["amount_usd"] > p["amount_usd"]:
        return _err("Refund exceeds payment amount", f"Maximum refundable is {p['amount_usd']} USD.")
    rid = db.next_id("refunds", "REF-", 4)
    r = {"id": rid, "payment_id": p["id"], "customer_id": p["customer_id"], "amount_usd": a["amount_usd"],
         "reason": a["reason"], "status": "pending", "date": TODAY.isoformat()}
    db.table("refunds")[rid] = r
    return {"created": True, "refund": r}


def h_get_refund(a):
    r, e = _need("refunds", a["refund_id"], "Refund", "Use list_refunds to find REF ids.")
    return e or r


def h_list_refunds(a):
    rows = list(db.table("refunds").values())
    if a.get("customer_id"):
        rows = [r for r in rows if r["customer_id"] == a["customer_id"]]
    rows = _newest(rows, "date")[: _limit(a)]
    return {"count": len(rows), "refunds": rows}


def h_get_subscription(a):
    s, e = _sub(a["subscription_id"])
    return e or s


def h_list_subscriptions_by_customer(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [s for s in db.table("subscriptions").values() if s["customer_id"] == a["customer_id"]]
    return {"customer_id": a["customer_id"], "count": len(rows), "subscriptions": rows}


def _sub_update(fn):
    def handler(a):
        s, e = _sub(a["subscription_id"])
        if e:
            return e
        before = dict(s)
        res = fn(s, a)
        if isinstance(res, dict) and "error" in res:
            return res
        return {"updated": True, "subscription": s,
                "changed": {k: {"from": before.get(k), "to": s[k]} for k in s if before.get(k) != s[k]}}
    return handler


def _change_plan(s, a):
    prices = {"free": 0, "pro": 490, "enterprise": 4800}
    s["plan"], s["mrr_usd"] = a["plan"], prices[a["plan"]]


def _cancel(s, a):
    if s["status"] == "canceled":
        return _err(f"{s['id']} is already canceled", "Nothing to do.")
    s["status"], s["cancel_reason"] = "canceled", a["reason"]


def _pause(s, a):
    if s["status"] != "active":
        return _err(f"{s['id']} is {s['status']}", "Only active subscriptions can be paused.")
    s["status"], s["paused_months"] = "paused", int(a.get("months", 1))


def _resume(s, a):
    if s["status"] != "paused":
        return _err(f"{s['id']} is {s['status']}", "Only paused subscriptions can be resumed.")
    s["status"] = "active"


def _apply_coupon(s, a):
    c = db.table("coupons").get(a["coupon_code"].upper())
    if not c or not c["active"]:
        return _err(f"Coupon {a['coupon_code']} is invalid or inactive", "Call list_coupons to see active codes.")
    s["coupon"] = c["code"]


def h_list_coupons(a):
    rows = list(db.table("coupons").values())
    if a.get("active_only", True):
        rows = [c for c in rows if c["active"]]
    return {"count": len(rows), "coupons": rows}


def h_get_dunning_status(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    overdue = [_invoice_view(i) for i in db.table("invoices").values()
               if i["customer_id"] == a["customer_id"] and i["status"] == "overdue"]
    worst = max((i["days_overdue"] for i in overdue), default=0)
    stage = "none" if not overdue else "reminder" if worst < 15 else "final_notice" if worst < 45 else "suspension"
    return {"customer_id": a["customer_id"], "dunning_stage": stage, "overdue_invoices": len(overdue),
            "max_days_overdue": worst, "reminders_sent": sum(i["reminders_sent"] for i in overdue)}


def h_get_account_balance(a):
    c, e = _customer(a["customer_id"])
    if e:
        return e
    unpaid = [i for i in db.table("invoices").values()
              if i["customer_id"] == c["id"] and i["status"] in ("open", "overdue")]
    return {"customer_id": c["id"], "customer_name": c["name"], "currency": "USD",
            "outstanding_usd": sum(i["amount_usd"] for i in unpaid),
            "overdue_usd": sum(i["amount_usd"] for i in unpaid if i["status"] == "overdue"),
            "unpaid_invoice_ids": sorted(i["id"] for i in unpaid)}


def h_list_payment_methods(a):
    _, e = _customer(a["customer_id"])
    if e:
        return e
    rows = [p for p in db.table("payment_methods").values() if p["customer_id"] == a["customer_id"]]
    return {"customer_id": a["customer_id"], "count": len(rows), "payment_methods": rows}


def h_update_billing_email(a):
    c, e = _customer(a["customer_id"])
    if e:
        return e
    old, c["billing_email"] = c["billing_email"], a["email"]
    return {"updated": True, "customer_id": c["id"], "billing_email": c["billing_email"], "previous": old}


def h_get_tax_info(a):
    c, e = _customer(a["customer_id"])
    if e:
        return e
    rate = {"VN": 10, "SG": 9, "TH": 7, "JP": 10, "US": 0}[c["country"]]
    return {"customer_id": c["id"], "country": c["country"], "tax_id": c["tax_id"], "vat_rate_percent": rate,
            "tax_exempt": rate == 0}


def h_get_mrr_summary(a):
    subs = [s for s in db.table("subscriptions").values() if s["status"] in ("active", "past_due")]
    by_plan: dict[str, dict] = {}
    for s in subs:
        p = by_plan.setdefault(s["plan"], {"subscriptions": 0, "mrr_usd": 0})
        p["subscriptions"] += 1
        p["mrr_usd"] += s["mrr_usd"]
    return {"total_mrr_usd": sum(s["mrr_usd"] for s in subs), "active_subscriptions": len(subs), "by_plan": by_plan}


BILLING_TOOLS = [
    ("get_invoice", "Fetch one invoice by its id with amount, currency, issue date, due date, status (open, "
     "overdue, paid, void), number of reminders sent and computed days_overdue. Use it when you know the INV id. "
     "To find a customer's most recent invoice use get_latest_invoice; to list them use "
     "list_invoices_by_customer. Example input: {\"invoice_id\": \"INV-2291\"}. Returns the invoice object.",
     {"invoice_id": INVOICE_ID}, ["invoice_id"], h_get_invoice),
    ("list_invoices_by_customer", "List the invoices of one customer, newest issue date first, optionally "
     "filtered by status. Each row includes days_overdue. Use it for billing history and to check which invoices "
     "are unpaid. For only the newest invoice call get_latest_invoice; for company-wide overdue lists call "
     "list_overdue_invoices. Example input: {\"customer_id\": \"CUS-007\", \"status\": \"overdue\"}. Returns "
     "customer_id, count and invoices.",
     {"customer_id": CUSTOMER_ID, "status": INVOICE_STATUS, "limit": LIMIT}, ["customer_id"],
     h_list_invoices_by_customer),
    ("get_latest_invoice", "Return the most recent invoice of a customer by issue date, ignoring voided "
     "invoices, including whether it has been paid (status paid / open / overdue) and days_overdue. This is the "
     "best tool for 'has the latest invoice of customer X been paid'. It needs a CUS id; resolve names with "
     "search_customers. Example input: {\"customer_id\": \"CUS-007\"}. Returns customer_id and invoice (or null "
     "if the customer has no invoices).",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_latest_invoice),
    ("list_overdue_invoices", "List unpaid invoices that are past their due date, across all customers or for "
     "one customer, sorted by most days overdue. Use it for collections work and dunning reports. It does not "
     "include open invoices that are not yet due; for the total amount a customer owes use get_account_balance. "
     "Example input: {\"min_days_overdue\": 30}. Returns count, total_overdue_usd and invoices with "
     "days_overdue.",
     {"customer_id": CUSTOMER_ID, "min_days_overdue": _i("Only invoices at least this many days overdue.",
                                                          minimum=0), "limit": LIMIT}, [], h_list_overdue_invoices),
    ("search_invoices", "Search invoices across all customers by status, amount range and issue date range. Use "
     "it for finance questions such as 'invoices above 5000 USD issued in December'. For one customer prefer "
     "list_invoices_by_customer. Dates use YYYY-MM-DD. Example input: {\"min_amount_usd\": 5000, "
     "\"issued_after\": \"2025-12-01\"}. Returns count and matching invoices newest first.",
     {"status": INVOICE_STATUS, "min_amount_usd": _n("Minimum amount in USD.", minimum=0),
      "max_amount_usd": _n("Maximum amount in USD.", minimum=0),
      "issued_after": _s("Earliest issue date YYYY-MM-DD (inclusive).", pattern=ISO_DATE),
      "issued_before": _s("Latest issue date YYYY-MM-DD (inclusive).", pattern=ISO_DATE), "limit": LIMIT},
     [], h_search_invoices),
    ("send_invoice_reminder", "Email a payment reminder for an open or overdue invoice to the customer's billing "
     "email and increase its reminders_sent counter. Use it only when the user asks to remind the customer. It "
     "fails for paid or void invoices. Example input: {\"invoice_id\": \"INV-2291\"}. Returns sent=true, the "
     "recipient address and the new reminder count.",
     {"invoice_id": INVOICE_ID}, ["invoice_id"], h_send_invoice_reminder),
    ("void_invoice", "Cancel (void) an invoice that was issued by mistake so it no longer counts as owed. Paid "
     "invoices cannot be voided; refund the payment with issue_refund instead. A reason is required for the "
     "audit log. Example input: {\"invoice_id\": \"INV-2201\", \"reason\": \"duplicate invoice\"}. Returns "
     "status=void and the previous status.",
     {"invoice_id": INVOICE_ID, "reason": _s("Why the invoice is voided.")}, ["invoice_id", "reason"],
     h_void_invoice),
    ("get_payment", "Fetch one payment transaction by PAY id: invoice, customer, amount, date, status "
     "(succeeded, failed, pending), failure reason and payment method. Use it when you know the payment id. To "
     "check whether an invoice is paid, use get_payment_status with the invoice id instead. Example input: "
     "{\"payment_id\": \"PAY-0101\"}. Returns the payment object.",
     {"payment_id": PAYMENT_ID}, ["payment_id"], h_get_payment),
    ("get_payment_status", "Check how much of an invoice has been paid: invoice status, amount, paid_usd, "
     "remaining_usd, days_overdue and the payment transactions applied to it. Use it to answer 'is invoice X "
     "paid' when you know the invoice id. If you only know the customer, call get_latest_invoice or "
     "list_invoices_by_customer first. Example input: {\"invoice_id\": \"INV-2291\"}. Returns the payment "
     "summary for that invoice.",
     {"invoice_id": INVOICE_ID}, ["invoice_id"], h_get_payment_status),
    ("list_payments_by_customer", "List payment transactions made by one customer, newest first, optionally "
     "filtered by status. Use it for payment history and reconciliation. For failed payments across all "
     "customers use list_failed_payments. Example input: {\"customer_id\": \"CUS-007\"}. Returns customer_id, "
     "count and payments with invoice_id, amount, date and status.",
     {"customer_id": CUSTOMER_ID, "status": _s("Optional status filter.", enum=["succeeded", "failed", "pending"]),
      "limit": LIMIT}, ["customer_id"], h_list_payments_by_customer),
    ("record_payment", "Record a payment received for an open or overdue invoice, for example a bank transfer "
     "confirmed by finance. If the paid total reaches the invoice amount the invoice becomes paid. Use it only "
     "when the user explicitly reports a payment. Example input: {\"invoice_id\": \"INV-2291\", \"amount_usd\": "
     "4800}. Returns the new payment and the resulting invoice_status.",
     {"invoice_id": INVOICE_ID, "amount_usd": _n("Amount received in USD.", exclusiveMinimum=0),
      "method_id": _s("Payment method id PM-xxxx; defaults to the customer's default method.",
                      pattern=r"^PM-\d{4}$")}, ["invoice_id", "amount_usd"], h_record_payment),
    ("retry_payment", "Retry a failed card or bank payment through the payment processor. Only payments with "
     "status failed can be retried; the status becomes pending. Find candidates with list_failed_payments. "
     "Example input: {\"payment_id\": \"PAY-0110\"}. Returns the payment id and status=pending.",
     {"payment_id": PAYMENT_ID}, ["payment_id"], h_retry_payment),
    ("list_failed_payments", "List failed payment attempts, optionally for one customer, newest first, with the "
     "failure reason (card_declined, insufficient_funds). Use it for dunning and retry campaigns. For all "
     "payments of a customer use list_payments_by_customer. Example input: {\"customer_id\": \"CUS-014\"}. "
     "Returns count and failed payments.",
     {"customer_id": CUSTOMER_ID, "limit": LIMIT}, [], h_list_failed_payments),
    ("issue_refund", "Refund part or all of a succeeded payment back to the customer, with a reason. The refund "
     "cannot exceed the original payment amount. Use it only when the user explicitly asks for a refund; it is "
     "not the same as voiding an unpaid invoice (void_invoice). Example input: {\"payment_id\": \"PAY-0101\", "
     "\"amount_usd\": 1200, \"reason\": \"service_issue\"}. Returns the created refund with status pending.",
     {"payment_id": PAYMENT_ID, "amount_usd": _n("Refund amount in USD.", exclusiveMinimum=0),
      "reason": _s("Refund reason.", enum=["duplicate", "service_issue", "goodwill", "other"])},
     ["payment_id", "amount_usd", "reason"], h_issue_refund),
    ("get_refund", "Fetch one refund by REF id with the original payment, customer, amount, reason, status and "
     "date. Use it to check the progress of a known refund. To list refunds use list_refunds. Example input: "
     "{\"refund_id\": \"REF-0004\"}. Returns the refund object.",
     {"refund_id": REFUND_ID}, ["refund_id"], h_get_refund),
    ("list_refunds", "List refunds, optionally for one customer, newest first. Use it for finance reviews or to "
     "check whether a customer has already been refunded. Example input: {\"customer_id\": \"CUS-008\"}. Returns "
     "count and refunds with payment_id, amount_usd, reason and status.",
     {"customer_id": CUSTOMER_ID, "limit": LIMIT}, [], h_list_refunds),
    ("get_subscription", "Fetch one subscription by SUB id: plan (free, pro, enterprise), status (active, "
     "past_due, paused, canceled), MRR in USD, seats, coupon and next renewal date. Use it for 'what plan is the "
     "customer on and when does it renew'. If you only have the customer id, call "
     "list_subscriptions_by_customer. Example input: {\"subscription_id\": \"SUB-0007\"}. Returns the "
     "subscription object.",
     {"subscription_id": SUB_ID}, ["subscription_id"], h_get_subscription),
    ("list_subscriptions_by_customer", "List the subscriptions of one customer (normally exactly one) with "
     "plan, status, MRR, seats and renewal date. This is the easiest way to get the current plan from a customer "
     "id. The CRM tier from get_customer is a label and may differ from the billed plan. Example input: "
     "{\"customer_id\": \"CUS-007\"}. Returns customer_id, count and subscriptions.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_list_subscriptions_by_customer),
    ("change_subscription_plan", "Move a subscription to another plan (free, pro, enterprise) and update its MRR "
     "accordingly. Use it only when the user asks to upgrade or downgrade. It does not change the CRM tier label; "
     "use update_customer_tier for that. Example input: {\"subscription_id\": \"SUB-0012\", \"plan\": \"pro\"}. "
     "Returns the updated subscription and the changed fields.",
     {"subscription_id": SUB_ID, "plan": PLAN}, ["subscription_id", "plan"], _sub_update(_change_plan)),
    ("cancel_subscription", "Cancel a subscription at the end of the current period and store the reason. Use "
     "it only on an explicit request; for a temporary stop use pause_subscription. Already canceled "
     "subscriptions return an error. Example input: {\"subscription_id\": \"SUB-0031\", \"reason\": \"moved to "
     "competitor\"}. Returns the updated subscription with status canceled.",
     {"subscription_id": SUB_ID, "reason": _s("Cancellation reason.")}, ["subscription_id", "reason"],
     _sub_update(_cancel)),
    ("pause_subscription", "Temporarily pause an active subscription for 1 to 6 months; billing stops during "
     "the pause. Use resume_subscription to end the pause early. Only active subscriptions can be paused. "
     "Example input: {\"subscription_id\": \"SUB-0019\", \"months\": 2}. Returns the updated subscription with "
     "status paused.",
     {"subscription_id": SUB_ID, "months": _i("Pause length in months, 1 to 6. Defaults to 1.", minimum=1,
                                              maximum=6)}, ["subscription_id"], _sub_update(_pause)),
    ("resume_subscription", "Resume a paused subscription immediately so billing restarts. It fails for "
     "subscriptions that are not paused; canceled subscriptions need a new plan instead. Example input: "
     "{\"subscription_id\": \"SUB-0019\"}. Returns the updated subscription with status active.",
     {"subscription_id": SUB_ID}, ["subscription_id"], _sub_update(_resume)),
    ("apply_coupon", "Apply an active coupon code to a subscription, for example WELCOME10. Codes are "
     "case-insensitive; inactive or unknown codes return an error with a hint. Use list_coupons to see which "
     "codes exist. Example input: {\"subscription_id\": \"SUB-0007\", \"coupon_code\": \"LOYAL15\"}. Returns the "
     "updated subscription with the coupon field set.",
     {"subscription_id": SUB_ID, "coupon_code": _s("Coupon code, e.g. 'ANNUAL20'.")},
     ["subscription_id", "coupon_code"], _sub_update(_apply_coupon)),
    ("list_coupons", "List coupon codes with percent_off, duration in months and whether they are active. By "
     "default only active coupons are returned. Use it before apply_coupon or to answer pricing questions. "
     "Example input: {\"active_only\": false}. Returns count and coupons.",
     {"active_only": _b("Only active coupons. Defaults to true.")}, [], h_list_coupons),
    ("get_dunning_status", "Return the collections (dunning) stage of a customer based on overdue invoices: "
     "none, reminder, final_notice or suspension, plus the number of overdue invoices, the worst days overdue "
     "and reminders sent. Use it before contacting a customer about unpaid bills. For the exact amount owed use "
     "get_account_balance. Example input: {\"customer_id\": \"CUS-007\"}. Returns the dunning summary.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_dunning_status),
    ("get_account_balance", "Return how much a customer currently owes: total outstanding USD across open and "
     "overdue invoices, the overdue part, and the unpaid invoice ids. This answers 'what is the total debt / "
     "outstanding balance of customer X'. It needs a CUS id; resolve a company name with search_customers. "
     "Example input: {\"customer_id\": \"CUS-007\"}. Returns customer_id, customer_name, currency, "
     "outstanding_usd, overdue_usd and unpaid_invoice_ids.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_account_balance),
    ("list_payment_methods", "List the stored payment methods of a customer (card or bank transfer) with last "
     "four digits and which one is the default. Use it before record_payment or when a payment failed. Example "
     "input: {\"customer_id\": \"CUS-007\"}. Returns customer_id, count and payment_methods.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_list_payment_methods),
    ("update_billing_email", "Change the email address that receives invoices and payment reminders for a "
     "customer. This is account-level billing data; contact persons are edited with update_contact in CRM. "
     "Example input: {\"customer_id\": \"CUS-007\", \"email\": \"ap@acme.example.com\"}. Returns the new and "
     "previous billing email.",
     {"customer_id": CUSTOMER_ID, "email": _s("New billing email address.", format="email")},
     ["customer_id", "email"], h_update_billing_email),
    ("get_tax_info", "Return tax settings of a customer: country, tax id, VAT rate in percent and whether the "
     "account is tax exempt. Use it to explain the tax line on an invoice. Example input: {\"customer_id\": "
     "\"CUS-007\"}. Returns customer_id, country, tax_id, vat_rate_percent and tax_exempt.",
     {"customer_id": CUSTOMER_ID}, ["customer_id"], h_get_tax_info),
    ("get_mrr_summary", "Return company-wide monthly recurring revenue (MRR): total USD, number of billable "
     "subscriptions (active or past_due) and breakdown per plan. Use it for finance dashboards; it takes no "
     "customer id. For one customer's MRR use get_subscription or list_subscriptions_by_customer. Example input: "
     "{}. Returns total_mrr_usd, active_subscriptions and by_plan.",
     {}, [], h_get_mrr_summary),
]


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

# Câu bổ sung cho các tool ngắn: nói rõ ý nghĩa dữ liệu trả về hoặc lúc nên chọn tool này.
_EXTRA = {
    "list_coupons": "percent_off applies to the subscription price for duration_months billing cycles, after which "
                    "the normal plan price resumes automatically.",
    "get_mrr_summary": "MRR counts only active and past_due subscriptions; paused and canceled subscriptions "
                       "contribute zero, and coupons are not deducted.",
    "get_kb_article": "Article bodies are written for customers, so they can be quoted or linked directly in a "
                      "public ticket reply.",
    "list_agents": "tier1 agents handle first response, tier2 agents receive escalated tickets (escalation level 2 "
                   "and above).",
    "get_pipeline_summary": "Closed stages are included in by_stage for win/loss analysis but excluded from "
                            "open_pipeline_usd.",
    "get_refund": "status 'pending' means the refund was submitted but the money has not left our account yet; "
                  "'processed' means it was sent.",
    "retry_payment": "The processor needs a few minutes, so do not report the payment as paid until get_payment "
                     "shows succeeded.",
    "close_deal_won": "Won deals still count in get_pipeline_summary under closed_won so revenue reports stay "
                      "complete.",
    "get_renewal_forecast": "Only active and past_due subscriptions are included because paused or canceled ones "
                            "will not renew automatically.",
    "resume_subscription": "Billing restarts on the next cycle; no invoice is issued for the paused months.",
    "get_payment": "failure_reason is null unless status is failed, in which case it explains why the processor "
                   "declined the charge.",
    "send_invoice_reminder": "Customers already in final_notice dunning (see get_dunning_status) usually need a "
                             "call from the account owner instead.",
    "get_contact": "The returned customer_id can be passed to get_customer to see which company the person works "
                   "for.",
    "get_last_activity": "days_since is computed against today's date; values above 60 usually mean the account "
                         "needs attention.",
    "list_payment_methods": "Only the last four digits of a card are ever returned; full card numbers are never "
                            "available to tools.",
    "list_customer_notes": "Notes are internal and must not be quoted to the customer.",
    "list_ticket_tags": "Common tags are sso, api, billing, mobile, performance, onboarding, integration, security, "
                        "bug and how-to.",
    "get_deal": "value_usd is the expected contract value, not revenue already invoiced.",
    "get_ticket_history": "Each event has 'at' (date), 'event' (what changed, including old and new values) and "
                          "'by' (who made the change).",
    "get_tax_info": "vat_rate_percent is applied on top of the invoice amount; a tax-exempt customer has rate 0.",
    "get_csat_score": "Only closed tickets with a rating are counted, so a small number of responses makes the "
                      "average unreliable.",
    "list_refunds": "A payment can have several partial refunds; add their amounts to get the total refunded.",
    "update_deal_value": "The change is visible immediately in list_opportunities and get_pipeline_summary.",
    "get_subscription": "past_due means the last renewal charge failed and dunning is in progress; check "
                        "get_dunning_status for details.",
    "get_invoice": "days_overdue is 0 for paid, void and not-yet-due invoices.",
    "pause_subscription": "Pausing keeps all data and seats; the renewal date moves forward by the paused months.",
    "unassign_ticket": "Unassigned open tickets appear in list_open_tickets without an assignee_id.",
    "list_failed_payments": "Each failed payment can be retried once with retry_payment.",
    "close_deal_lost": "Lost deals are kept for reporting and can be reopened later with update_deal_stage.",
    "get_account_owner": "The owner is also the default owner of any new deal created for this customer.",
    "list_sla_breaches": "Closed tickets that breached in the past are excluded; use get_ticket_history to audit "
                         "them.",
    "update_billing_email": "Future invoices and reminders go to the new address; past emails are not resent.",
}


def _build_registry() -> dict[str, ToolSpec]:
    reg: dict[str, ToolSpec] = {}
    for domain, items in (("support", SUPPORT_TOOLS), ("crm", CRM_TOOLS), ("billing", BILLING_TOOLS)):
        for name, desc, props, required, handler in items:
            if name in _EXTRA:
                desc = f"{desc} {_EXTRA[name]}"
            assert name not in reg, f"trùng tên tool {name}"
            reg[name] = ToolSpec(name, domain, _def(name, desc, props, required, domain), handler)
    return reg


TOOLS: dict[str, ToolSpec] = _build_registry()


def build_catalog(scale: int = 90) -> dict[str, ToolSpec]:
    """90 tool gốc, cộng thêm tool nhiễu (domain khác) cho đến khi đủ `scale` tool."""
    if scale <= len(TOOLS):
        return dict(TOOLS)
    from backend.noise_tools import noise_tools  # import muộn để tránh vòng lặp

    catalog = dict(TOOLS)
    for spec in noise_tools(scale - len(TOOLS)):
        catalog[spec.name] = spec
    return catalog


# --------------------------------------------------------------------------------------
# Thực thi tool: dùng chung cho chế độ A (gọi trực tiếp) và chế độ B (qua run_tool)
# --------------------------------------------------------------------------------------

_VALIDATORS: dict[str, Draft202012Validator] = {}


def _validator(spec: ToolSpec) -> Draft202012Validator:
    v = _VALIDATORS.get(spec.name)
    if v is None:
        v = Draft202012Validator(spec.definition["function"]["parameters"])
        _VALIDATORS[spec.name] = v
    return v


def validate_arguments(spec: ToolSpec, arguments: Any) -> dict | None:
    """Trả về None nếu hợp lệ, hoặc dict lỗi kèm gợi ý cho model tự sửa."""
    if not isinstance(arguments, dict):
        return _err("arguments must be a JSON object", "Pass arguments as an object, e.g. {\"customer_id\": \"CUS-007\"}.")
    errors = sorted(_validator(spec).iter_errors(arguments), key=lambda e: list(e.path))
    if not errors:
        return None
    params = spec.definition["function"]["parameters"]
    required = params.get("required", [])
    missing = [r for r in required if r not in arguments]
    unknown = [k for k in arguments if k not in params["properties"]]
    msgs = [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in errors[:5]]
    hint = []
    if missing:
        hint.append(f"missing required field(s): {missing}")
    if unknown:
        hint.append(f"unknown field(s) {unknown}; allowed: {list(params['properties'])}")
    hint.append("Fix the arguments to match the tool's parameters schema and call again.")
    return {"error": "invalid arguments for " + spec.name + ": " + "; ".join(msgs), "hint": " ".join(hint)}


def suggest_names(name: str, catalog: dict[str, ToolSpec], n: int = 3) -> list[str]:
    return difflib.get_close_matches(name, list(catalog), n=n, cutoff=0.5)


def execute(name: str, arguments: Any, catalog: dict[str, ToolSpec] | None = None) -> dict:
    """Kiểm tra tên + tham số rồi chạy handler. Không bao giờ ném exception."""
    catalog = catalog if catalog is not None else TOOLS
    spec = catalog.get(name)
    if spec is None:
        close = suggest_names(name, catalog)
        return _err(f"unknown tool '{name}'",
                    f"Did you mean: {close}?" if close else "Use search_tools to find the exact tool name.")
    bad = validate_arguments(spec, arguments)
    if bad:
        return bad
    try:
        return spec.handler(arguments)
    except Exception as exc:  # lỗi lập trình trong handler: vẫn trả về cho model, không crash vòng lặp
        return _err(f"internal error in {name}: {type(exc).__name__}: {exc}", "Try different arguments.")


def tool_json(definitions: list[dict]) -> str:
    """Serialize danh sách định nghĩa tool như khi gửi lên API (dùng để đếm byte/token)."""
    return json.dumps(definitions, ensure_ascii=False)
