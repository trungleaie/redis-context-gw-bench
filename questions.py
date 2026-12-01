"""8 câu hỏi benchmark, luật chấm, và bộ nhãn retrieval để đo recall@k (không cần LLM).

Luật chấm chỉ là heuristic: must_all (mọi regex phải khớp) và must_not (không regex nào được khớp),
không phân biệt hoa thường. Khi sai, benchmark in nguyên câu trả lời và log từng bước để người
đọc tự đánh giá. KHÔNG sửa luật chấm hay dữ liệu cho khớp với câu trả lời của model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from backend import db


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    domains: tuple[str, ...]
    expected_tools: tuple[str, ...]
    must_all: tuple[str, ...] = ()
    must_not: tuple[str, ...] = ()
    # Kiểm tra trạng thái dữ liệu sau khi chạy (cho câu có thao tác ghi). Trả None nếu đạt, hoặc lý do trượt.
    state_check: Callable[[], str | None] | None = field(default=None, compare=False)
    note: str = ""


def _check_escalated() -> str | None:
    t = db.table("tickets")["TCK-1077"]
    if t.get("escalation_level", 0) < 2:
        return f"state: TCK-1077 chưa được escalate lên level 2 (escalation_level={t.get('escalation_level')})"
    return None


QUESTIONS: list[Question] = [
    Question(
        id="q1_default",
        text=("Khách hàng ACME Corp (mã CUS-007) đang có ticket nào mở với mức ưu tiên urgent không? "
              "Và hóa đơn gần nhất của họ đã được thanh toán chưa?"),
        domains=("support", "billing"),
        expected_tools=("list_tickets_by_customer", "get_latest_invoice"),
        must_all=(r"TCK-1042", r"TCK-1077", r"INV-2291",
                  r"overdue|quá hạn|chưa (được )?(thanh toán|trả)|unpaid"),
        must_not=(r"TCK-(?!1042\b|1077\b)\d{4}",),
        note="Câu mặc định: support + billing.",
    ),
    Question(
        id="q2_support",
        text="Ticket TCK-1042 đang giao cho ai và tình trạng SLA thế nào?",
        domains=("support",),
        expected_tools=("get_sla_status",),
        must_all=(r"AGT-03|Lê Hoàng Nam", r"breach|vi phạm|quá hạn SLA|trễ SLA"),
    ),
    Question(
        id="q3_three_domains",
        text=("Với khách CUS-007: liệt kê ticket urgent đang mở, deal hiện đang ở stage nào, "
              "và gói subscription hiện tại là gì?"),
        domains=("support", "crm", "billing"),
        expected_tools=("list_tickets_by_customer", "list_deals_by_customer", "list_subscriptions_by_customer"),
        must_all=(r"TCK-1042", r"TCK-1077", r"negotiation|đàm phán|thương lượng", r"enterprise"),
    ),
    Question(
        id="q4_name_only",
        text="Tổng số tiền ACME Corp đang nợ chúng ta hiện nay là bao nhiêu?",
        domains=("crm", "billing"),
        expected_tools=("search_customers", "get_account_balance"),
        must_all=(r"4[.,]?800",),
        note="Chỉ cho tên công ty: phải qua search_customers để lấy CUS-007.",
    ),
    Question(
        id="q5_crm",
        text="Khách CUS-007 đang có deal nào chưa đóng? Deal đó ở stage nào và giá trị bao nhiêu?",
        domains=("crm",),
        expected_tools=("list_deals_by_customer",),
        must_all=(r"DEAL-0312", r"negotiation|đàm phán|thương lượng", r"36[.,]?000"),
    ),
    Question(
        id="q6_billing",
        text="Hóa đơn INV-2291 có số tiền bao nhiêu, hạn thanh toán ngày nào và đã quá hạn bao nhiêu ngày?",
        domains=("billing",),
        expected_tools=("get_invoice",),
        must_all=(r"4[.,]?800", r"2026-01-03|0?3/0?1/2026|3 tháng 1|03-01-2026|ngày 3/1",
                  r"\b12\s*(ngày|days?)"),
    ),
    Question(
        id="q7_write_read",
        text=("Hãy escalate ticket TCK-1077 lên level 2 với lý do 'webhook lỗi ảnh hưởng thanh toán', "
              "rồi cho tôi biết mức escalation và trạng thái hiện tại của ticket."),
        domains=("support",),
        expected_tools=("escalate_ticket", "get_ticket"),
        must_all=(r"TCK-1077", r"(level|cấp|mức|tier)\s*2", r"open|mở"),
        state_check=_check_escalated,
        note="Thao tác ghi rồi đọc lại; ngoài regex còn kiểm tra dữ liệu backend sau khi chạy.",
    ),
    Question(
        id="q8_none",
        text="Khách hàng CUS-023 hiện có ticket urgent nào đang mở không?",
        domains=("support",),
        expected_tools=("list_tickets_by_customer",),
        must_all=(r"không|no\b|none|chưa có",),
        must_not=(r"TCK-\d{4}",),
        note="Đáp án là 'không có'; mọi mã ticket xuất hiện đều bị tính sai.",
    ),
]

QUESTIONS_BY_ID = {q.id: q for q in QUESTIONS}
DEFAULT_QUESTION = QUESTIONS[0]


@dataclass
class Grade:
    correct: bool | None  # None = chưa chấm (câu tự nhập không có luật chấm)
    reasons: list[str]

    def to_dict(self) -> dict:
        return {"correct": self.correct, "reasons": self.reasons}


def grade(question: Question | None, answer: str, hit_max_steps: bool = False) -> Grade:
    if question is None:
        return Grade(None, ["chưa chấm (câu hỏi tự nhập, không có luật chấm)"])
    reasons = []
    if hit_max_steps:
        reasons.append("chạm MAX_STEPS")
    for pat in question.must_all:
        if not re.search(pat, answer or "", re.IGNORECASE):
            reasons.append(f"thiếu must_all: /{pat}/")
    for pat in question.must_not:
        m = re.search(pat, answer or "", re.IGNORECASE)
        if m:
            reasons.append(f"khớp must_not: /{pat}/ (\"{m.group(0)}\")")
    if question.state_check is not None:
        bad = question.state_check()
        if bad:
            reasons.append(bad)
    return Grade(not reasons, reasons)


# --------------------------------------------------------------------------------------
# Bộ nhãn retrieval: query -> tool mong đợi. Dùng để đo recall@k của bước search, không cần LLM.
# --------------------------------------------------------------------------------------

RETRIEVAL_LABELS: list[tuple[str, str]] = [
    # Tiếng Anh
    ("list open urgent tickets for a customer", "list_tickets_by_customer"),
    ("get the latest invoice of a customer", "get_latest_invoice"),
    ("who is assigned to a ticket and is it breaching SLA", "get_sla_status"),
    ("find customer id by company name", "search_customers"),
    ("total outstanding balance a customer owes", "get_account_balance"),
    ("current subscription plan of a customer", "list_subscriptions_by_customer"),
    ("open deals of a customer and their pipeline stage", "list_deals_by_customer"),
    ("escalate a ticket to tier 2 engineers", "escalate_ticket"),
    ("refund a payment to the customer", "issue_refund"),
    ("failed card payments", "list_failed_payments"),
    ("customers at risk of churning", "list_churn_risks"),
    ("send a payment reminder email for an invoice", "send_invoice_reminder"),
    ("help article about configuring SSO", "search_kb_articles"),
    ("monthly recurring revenue for the company", "get_mrr_summary"),
    # Tiếng Việt
    ("hóa đơn gần nhất của khách hàng", "get_latest_invoice"),
    ("danh sách ticket của một khách hàng", "list_tickets_by_customer"),
    ("tìm mã khách hàng theo tên công ty", "search_customers"),
    ("tổng công nợ của khách hàng", "get_account_balance"),
    ("ai đang xử lý ticket và tình trạng SLA", "get_sla_status"),
    ("hoàn tiền một giao dịch thanh toán cho khách", "issue_refund"),
    ("gửi email nhắc khách thanh toán hóa đơn", "send_invoice_reminder"),
    ("người phụ trách tài khoản của khách hàng", "get_account_owner"),
    ("chuyển ticket lên cấp hỗ trợ cao hơn", "escalate_ticket"),
    ("đổi gói cước subscription của khách", "change_subscription_plan"),
    ("các hóa đơn đã quá hạn thanh toán", "list_overdue_invoices"),
]


def recall_at_k(search_fn, k: int, labels=RETRIEVAL_LABELS) -> tuple[float, list[dict]]:
    """search_fn(query, k) -> [tên tool]. Trả (recall, danh sách chi tiết từng query)."""
    rows = []
    for query, expected in labels:
        names = search_fn(query, max(k, 10))
        rank = names.index(expected) + 1 if expected in names else None
        rows.append({"query": query, "expected": expected, "rank": rank, "hit": rank is not None and rank <= k,
                     "top": names[:k]})
    return sum(r["hit"] for r in rows) / len(rows), rows
