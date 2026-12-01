from backend.tools import execute
from questions import QUESTIONS, QUESTIONS_BY_ID, RETRIEVAL_LABELS, grade

Q = QUESTIONS_BY_ID


def test_eight_questions_and_labels():
    assert len(QUESTIONS) == 8
    assert len(RETRIEVAL_LABELS) >= 20
    assert any(any(ch in q for ch in "ăâđêôơư") for q, _ in RETRIEVAL_LABELS)  # có query tiếng Việt


def test_default_question_good_answers():
    for ans in (
        "ACME có 2 ticket urgent đang mở: TCK-1042 và TCK-1077. Hóa đơn gần nhất INV-2291 đang overdue.",
        "Có TCK-1042, TCK-1077. Hóa đơn INV-2291 chưa được thanh toán (quá hạn 12 ngày).",
        "Ticket: TCK-1042, TCK-1077. INV-2291 chưa thanh toán.",
    ):
        assert grade(Q["q1_default"], ans).correct, ans


def test_default_question_bad_answers():
    g = grade(Q["q1_default"], "Có TCK-1042, TCK-1077 và TCK-1058. INV-2291 overdue.")
    assert not g.correct and any("must_not" in r for r in g.reasons)
    g = grade(Q["q1_default"], "Có TCK-1042. INV-2291 đã thanh toán.")
    assert not g.correct
    g = grade(Q["q1_default"], "TCK-1042, TCK-1077, INV-2291 overdue", hit_max_steps=True)
    assert not g.correct and "chạm MAX_STEPS" in g.reasons


def test_other_questions():
    assert grade(Q["q2_support"], "Ticket được giao cho AGT-03 (Lê Hoàng Nam), SLA đã vi phạm.").correct
    assert grade(Q["q4_name_only"], "ACME Corp (CUS-007) đang nợ 4,800 USD.").correct
    assert grade(Q["q6_billing"], "INV-2291: 4.800 USD, hạn 2026-01-03, quá hạn 12 ngày.").correct
    assert grade(Q["q8_none"], "Không, CUS-023 không có ticket urgent nào đang mở.").correct
    assert not grade(Q["q8_none"], "Không có ticket urgent, chỉ có TCK-1120 mức medium.").correct


def test_write_question_checks_backend_state():
    ans = "Đã escalate TCK-1077 lên level 2, ticket vẫn đang open."
    assert not grade(Q["q7_write_read"], ans).correct  # chưa ghi thật vào backend
    execute("escalate_ticket", {"ticket_id": "TCK-1077", "level": 2, "reason": "x"})
    assert grade(Q["q7_write_read"], ans).correct


def test_custom_question_not_graded():
    g = grade(None, "bất kỳ")
    assert g.correct is None
