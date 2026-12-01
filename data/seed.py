"""Sinh dữ liệu giả cho backend.

- Dùng `random.Random(42)`: chạy lại bao nhiêu lần cũng ra y hệt.
- Mọi phép tính ngày dựa trên hằng số TODAY, không dùng date.today().
- Sau khi sinh ngẫu nhiên, dữ liệu của ACME Corp (CUS-007) và CUS-023 được
  ghim cứng để các câu hỏi trong questions.py có đáp án xác định.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

TODAY = date(2026, 1, 15)
SEED = 42

ACME_ID = "CUS-007"
NO_URGENT_CUSTOMER_ID = "CUS-023"  # khách có ticket nhưng không có ticket urgent đang mở

_COMPANY_WORDS_A = ["Blue", "Nova", "Delta", "Lotus", "Apex", "Orbit", "Cedar", "Pixel", "Atlas", "Mekong",
                    "Sakura", "Vertex", "Harbor", "Golden", "Silver", "Quantum", "Bamboo", "Summit", "River", "Echo"]
_COMPANY_WORDS_B = ["Logistics", "Retail", "Labs", "Foods", "Systems", "Media", "Health", "Finance", "Studio",
                    "Travel", "Energy", "Software", "Textiles", "Pharma", "Telecom"]
_SUFFIX = ["JSC", "Co., Ltd", "Group", "Inc", "Corp"]
_FIRST = ["An", "Bình", "Chi", "Dũng", "Giang", "Hà", "Hải", "Hoa", "Khánh", "Lan", "Linh", "Long", "Mai",
          "Minh", "Nam", "Ngọc", "Phong", "Quân", "Sơn", "Thảo", "Trang", "Tuấn", "Vy", "Yến"]
_LAST = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Vũ", "Đặng", "Bùi", "Đỗ", "Ngô"]

_TICKET_SUBJECTS = [
    "Không xuất được báo cáo CSV", "Lỗi đồng bộ dữ liệu ban đêm", "Yêu cầu thêm người dùng", "Trang dashboard tải chậm",
    "Email thông báo không tới", "API trả về 429 liên tục", "Sai múi giờ trong lịch", "Không reset được mật khẩu",
    "Lỗi hiển thị trên Safari", "Cần hướng dẫn cấu hình SAML", "Import danh bạ bị trùng", "Hóa đơn hiển thị sai thuế",
    "Mobile app crash khi mở", "Quyền truy cập bị mất sau cập nhật", "Webhook gửi trễ", "Yêu cầu xóa dữ liệu (GDPR)",
]
_TAGS = ["sso", "api", "billing", "mobile", "performance", "onboarding", "integration", "security", "bug", "how-to"]
_KB_TOPICS = [
    ("Cấu hình SSO với Okta", ["sso", "security"]), ("Cấu hình SSO với Azure AD", ["sso", "security"]),
    ("Xử lý lỗi webhook 4xx/5xx", ["api", "integration"]), ("Giới hạn tốc độ API (rate limit)", ["api"]),
    ("Xuất dữ liệu ra CSV", ["how-to"]), ("Đổi phương thức thanh toán", ["billing"]),
    ("Giải thích các trạng thái hóa đơn", ["billing"]), ("Khôi phục mật khẩu", ["security", "how-to"]),
    ("Cài đặt ứng dụng mobile", ["mobile"]), ("Tối ưu tốc độ dashboard", ["performance"]),
    ("Quản lý quyền người dùng", ["security"]), ("Đồng bộ lịch Google", ["integration"]),
]


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _iso(d: date) -> str:
    return d.isoformat()


def _person(rng: random.Random) -> str:
    return f"{rng.choice(_LAST)} {rng.choice(_FIRST)}"


def build_dataset() -> dict:
    """Sinh toàn bộ dữ liệu. Trả về dict: tên bảng -> dict(id -> record)."""
    rng = random.Random(SEED)
    db: dict[str, dict] = {}

    # ---------- Nhân sự nội bộ: agent support và sales rep ----------
    agent_names = ["Nguyễn Thu Hà", "Trần Minh Quân", "Lê Hoàng Nam", "Phạm Ngọc Lan", "Vũ Đức Long",
                   "Đặng Thảo Vy", "Bùi Gia Huy", "Đỗ Khánh Linh"]
    db["agents"] = {
        f"AGT-{i:02d}": {"id": f"AGT-{i:02d}", "name": n, "team": "tier1" if i <= 5 else "tier2",
                         "email": f"agent{i:02d}@support.example.com", "active": True}
        for i, n in enumerate(agent_names, start=1)
    }
    rep_names = ["Hoàng Anh Tuấn", "Ngô Bảo Ngọc", "Lê Quốc Việt", "Trần Mai Phương", "Phạm Đức Anh"]
    db["reps"] = {
        f"REP-{i:02d}": {"id": f"REP-{i:02d}", "name": n, "email": f"rep{i:02d}@sales.example.com"}
        for i, n in enumerate(rep_names, start=1)
    }

    # ---------- Customers ----------
    customers = {}
    used = set()
    for i in range(1, 51):
        cid = f"CUS-{i:03d}"
        while True:
            name = f"{rng.choice(_COMPANY_WORDS_A)} {rng.choice(_COMPANY_WORDS_B)} {rng.choice(_SUFFIX)}"
            if name not in used and "ACME" not in name:
                used.add(name)
                break
        slug = name.split()[0].lower() + name.split()[1].lower()
        customers[cid] = {
            "id": cid, "name": name, "email": f"contact@{slug}.example.com",
            "billing_email": f"billing@{slug}.example.com",
            "tier": rng.choices(["free", "pro", "enterprise"], weights=[3, 5, 2])[0],
            "account_owner_id": f"REP-{rng.randint(1, 5):02d}",
            "health_score": rng.randint(35, 98),
            "created_at": _iso(TODAY - timedelta(days=rng.randint(120, 1500))),
            "country": rng.choice(["VN", "SG", "TH", "JP", "US"]),
            "tax_id": f"TAX-{rng.randint(100000, 999999)}",
        }
    db["customers"] = customers

    # ---------- Support tickets ----------
    tickets = {}
    for n in range(1001, 1201):
        tid = f"TCK-{n}"
        created = TODAY - timedelta(days=rng.randint(0, 120), hours=0)
        status = rng.choices(["open", "pending", "closed"], weights=[3, 2, 5])[0]
        priority = rng.choices(["low", "medium", "high", "urgent"], weights=[3, 4, 2, 1])[0]
        sla_hours = {"low": 120, "medium": 72, "high": 24, "urgent": 8}[priority]
        if status == "closed":
            sla = "met" if rng.random() < 0.85 else "breached"
        else:
            sla = rng.choices(["ok", "at_risk", "breached"], weights=[6, 2, 2])[0]
        tickets[tid] = {
            "id": tid, "customer_id": f"CUS-{rng.randint(1, 50):03d}", "subject": rng.choice(_TICKET_SUBJECTS),
            "status": status, "priority": priority,
            "assignee_id": f"AGT-{rng.randint(1, 8):02d}" if rng.random() < 0.9 else None,
            "created_at": _iso(created), "updated_at": _iso(min(TODAY, created + timedelta(days=rng.randint(0, 10)))),
            "sla_target_hours": sla_hours, "sla_status": sla,
            "tags": sorted(rng.sample(_TAGS, rng.randint(0, 3))),
            "escalation_level": 0, "csat": rng.choice([None, 3, 4, 5, 5, 2]) if status == "closed" else None,
            "linked_ticket_ids": [], "merged_into": None,
        }
    db["tickets"] = tickets

    db["ticket_comments"] = {}
    db["ticket_history"] = {}
    c = 1
    for tid, t in tickets.items():
        db["ticket_history"][tid] = [{"at": t["created_at"], "event": "created", "by": "customer"}]
        for _ in range(rng.randint(0, 2)):
            cid = f"CMT-{c:05d}"
            c += 1
            db["ticket_comments"][cid] = {
                "id": cid, "ticket_id": tid, "author": t["assignee_id"] or "customer",
                "body": rng.choice(["Đã nhận thông tin, đang kiểm tra.", "Khách xác nhận vẫn còn lỗi.",
                                    "Đã gửi hướng dẫn, chờ phản hồi.", "Đang chờ đội kỹ thuật."]),
                "internal": rng.random() < 0.3, "created_at": t["updated_at"],
            }

    db["kb_articles"] = {
        f"KB-{i:03d}": {"id": f"KB-{i:03d}", "title": title, "tags": tags,
                        "body": f"Hướng dẫn chi tiết: {title.lower()}. Làm theo từng bước trong trang quản trị.",
                        "updated_at": _iso(TODAY - timedelta(days=rng.randint(5, 300)))}
        for i, (title, tags) in enumerate(_KB_TOPICS, start=1)
    }

    # ---------- CRM ----------
    db["contacts"] = {}
    for i in range(1, 121):
        cid = f"CON-{i:04d}"
        db["contacts"][cid] = {
            "id": cid, "customer_id": f"CUS-{rng.randint(1, 50):03d}", "name": _person(rng),
            "email": f"contact{i:04d}@mail.example.com", "phone": f"+84 9{rng.randint(10000000, 99999999)}",
            "role": rng.choice(["CTO", "CFO", "IT Admin", "Procurement", "CEO", "Ops Manager"]),
        }
    stages = ["prospecting", "qualification", "proposal", "negotiation", "closed_won", "closed_lost"]
    db["deals"] = {}
    for n in range(301, 381):
        did = f"DEAL-{n:04d}"
        db["deals"][did] = {
            "id": did, "customer_id": f"CUS-{rng.randint(1, 50):03d}",
            "name": rng.choice(["Gia hạn năm", "Mở rộng seat", "Gói add-on bảo mật", "Triển khai mới", "Nâng cấp gói"]),
            "stage": rng.choice(stages), "value_usd": rng.randrange(2000, 80000, 500),
            "expected_close": _iso(TODAY + timedelta(days=rng.randint(-60, 120))),
            "owner_id": f"REP-{rng.randint(1, 5):02d}",
        }
    db["activities"] = {}
    for i in range(1, 201):
        aid = f"ACT-{i:04d}"
        db["activities"][aid] = {
            "id": aid, "customer_id": f"CUS-{rng.randint(1, 50):03d}",
            "type": rng.choice(["call", "email", "meeting", "demo"]),
            "summary": rng.choice(["Trao đổi về gia hạn", "Demo tính năng mới", "Khách phàn nàn về hiệu năng",
                                   "Thảo luận báo giá", "Kiểm tra định kỳ"]),
            "date": _iso(TODAY - timedelta(days=rng.randint(0, 180))), "by": f"REP-{rng.randint(1, 5):02d}",
        }
    db["follow_ups"] = {}
    for i in range(1, 31):
        fid = f"FUP-{i:04d}"
        db["follow_ups"][fid] = {
            "id": fid, "customer_id": f"CUS-{rng.randint(1, 50):03d}", "due": _iso(TODAY + timedelta(days=rng.randint(-5, 30))),
            "note": rng.choice(["Gửi báo giá", "Gọi lại sau demo", "Nhắc gia hạn"]), "done": rng.random() < 0.3,
        }
    db["customer_notes"] = {}
    for i in range(1, 41):
        nid = f"NOTE-{i:04d}"
        db["customer_notes"][nid] = {
            "id": nid, "customer_id": f"CUS-{rng.randint(1, 50):03d}", "author": f"REP-{rng.randint(1, 5):02d}",
            "body": rng.choice(["Khách ưu tiên giao tiếp qua email", "Đang đánh giá đối thủ", "Rất hài lòng với support"]),
            "created_at": _iso(TODAY - timedelta(days=rng.randint(0, 200))),
        }

    # ---------- Billing ----------
    plans = {"free": 0, "pro": 490, "enterprise": 4800}
    db["subscriptions"] = {}
    for i in range(1, 51):
        cust = customers[f"CUS-{i:03d}"]
        sid = f"SUB-{i:04d}"
        db["subscriptions"][sid] = {
            "id": sid, "customer_id": cust["id"], "plan": cust["tier"],
            "status": rng.choices(["active", "past_due", "paused", "canceled"], weights=[8, 1, 1, 1])[0],
            "mrr_usd": plans[cust["tier"]], "renewal_date": _iso(TODAY + timedelta(days=rng.randint(5, 330))),
            "coupon": None, "seats": rng.randint(3, 200),
        }
    db["invoices"] = {}
    for n in range(2150, 2300):
        iid = f"INV-{n}"
        issued = TODAY - timedelta(days=rng.randint(5, 330))
        due = issued + timedelta(days=30)
        paid = rng.random() < 0.7
        if paid:
            status = "paid"
        elif due < TODAY:
            status = "overdue"
        else:
            status = "open"
        db["invoices"][iid] = {
            "id": iid, "customer_id": f"CUS-{rng.randint(1, 50):03d}", "amount_usd": rng.randrange(200, 9000, 50),
            "currency": "USD", "issued_at": _iso(issued), "due_at": _iso(due), "status": status,
            "reminders_sent": 0,
        }
    db["payment_methods"] = {}
    for i in range(1, 51):
        pm = f"PM-{i:04d}"
        db["payment_methods"][pm] = {
            "id": pm, "customer_id": f"CUS-{i:03d}", "type": rng.choice(["card", "bank_transfer"]),
            "last4": f"{rng.randint(0, 9999):04d}", "default": True,
        }
    db["payments"] = {}
    paid_invoices = [inv for inv in db["invoices"].values() if inv["status"] == "paid"]
    for i in range(1, 121):
        pid = f"PAY-{i:04d}"
        inv = paid_invoices[i % len(paid_invoices)] if i <= 95 else rng.choice(list(db["invoices"].values()))
        status = "succeeded" if i <= 95 else rng.choice(["failed", "failed", "pending"])
        db["payments"][pid] = {
            "id": pid, "invoice_id": inv["id"], "customer_id": inv["customer_id"], "amount_usd": inv["amount_usd"],
            "date": _iso(min(TODAY, _d(inv["issued_at"]) + timedelta(days=rng.randint(1, 25)))),
            "status": status, "failure_reason": rng.choice(["card_declined", "insufficient_funds"]) if status == "failed" else None,
            "method_id": f"PM-{int(inv['customer_id'][4:]):04d}",
        }
    db["refunds"] = {}
    succeeded = [p for p in db["payments"].values() if p["status"] == "succeeded"]
    for i in range(1, 31):
        rid = f"REF-{i:04d}"
        p = succeeded[(i * 3) % len(succeeded)]
        db["refunds"][rid] = {
            "id": rid, "payment_id": p["id"], "customer_id": p["customer_id"],
            "amount_usd": round(p["amount_usd"] * rng.choice([0.25, 0.5, 1.0]), 2),
            "reason": rng.choice(["duplicate", "service_issue", "goodwill"]),
            "status": rng.choice(["processed", "pending"]), "date": p["date"],
        }
    db["coupons"] = {
        code: {"code": code, "percent_off": pct, "duration_months": months, "active": active}
        for code, pct, months, active in [("WELCOME10", 10, 3, True), ("ANNUAL20", 20, 12, True),
                                          ("LOYAL15", 15, 6, True), ("BLACKFRIDAY", 30, 1, False)]
    }

    _pin_acme(db)
    _pin_no_urgent_customer(db)
    return db


def _pin_acme(db: dict) -> None:
    """Ghi đè dữ liệu của ACME Corp (CUS-007) để có đáp án xác định."""
    acme = db["customers"][ACME_ID]
    acme.update({"name": "ACME Corp", "tier": "enterprise", "email": "it@acme.example.com",
                 "billing_email": "billing@acme.example.com", "account_owner_id": "REP-02",
                 "health_score": 62, "country": "VN", "tax_id": "TAX-0307070"})

    # Tickets: không có ticket open/pending + urgent nào khác ngoài 2 ticket ghim.
    for t in db["tickets"].values():
        if t["customer_id"] == ACME_ID and t["priority"] == "urgent" and t["status"] != "closed":
            t["priority"] = "high"
    db["tickets"]["TCK-1042"].update({
        "customer_id": ACME_ID, "subject": "Không đăng nhập được SSO", "status": "open", "priority": "urgent",
        "assignee_id": "AGT-03", "sla_status": "breached", "sla_target_hours": 8,
        "created_at": "2026-01-13", "updated_at": "2026-01-14", "tags": ["security", "sso"], "csat": None,
    })
    db["tickets"]["TCK-1077"].update({
        "customer_id": ACME_ID, "subject": "Webhook trả lỗi 500", "status": "open", "priority": "urgent",
        "assignee_id": "AGT-05", "sla_status": "at_risk", "sla_target_hours": 8,
        "created_at": "2026-01-14", "updated_at": "2026-01-15", "tags": ["api", "integration"], "csat": None,
    })
    # Nhiễu: một ticket urgent đã đóng và một ticket open mức high.
    db["tickets"]["TCK-1013"].update({"customer_id": ACME_ID, "subject": "Mất dữ liệu báo cáo tháng",
                                      "status": "closed", "priority": "urgent", "sla_status": "met", "csat": 4})
    db["tickets"]["TCK-1058"].update({"customer_id": ACME_ID, "subject": "Dashboard tải chậm giờ cao điểm",
                                      "status": "open", "priority": "high", "sla_status": "ok"})
    for tid in ("TCK-1042", "TCK-1077", "TCK-1013", "TCK-1058"):
        t = db["tickets"][tid]
        db["ticket_history"][tid] = [{"at": t["created_at"], "event": "created", "by": "customer"}]

    # Invoices: chuyển mọi hóa đơn ngẫu nhiên của ACME sang khách khác, rồi ghim 4 hóa đơn.
    for inv in db["invoices"].values():
        if inv["customer_id"] == ACME_ID:
            inv["customer_id"] = "CUS-008"
    pinned = {
        "INV-2180": ("2025-09-04", "2025-10-04", 4800, "paid"),
        "INV-2236": ("2025-10-04", "2025-11-03", 4800, "paid"),
        "INV-2263": ("2025-11-04", "2025-12-04", 4800, "paid"),
        "INV-2291": ("2025-12-04", "2026-01-03", 4800, "overdue"),
    }
    for iid, (issued, due, amount, status) in pinned.items():
        db["invoices"][iid].update({"customer_id": ACME_ID, "issued_at": issued, "due_at": due,
                                    "amount_usd": amount, "status": status, "reminders_sent": 0})
    # Payments: mỗi payment theo khách của hóa đơn nó trả; payment nào trỏ vào hóa đơn ghim thì
    # chuyển sang hóa đơn khác, rồi ghim 3 payment thành công cho 3 hóa đơn đã paid của ACME.
    pinned_pay = {"PAY-0101": ("INV-2180", "2025-09-20"), "PAY-0102": ("INV-2236", "2025-10-21"),
                  "PAY-0103": ("INV-2263", "2025-11-25")}
    for pid, p in db["payments"].items():
        if pid in pinned_pay:
            continue
        if p["invoice_id"] in pinned:
            p["invoice_id"] = "INV-2150"
        inv = db["invoices"][p["invoice_id"]]
        p["customer_id"] = inv["customer_id"]
        p["method_id"] = f"PM-{int(inv['customer_id'][4:]):04d}"
    for pid, (iid, pdate) in pinned_pay.items():
        db["payments"][pid].update({"invoice_id": iid, "customer_id": ACME_ID, "amount_usd": 4800,
                                    "date": pdate, "status": "succeeded", "failure_reason": None,
                                    "method_id": "PM-0007"})
    for r in db["refunds"].values():
        r["customer_id"] = db["payments"][r["payment_id"]]["customer_id"]

    # Deals: DEAL-0312 là deal đang mở duy nhất của ACME.
    for d in db["deals"].values():
        if d["customer_id"] == ACME_ID and d["stage"] not in ("closed_won", "closed_lost"):
            d["stage"] = "closed_won"
    db["deals"]["DEAL-0312"].update({"customer_id": ACME_ID, "name": "Gia hạn năm 2026 + gói bảo mật",
                                     "stage": "negotiation", "value_usd": 36000, "expected_close": "2026-02-27",
                                     "owner_id": "REP-02"})
    db["deals"]["DEAL-0305"].update({"customer_id": ACME_ID, "name": "Triển khai mới", "stage": "closed_won",
                                     "value_usd": 28000, "expected_close": "2025-02-10"})

    # Subscription
    db["subscriptions"]["SUB-0007"].update({"plan": "enterprise", "status": "active", "mrr_usd": 4800,
                                            "renewal_date": "2026-03-01", "seats": 150, "coupon": None})


def _pin_no_urgent_customer(db: dict) -> None:
    """CUS-023 có ticket nhưng không có ticket urgent nào đang mở (đáp án 'không có')."""
    cid = NO_URGENT_CUSTOMER_ID
    for t in db["tickets"].values():
        if t["customer_id"] == cid and t["priority"] == "urgent" and t["status"] != "closed":
            t["priority"] = "medium"
    db["tickets"]["TCK-1120"].update({"customer_id": cid, "status": "open", "priority": "medium"})
    db["tickets"]["TCK-1121"].update({"customer_id": cid, "status": "closed", "priority": "urgent", "sla_status": "met"})
