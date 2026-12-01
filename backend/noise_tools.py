"""Tool gây nhiễu cho `--scale N`.

Sinh từ template ở các domain KHÁC (hr, inventory, marketing, analytics, logistics, legal, it_ops)
để catalog phình ra như thật. Không nhân bản 90 tool gốc, vì bản sao sẽ chiếm hết top-k của search.
Handler là giả (trả về dữ liệu mẫu), đủ để vòng lặp agent không bị crash nếu model lỡ gọi tới.
"""

from __future__ import annotations

from backend.tools import ToolSpec, _def

# domain -> (mô tả domain, [(entity số nhiều, entity số ít, tiền tố id, mô tả entity)])
NOISE_DOMAINS: dict[str, tuple[str, list[tuple[str, str, str, str]]]] = {
    "hr": ("the human resources system", [
        ("employees", "employee", "EMP", "staff member records with department, manager and contract type"),
        ("leave_requests", "leave_request", "LVR", "vacation, sick and unpaid leave requests awaiting approval"),
        ("payroll_runs", "payroll_run", "PRL", "monthly payroll batches with gross and net totals"),
        ("job_openings", "job_opening", "JOB", "open positions with hiring manager and salary band"),
        ("candidates", "candidate", "CND", "job applicants with interview stage and scores"),
        ("performance_reviews", "performance_review", "PRV", "half-yearly employee performance reviews"),
        ("trainings", "training", "TRN", "internal training sessions and attendance"),
        ("expense_claims", "expense_claim", "EXP", "employee expense claims with receipts"),
    ]),
    "inventory": ("the warehouse inventory system", [
        ("products", "product", "SKU", "sellable items with stock keeping unit, price and dimensions"),
        ("stock_levels", "stock_level", "STK", "on-hand and reserved quantities per warehouse"),
        ("warehouses", "warehouse", "WH", "storage locations with capacity and address"),
        ("purchase_orders", "purchase_order", "PO", "orders placed with suppliers to replenish stock"),
        ("suppliers", "supplier", "SUP", "vendors that deliver goods, with lead times"),
        ("stock_transfers", "stock_transfer", "STR", "movements of stock between warehouses"),
        ("cycle_counts", "cycle_count", "CC", "periodic physical counts used to correct stock"),
        ("product_bundles", "product_bundle", "BDL", "kits made of several products sold together"),
    ]),
    "marketing": ("the marketing automation platform", [
        ("campaigns", "campaign", "CMP", "multi-channel marketing campaigns with budget and goals"),
        ("email_blasts", "email_blast", "EMB", "bulk newsletter sends with open and click rates"),
        ("audience_segments", "audience_segment", "SEG", "rule-based lists of leads for targeting"),
        ("landing_pages", "landing_page", "LDP", "web pages with conversion tracking"),
        ("leads", "lead", "LEAD", "marketing-qualified leads not yet handed to sales"),
        ("ad_groups", "ad_group", "ADG", "paid advertising groups with spend and CPC"),
        ("webinars", "webinar", "WBN", "online events with registrations and attendance"),
        ("utm_links", "utm_link", "UTM", "tracked links with source, medium and campaign tags"),
    ]),
    "analytics": ("the product analytics warehouse", [
        ("dashboards", "dashboard", "DSH", "saved analytics dashboards and their widgets"),
        ("reports", "report", "RPT", "scheduled reports delivered by email"),
        ("metrics", "metric", "MET", "named business metrics with SQL definitions"),
        ("funnels", "funnel", "FNL", "conversion funnels across product events"),
        ("cohorts", "cohort", "COH", "user cohorts grouped by signup week"),
        ("experiments", "experiment", "EXPT", "A/B tests with variants and significance"),
        ("data_exports", "data_export", "DEX", "bulk exports of raw event data"),
        ("event_schemas", "event_schema", "EVS", "tracking plan definitions for product events"),
    ]),
    "logistics": ("the shipping and fulfilment system", [
        ("shipments", "shipment", "SHP", "parcels in transit with carrier and tracking number"),
        ("delivery_routes", "delivery_route", "RTE", "planned driver routes with stops"),
        ("carriers", "carrier", "CAR", "shipping partners with service levels and rates"),
        ("pickups", "pickup", "PCK", "scheduled courier pickups at warehouses"),
        ("returns_shipments", "returns_shipment", "RTS", "inbound parcels returned by customers"),
        ("customs_declarations", "customs_declaration", "CUS-D", "export paperwork for international parcels"),
        ("fleet_vehicles", "fleet_vehicle", "VEH", "company vans and trucks with maintenance status"),
        ("delivery_slots", "delivery_slot", "SLT", "time windows offered to recipients"),
    ]),
    "legal": ("the legal and compliance workspace", [
        ("contracts", "contract", "CTR", "signed agreements with parties, value and term"),
        ("ndas", "nda", "NDA", "non-disclosure agreements and their expiry"),
        ("compliance_checks", "compliance_check", "CMPL", "periodic policy compliance checklists"),
        ("legal_holds", "legal_hold", "HOLD", "data preservation orders for litigation"),
        ("policies", "policy", "POL", "internal policies with owner and review date"),
        ("trademarks", "trademark", "TM", "registered trademarks by jurisdiction"),
        ("dpa_agreements", "dpa_agreement", "DPA", "data processing agreements with vendors"),
        ("audit_findings", "audit_finding", "AUD", "issues raised by internal or external auditors"),
    ]),
    "it_ops": ("the IT operations console", [
        ("servers", "server", "SRV", "virtual machines with region, size and owner"),
        ("incidents", "incident", "INC", "production outages with severity and timeline"),
        ("deployments", "deployment", "DEP", "service releases with version and status"),
        ("alerts", "alert", "ALR", "monitoring alerts with threshold and state"),
        ("backups", "backup", "BKP", "database snapshots with retention policy"),
        ("access_requests", "access_request", "ACR", "requests for system permissions awaiting approval"),
        ("certificates", "certificate", "CRT", "TLS certificates with expiry dates"),
        ("on_call_schedules", "on_call_schedule", "ONC", "rotations of engineers on call"),
    ]),
}

# (động từ trong tên, kiểu: read/write, mẫu mô tả). {E}=số nhiều, {e}=số ít, {D}=mô tả domain, {X}=mô tả entity
ACTIONS = [
    ("get", "read", "Fetch one {e} record from {D} by its id, including every stored field and timestamps. Use it "
     "when you already know the exact id; to discover ids use list_{E} or search_{E}."),
    ("list", "read", "List {E} ({X}) from {D}, newest first, with optional status filter and limit. Use it for "
     "overviews; for a single record call get_{e}."),
    ("search", "read", "Search {E} in {D} by free-text keywords matched against names and descriptions. Use it when "
     "you do not know the id; matching is case-insensitive and partial."),
    ("create", "write", "Create a new {e} in {D}. Use it only when the user explicitly asks to add one; required "
     "fields are a name and an owner, everything else gets sensible defaults."),
    ("update", "write", "Update fields of an existing {e} in {D}. Only the fields you pass are changed; use "
     "get_{e} first if you need current values."),
    ("archive", "write", "Archive a {e} in {D} so it no longer shows in default lists. Archived records are kept "
     "for reporting and can be restored by an administrator."),
    ("export", "read", "Export {E} from {D} as a downloadable CSV link for spreadsheets. Use it for bulk analysis "
     "outside the tool; for a quick look use list_{E}."),
    ("summarize", "read", "Summarize {E} in {D}: counts by status, totals and the most recent changes. Use it for "
     "dashboards when individual records are not needed."),
    ("approve", "write", "Approve a pending {e} in {D} and notify its owner. Only records in status 'pending' can "
     "be approved."),
    ("count", "read", "Count {E} in {D} matching an optional status filter. Use it when only a number is needed; "
     "it is faster than listing."),
]


def _noise_handler(name: str):
    def handler(args: dict) -> dict:
        return {"tool": name, "ok": True, "data": [],
                "note": "Demo distractor tool from --scale; it returns no business data for this benchmark.",
                "echo": args}
    return handler


def noise_tools(n: int) -> list[ToolSpec]:
    """Sinh đúng n tool nhiễu, thứ tự tất định (xen kẽ domain để mọi domain đều có mặt)."""
    pool: list[ToolSpec] = []
    per_domain: dict[str, list[ToolSpec]] = {d: [] for d in NOISE_DOMAINS}
    for domain, (dom_desc, entities) in NOISE_DOMAINS.items():
        for verb, kind, tmpl in ACTIONS:
            for plural, single, prefix, ent_desc in entities:
                tname = f"{verb}_{plural if verb in ('list', 'search', 'export', 'summarize', 'count') else single}"
                tname = f"{domain}_{tname}"
                text = tmpl.format(E=plural, e=single, D=dom_desc, X=ent_desc)
                text = (f"{text} This tool belongs to {dom_desc} and only knows about {ent_desc}; it has no "
                        f"information about support tickets, CRM accounts, invoices or subscriptions. Example "
                        f"input: {{\"{single}_id\": \"{prefix}-0042\"}}. Returns a JSON object with the "
                        f"{'records' if kind == 'read' else 'updated record'} and a status field.")
                props = {
                    f"{single}_id": {"type": "string", "description": f"Identifier of the {single}, form {prefix}-0042.",
                                     "pattern": rf"^{prefix}-\d{{4}}$", "examples": [f"{prefix}-0042"]},
                    "status": {"type": "string", "description": f"Optional status filter for {plural}.",
                               "enum": ["active", "pending", "archived"]},
                    "limit": {"type": "integer", "description": "Maximum rows to return, 1 to 50, default 20.",
                              "minimum": 1, "maximum": 50},
                }
                if kind == "write":
                    props["note"] = {"type": "string", "description": "Reason for the change, stored in the audit log."}
                required = [f"{single}_id"] if verb in ("get", "update", "archive", "approve") else []
                if verb in ("search",):
                    props["query"] = {"type": "string", "description": "Keywords to search for."}
                    required = ["query"]
                per_domain[domain].append(ToolSpec(tname, domain, _def(tname, text, props, required, domain),
                                                   _noise_handler(tname)))
    # Xen kẽ các domain
    i = 0
    while len(pool) < n:
        progressed = False
        for d in per_domain:
            if i < len(per_domain[d]):
                pool.append(per_domain[d][i])
                progressed = True
                if len(pool) == n:
                    break
        if not progressed:
            raise ValueError(f"Chỉ sinh được tối đa {len(pool)} tool nhiễu, yêu cầu {n}")
        i += 1
    return pool


MAX_NOISE = sum(len(ACTIONS) * len(ents) for _, ents in NOISE_DOMAINS.values())
