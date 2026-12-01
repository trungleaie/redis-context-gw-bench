"""Điểm vào duy nhất cho CLI và dashboard: run_question(question, mode, config, on_event=None).

run_question lo: db.reset(), dựng catalog/store (có cache theo cấu hình), chạy vòng lặp, chấm điểm,
gom số liệu. Không có logic agent hay đếm token nào nằm ngoài các module lõi.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from agent.direct_agent import run_direct
from agent.llm import ChatClient, ollama_version
from agent.loop import EventSink
from agent.search_agent import GATEWAY_TOOLS, run_search
from backend import db
from backend.tools import build_catalog
from catalog.indexer import OllamaEmbedder
from catalog.store import VectorStore, make_store
from config import Config
from metrics.tokens import aggregate, count_tokens, dumps, json_bytes
from questions import QUESTIONS_BY_ID, Question, grade

SCHEMA_VERSION = 1
MODES = ("direct", "search")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# --------------------------------------------------------------------------------------
# Context: những thứ đắt tiền (client, catalog, store đã index) được dựng một lần rồi dùng lại
# --------------------------------------------------------------------------------------

@dataclass
class Context:
    config: Config
    catalog: dict
    client: ChatClient | None = None
    embedder: object | None = None
    store: VectorStore | None = None
    calibration: dict | None = None
    warmup_ms: float | None = None
    log: object = print

    @property
    def store_name(self) -> str | None:
        return self.store.name if self.store else None

    def ensure_store(self) -> VectorStore:
        if self.store is None:
            if self.embedder is None:
                self.embedder = OllamaEmbedder(self.config.embed_model)
            self.store = make_store(self.config.store, self.config.redis_url, self.embedder, log=self.log)
            self.store.index(self.catalog)
        return self.store

    def ensure_client(self) -> ChatClient:
        if self.client is None:
            self.client = ChatClient(self.config)
            for w in self.client.model_info.warnings:
                self.log(f"⚠ {w}")
        return self.client

    def prepare(self, calibration_sample: str | None = None) -> None:
        """Lượt khởi động + bước hiệu chỉnh (gọi một lần ở đầu benchmark)."""
        client = self.ensure_client()
        self.warmup_ms = client.warmup()
        sample = calibration_sample or dumps([s.definition for s in list(self.catalog.values())[:4]])
        self.calibration = client.calibrate(sample)


_CTX_CACHE: dict[tuple, Context] = {}


def get_context(config: Config, log=print) -> Context:
    key = tuple(sorted(config.to_dict().items()))
    ctx = _CTX_CACHE.get(key)
    if ctx is None:
        ctx = Context(config=config, catalog=build_catalog(config.scale), log=log)
        _CTX_CACHE[key] = ctx
    return ctx


# --------------------------------------------------------------------------------------
# Kết quả một lượt chạy
# --------------------------------------------------------------------------------------

@dataclass
class RunResult:
    question_id: str | None
    question: str
    mode: str
    answer: str
    correct: bool | None
    fail_reasons: list[str]
    hit_max_steps: bool
    metrics: dict
    search: dict | None
    events: list[dict]
    started_at: str
    wall_ms: float
    repeat_index: int = 0
    expected_tools: list[str] = field(default_factory=list)
    called_tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _called_tools(events: list[dict]) -> list[str]:
    out = []
    for e in events:
        if e["type"] == "tool_result" and e.get("kind") in ("tool", "run_tool") and e.get("target", e["name"]):
            out.append(e.get("target") or e["name"])
    return out


def run_question(question: Question | str, mode: str, config: Config, on_event=None,
                 ctx: Context | None = None, repeat_index: int = 0) -> RunResult:
    """Chạy một câu hỏi ở một chế độ. `question` là Question có sẵn, id của nó, hoặc câu tự nhập."""
    if mode not in MODES:
        raise ValueError(f"mode phải là {MODES}")
    if isinstance(question, str) and question in QUESTIONS_BY_ID:
        question = QUESTIONS_BY_ID[question]
    q_obj = question if isinstance(question, Question) else None
    text = q_obj.text if q_obj else str(question)

    ctx = ctx or get_context(config)
    client = ctx.ensure_client()
    if mode == "search":
        ctx.ensure_store()

    db.reset()  # 2 chế độ bắt đầu từ cùng một trạng thái dữ liệu
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    sink = EventSink(mode, on_event, t0)
    search_log = None
    if mode == "direct":
        lr = run_direct(text, ctx.catalog, client, config, sink)
    else:
        lr, slog = run_search(text, ctx.catalog, ctx.store, client, config, sink)
        search_log = slog.to_dict()
    wall_ms = round((time.perf_counter() - t0) * 1000, 1)

    g = grade(q_obj, lr.answer, lr.hit_max_steps)  # chấm ngay, trước lần reset kế tiếp (câu có thao tác ghi)
    return RunResult(
        question_id=q_obj.id if q_obj else None, question=text, mode=mode, answer=lr.answer,
        correct=g.correct, fail_reasons=g.reasons, hit_max_steps=lr.hit_max_steps,
        metrics=aggregate(lr.llm_stats), search=search_log, events=lr.events, started_at=started,
        wall_ms=wall_ms, repeat_index=repeat_index,
        expected_tools=list(q_obj.expected_tools) if q_obj else [], called_tools=_called_tools(lr.events),
    )


# --------------------------------------------------------------------------------------
# Tổng hợp và lưu kết quả
# --------------------------------------------------------------------------------------

def catalog_stats(catalog: dict) -> dict:
    defs = [s.definition for s in catalog.values()]
    per_tool = [count_tokens(dumps(d)) for d in defs]
    by_domain: dict[str, int] = {}
    for s in catalog.values():
        by_domain[s.domain] = by_domain.get(s.domain, 0) + 1
    return {"tool_count": len(defs), "tools_bytes": json_bytes(defs), "tools_tokens": count_tokens(dumps(defs)),
            "per_tool_tokens_min": min(per_tool), "per_tool_tokens_max": max(per_tool),
            "per_tool_tokens_avg": round(sum(per_tool) / len(per_tool), 1), "by_domain": by_domain}


def summarize_runs(runs: list[RunResult]) -> dict:
    """Tổng hợp theo chế độ (chỉ tính lần lặp đầu cho token/đáp án; thời gian lấy trung vị qua các lần lặp)."""
    out = {}
    for mode in MODES:
        rs = [r for r in runs if r.mode == mode]
        if not rs:
            continue
        first = [r for r in rs if r.repeat_index == 0]
        graded = [r for r in first if r.correct is not None]
        lat_by_q: dict = {}
        for r in rs:
            lat_by_q.setdefault(r.question_id or r.question, []).append(r.metrics["latency_ms_excl_load"])
        out[mode] = {
            "questions": len(first),
            "correct": sum(1 for r in graded if r.correct),
            "graded": len(graded),
            "llm_calls": sum(r.metrics["llm_calls"] for r in first),
            "prompt_tokens_estimated": sum(r.metrics["prompt_tokens_estimated"] for r in first),
            "prompt_tokens_reported": sum(r.metrics["prompt_tokens_reported"] for r in first),
            "prompt_tokens_incremental": sum(r.metrics["prompt_tokens_incremental"] for r in first),
            "output_tokens": sum(r.metrics["output_tokens"] for r in first),
            "latency_ms_median_total": round(sum(statistics.median(v) for v in lat_by_q.values()), 1),
            "search_count": sum((r.search or {}).get("search_count", 0) for r in first),
            "argument_repairs": sum((r.search or {}).get("argument_repairs", 0) for r in first),
            "ctx_overflow_runs": sum(1 for r in first if r.metrics["ctx_overflow"]),
        }
    return out


def check_repeat_consistency(runs: list[RunResult]) -> list[str]:
    """Với temperature=0, token và đáp án phải giống nhau giữa các lần lặp; khác thì ghi rõ."""
    notes = []
    groups: dict = {}
    for r in runs:
        groups.setdefault((r.mode, r.question_id or r.question), []).append(r)
    for (mode, qid), rs in groups.items():
        if len(rs) < 2:
            continue
        toks = {r.metrics["prompt_tokens_estimated"] for r in rs}
        answers = {r.answer for r in rs}
        if len(toks) > 1:
            notes.append(f"[{mode}/{qid}] token ước tính khác nhau giữa các lần lặp: {sorted(toks)}")
        if len(answers) > 1:
            notes.append(f"[{mode}/{qid}] câu trả lời khác nhau giữa các lần lặp ({len(answers)} bản)")
    return notes


def build_results_doc(ctx: Context, runs: list[RunResult], notes: list[str] | None = None) -> dict:
    client = ctx.client
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": ctx.config.to_dict(),
        "environment": {
            "ollama_version": ollama_version(),
            "python": platform.python_version(),
            "store_actual": ctx.store_name,
            "model_info": client.model_info.to_dict() if client else None,
            "warmup_ms": ctx.warmup_ms,
        },
        "calibration": ctx.calibration,
        # Định nghĩa tool chỉ lưu MỘT lần ở đây; event llm_call tham chiếu qua tools_ref = "catalog" | "gateway".
        "tool_sets": {
            "catalog": {**catalog_stats(ctx.catalog), "definitions": [s.definition for s in ctx.catalog.values()],
                        "domains": {n: s.domain for n, s in ctx.catalog.items()}},
            "gateway": {"tool_count": len(GATEWAY_TOOLS), "tools_bytes": json_bytes(GATEWAY_TOOLS),
                        "tools_tokens": count_tokens(dumps(GATEWAY_TOOLS)), "definitions": GATEWAY_TOOLS},
        },
        "runs": [r.to_dict() for r in runs],
        "summary": summarize_runs(runs),
        "notes": notes or [],
    }


def save_results(doc: dict, markdown: str, results_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jp, mp = results_dir / f"{stamp}.json", results_dir / f"{stamp}.md"
    n = 2
    while jp.exists() or mp.exists():  # hai lần lưu trong cùng một giây: không ghi đè
        jp, mp = results_dir / f"{stamp}-{n}.json", results_dir / f"{stamp}-{n}.md"
        n += 1
    jp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    mp.write_text(markdown, encoding="utf-8")
    return jp, mp


class UnsupportedSchema(ValueError):
    pass


def load_results(path: str | Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise UnsupportedSchema(f"Không đọc được phiên bản này (schema_version={doc.get('schema_version')!r}, "
                                f"cần {SCHEMA_VERSION}).")
    return doc


def runs_from_doc(doc: dict) -> list[RunResult]:
    return [RunResult(**r) for r in doc["runs"]]


def reconstruct_run(run: dict) -> dict:
    """Dựng lại số liệu của một lượt chạy CHỈ từ trace (event), không cần chạy lại model."""
    calls = [e for e in run["events"] if e["type"] == "llm_call"]
    return {
        "llm_calls": len(calls),
        "prompt_tokens_estimated": sum(e["stats"]["prompt_tokens_estimated"] for e in calls),
        "prompt_tokens_reported": sum(e["stats"]["prompt_tokens_reported"] or 0 for e in calls),
        "breakdowns": [e["stats"]["breakdown"] for e in calls],
        "tools_refs": [e["tools_ref"] for e in calls],
    }
