#!/usr/bin/env python
"""Benchmark: Direct (nạp cả catalog) vs Search (search_tools + run_tool), cùng model, cùng dữ liệu.

Ví dụ:
    python run_benchmark.py                 # câu mặc định, cả 2 chế độ
    python run_benchmark.py --all           # cả 8 câu
    python run_benchmark.py --dry-run       # chỉ đếm token + recall@k, không gọi model chat
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agent.llm import ModelError
from agent.runner import (MODES, Context, RunResult, build_results_doc, catalog_stats, check_repeat_consistency,
                          get_context, run_question, save_results, summarize_runs)
from agent.search_agent import GATEWAY_TOOLS, SYSTEM_SEARCH
from agent.direct_agent import SYSTEM_DIRECT
from config import Config
from metrics.tokens import dumps, estimate_prompt, json_bytes, pct_change
from questions import DEFAULT_QUESTION, QUESTIONS, QUESTIONS_BY_ID, recall_at_k

console = Console()


def log(msg: str) -> None:
    console.print(escape(msg), highlight=False)


# --------------------------------------------------------------------------------------
# In event khi --verbose
# --------------------------------------------------------------------------------------

def verbose_printer(ev: dict) -> None:
    tag = f"[dim]{ev['mode'][:1].upper()}#{ev['step']:02d} {ev['t_ms'] / 1000:6.1f}s[/dim]"
    t = ev["type"]
    if t == "llm_call":
        s = ev["stats"]
        what = "→ gọi tool" if ev["tool_calls"] else "→ trả lời"
        console.print(f"{tag} [cyan]LLM[/cyan] in≈{s['prompt_tokens_estimated']:,} (ollama {s['prompt_tokens_reported']}) "
                      f"out={s['output_tokens']} tools={s['tools_count']} ({s['tools_bytes'] / 1024:.1f} KB) "
                      f"{s['latency_ms'] / 1000:.1f}s {what}", highlight=False)
    elif t == "tool_call":
        console.print(f"{tag}   [yellow]{escape(ev['name'])}[/yellow] {escape(dumps(ev['arguments'])[:220])}",
                      highlight=False)
    elif t == "tool_result":
        if ev.get("kind") == "search_tools":
            found = ", ".join(f"{n}({s:.2f})" for n, s in zip(ev.get("found", []), ev.get("scores", [])))
            console.print(f"{tag}     [green]tìm được[/green] {escape(found)}", highlight=False)
        else:
            res = dumps(ev["result"])
            console.print(f"{tag}     [green]kết quả[/green] {escape(res[:240])}{'…' if len(res) > 240 else ''}",
                          highlight=False)
    elif t == "final_answer":
        console.print(f"{tag} [bold]Trả lời:[/bold] {escape(ev['content'])}", highlight=False)
    elif t == "warning":
        console.print(f"{tag} [bold red]{escape(ev['message'])}[/bold red]", highlight=False)


# --------------------------------------------------------------------------------------
# Bảng
# --------------------------------------------------------------------------------------

def _fmt_s(ms: float) -> str:
    return f"{ms / 1000:.1f}s"


def comparison_rows(a: RunResult | None, b: RunResult | None, lat_a=None, lat_b=None) -> list[tuple[str, str, str, str]]:
    def m(r, k):
        return r.metrics[k] if r else None

    def num(v):
        return f"{v:,}" if isinstance(v, (int, float)) and v is not None else "-"

    rows = []
    ka, kb = m(a, "tool_defs_kb_per_call"), m(b, "tool_defs_kb_per_call")
    rows.append(("Tool defs mỗi lượt gọi", f"{ka} KB" if a else "-", f"{kb} KB" if b else "-",
                 pct_change(ka, kb) if a and b else ""))
    ca, cb = m(a, "llm_calls"), m(b, "llm_calls")
    rows.append(("Số lượt gọi model", num(ca), num(cb), f"{cb - ca:+d}" if a and b else ""))
    for label, key in (("Input tokens (ước tính)", "prompt_tokens_estimated"),
                       ("Input tokens (Ollama báo)", "prompt_tokens_reported"),
                       ("Token mới nếu có prefix cache", "prompt_tokens_incremental")):
        va, vb = m(a, key), m(b, key)
        rows.append((label, num(va), num(vb), pct_change(va, vb) if a and b else ""))
    rows.append(("Output tokens", num(m(a, "output_tokens")), num(m(b, "output_tokens")), ""))
    la = lat_a if lat_a is not None else m(a, "latency_ms_excl_load")
    lb = lat_b if lat_b is not None else m(b, "latency_ms_excl_load")
    rows.append(("Thời gian (không tính nạp model)", _fmt_s(la) if a else "-", _fmt_s(lb) if b else "-", ""))
    sb = f"{b.search['search_count']} / {b.search['argument_repairs']}" if b and b.search else "-"
    rows.append(("Số lần search / sửa tham số", "-", sb, ""))

    def ok(r):
        if not r:
            return "-"
        return "chưa chấm" if r.correct is None else ("✅" if r.correct else "❌")
    rows.append(("Đáp án đúng", ok(a), ok(b), ""))
    if (a and a.metrics["ctx_overflow"]) or (b and b.metrics["ctx_overflow"]):
        rows.append(("Cảnh báo vượt num_ctx", "⚠" if a and a.metrics["ctx_overflow"] else "",
                     "⚠" if b and b.metrics["ctx_overflow"] else "", ""))
    return rows


def print_comparison(title: str, rows) -> None:
    t = Table(title=title, show_lines=False)
    t.add_column("Chỉ số")
    t.add_column("Direct (A)", justify="right")
    t.add_column("Search (B)", justify="right")
    t.add_column("Chênh", justify="right")
    for r in rows:
        t.add_row(*r)
    console.print(t)


def markdown_table(rows) -> str:
    lines = ["| Chỉ số | Direct (A) | Search (B) | Chênh |", "|---|---:|---:|---:|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows]
    return "\n".join(lines)


def summary_rows(summary: dict) -> list[tuple]:
    a, b = summary.get("direct"), summary.get("search")
    rows = []

    def g(d, k):
        return d[k] if d else None

    def num(v):
        return f"{v:,}" if v is not None else "-"
    rows.append(("Tỷ lệ đúng", f"{a['correct']}/{a['graded']}" if a else "-",
                 f"{b['correct']}/{b['graded']}" if b else "-", ""))
    rows.append(("Tổng lượt gọi model", num(g(a, "llm_calls")), num(g(b, "llm_calls")), ""))
    for label, key in (("Tổng input tokens (ước tính)", "prompt_tokens_estimated"),
                       ("Tổng input tokens (Ollama báo)", "prompt_tokens_reported"),
                       ("Tổng token mới nếu có prefix cache", "prompt_tokens_incremental")):
        rows.append((label, num(g(a, key)), num(g(b, key)), pct_change(g(a, key), g(b, key)) if a and b else ""))
    rows.append(("Tổng output tokens", num(g(a, "output_tokens")), num(g(b, "output_tokens")), ""))
    rows.append(("Tổng thời gian (trung vị)", _fmt_s(a["latency_ms_median_total"]) if a else "-",
                 _fmt_s(b["latency_ms_median_total"]) if b else "-", ""))
    rows.append(("Tổng số lần search / sửa tham số", "-", f"{b['search_count']} / {b['argument_repairs']}" if b else "-", ""))
    return rows


# --------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------

def dry_run(config: Config, ctx: Context) -> int:
    q = DEFAULT_QUESTION.text
    defs = [s.definition for s in ctx.catalog.values()]
    a_tokens, a_bd = estimate_prompt([{"role": "system", "content": SYSTEM_DIRECT}, {"role": "user", "content": q}], defs)
    b_tokens, b_bd = estimate_prompt([{"role": "system", "content": SYSTEM_SEARCH}, {"role": "user", "content": q}],
                                     GATEWAY_TOOLS)
    t = Table(title=f"Dry run: lượt gọi đầu tiên (catalog {len(defs)} tool, num_ctx {config.num_ctx:,})")
    t.add_column("Chỉ số")
    t.add_column("Direct (A)", justify="right")
    t.add_column("Search (B)", justify="right")
    t.add_column("Chênh", justify="right")
    t.add_row("Số tool gửi lên API", str(len(defs)), str(len(GATEWAY_TOOLS)), "")
    t.add_row("Tool defs (KB)", f"{json_bytes(defs) / 1024:.1f}", f"{json_bytes(GATEWAY_TOOLS) / 1024:.1f}",
              pct_change(json_bytes(defs), json_bytes(GATEWAY_TOOLS)))
    t.add_row("Token lượt đầu (ước tính)", f"{a_tokens:,}", f"{b_tokens:,}", pct_change(a_tokens, b_tokens))
    fit = lambda n:"✅ vừa" if n * 1.25 <= config.num_ctx else "⚠ có thể vượt"
    t.add_row("Vừa num_ctx (× 1.25 an toàn)?", fit(a_tokens), fit(b_tokens), "")
    console.print(t)

    # recall@k chỉ chạy được khi có model embedding
    try:
        store = ctx.ensure_store()
    except Exception as exc:
        log(f"⚠ Bỏ qua recall@k: không embed được bằng {config.embed_model} ({type(exc).__name__}: {exc}). "
            f"Ollama đã chạy và đã `ollama pull {config.embed_model}` chưa?")
        return 0
    search_fn = lambda query, k: [n for n, _ in store.search_scored(query, k)]
    rt = Table(title=f"Recall@k trên {len(__import__('questions').RETRIEVAL_LABELS)} nhãn retrieval "
                     f"(embed {config.embed_model}, store {store.name})")
    rt.add_column("k")
    rt.add_column("recall", justify="right")
    misses = []
    for k in (1, 3, config.top_k, 10):
        r, rows = recall_at_k(search_fn, k)
        rt.add_row(str(k) + (" (top_k)" if k == config.top_k else ""), f"{r:.2f}")
        if k == config.top_k:
            misses = [x for x in rows if not x["hit"]]
    console.print(rt)
    for x in misses:
        log(f"  trượt @{config.top_k}: '{x['query']}' -> mong đợi {x['expected']} (hạng {x['rank']}), "
            f"top: {', '.join(x['top'])}")
    return 0


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="So sánh Direct vs Search tool discovery, chạy 100% local.")
    p.add_argument("--mode", choices=("both", "direct", "search"), default="both")
    p.add_argument("--all", action="store_true", help="chạy cả 8 câu hỏi")
    p.add_argument("--question", choices=list(QUESTIONS_BY_ID), help="chạy một câu cụ thể theo id")
    p.add_argument("--ask", help="câu hỏi tự nhập (không có luật chấm)")
    p.add_argument("--store", choices=("memory", "redis"), help="vector store (mặc định LAB_STORE hoặc memory)")
    p.add_argument("--verbose", action="store_true", help="in chi tiết từng bước agent")
    p.add_argument("--repeat", type=int, default=1, help="lặp N lần để lấy trung vị thời gian")
    p.add_argument("--dry-run", action="store_true", help="không gọi model chat: chỉ đếm token và recall@k")
    p.add_argument("--scale", type=int, help="mở rộng catalog lên N tool (thêm tool nhiễu)")
    p.add_argument("--top-k", type=int, help="ghi đè LAB_TOP_K")
    p.add_argument("--num-ctx", type=int, help="ghi đè LAB_NUM_CTX")
    p.add_argument("--model", help="ghi đè LAB_MODEL")
    p.add_argument("--no-save", action="store_true", help="không ghi file vào results/")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        config = Config.from_env(store=args.store, scale=args.scale, top_k=args.top_k, num_ctx=args.num_ctx,
                                 model=args.model)
    except ValueError as exc:
        log(f"Cấu hình không hợp lệ: {exc}")
        return 2
    ctx = get_context(config, log=log)

    st = catalog_stats(ctx.catalog)
    log(f"[catalog] {st['tool_count']} tool {st['by_domain']} | {st['tools_bytes'] / 1024:.1f} KB JSON | "
        f"{st['tools_tokens']:,} token (tiktoken cl100k) | mỗi tool {st['per_tool_tokens_min']}-"
        f"{st['per_tool_tokens_max']} token, TB {st['per_tool_tokens_avg']}")
    log(f"[config] model={config.model} embed={config.embed_model} num_ctx={config.num_ctx} top_k={config.top_k} "
        f"store={config.store} max_steps={config.max_steps} think={config.think}")

    if args.dry_run:
        return dry_run(config, ctx)

    try:
        client = ctx.ensure_client()
    except ModelError as exc:
        log(f"❌ {exc}")
        return 1
    except Exception as exc:
        log(f"❌ Không kết nối được Ollama: {type(exc).__name__}: {exc}. Hãy mở Ollama (open -a Ollama / ollama serve).")
        return 1
    mi = client.model_info
    log(f"[model] {mi.name} capabilities={mi.capabilities} context_length={mi.context_length} "
        f"think={'False' if mi.supports_thinking and not config.think else config.think if mi.supports_thinking else 'không truyền'}")

    modes = list(MODES) if args.mode == "both" else [args.mode]
    if "search" in modes:
        try:
            ctx.ensure_store()
        except Exception as exc:
            log(f"❌ Không dựng được catalog search ({type(exc).__name__}: {exc}). "
                f"Đã `ollama pull {config.embed_model}` chưa?")
            return 1
        log(f"[catalog] store đang dùng: {ctx.store_name}")

    log("[prepare] Lượt khởi động + hiệu chỉnh đếm token ...")
    ctx.prepare()
    cal = ctx.calibration
    log(f"[calibrate] cùng prompt 2 lần: Ollama báo {cal['reported_first']} rồi {cal['reported_second']} token "
        f"(ước tính tiktoken {cal['estimated']}) -> reported_includes_cached={cal['reported_includes_cached']}; "
        f"tỷ lệ reported/estimated (lượt nguội) = {cal['ratio_reported_over_estimated']}")

    if args.ask:
        questions = [args.ask]
    elif args.all:
        questions = list(QUESTIONS)
    elif args.question:
        questions = [QUESTIONS_BY_ID[args.question]]
    else:
        questions = [DEFAULT_QUESTION]

    on_event = verbose_printer if args.verbose else None
    runs: list[RunResult] = []
    # Chạy HẾT chế độ A rồi mới sang B để A tận dụng KV cache cho phần 90 tool lặp lại.
    for rep in range(max(1, args.repeat)):
        for mode in modes:
            for q in questions:
                qid = getattr(q, "id", "tự nhập")
                log(f"\n▶ [{mode}] {qid} (lần {rep + 1}/{args.repeat})")
                r = run_question(q, mode, config, on_event=on_event, ctx=ctx, repeat_index=rep)
                runs.append(r)
                mark = "chưa chấm" if r.correct is None else ("✅" if r.correct else "❌")
                log(f"  {mark} {r.metrics['llm_calls']} lượt gọi, {r.metrics['prompt_tokens_estimated']:,} token "
                    f"ước tính, {r.metrics['latency_ms_excl_load'] / 1000:.1f}s")

    # Bảng so sánh cho từng câu
    for qid, qtext, a, b, lat_a, lat_b in question_pairs(runs):
        console.print()
        print_comparison(f"{qid or 'Câu tự nhập'}: {qtext[:90]}", comparison_rows(a, b, lat_a, lat_b))
        if b and b.search:
            log(f"  Search: {b.search['search_count']} lần, query = {[s['query'] for s in b.search['searches']]}")
            log(f"  Tool tìm được: {b.search['found_tools']}")
        for r in (a, b):
            if r is not None and r.correct is False:
                log(f"\n❌ [{r.mode}] {qid} sai vì: {r.fail_reasons}")
                log(f"   Câu trả lời cuối: {r.answer}")
                log("   Log từng bước:")
                for ev in r.events:
                    verbose_printer(ev)

    if len(questions) > 1:
        console.print()
        print_comparison("Tổng kết", summary_rows(summarize_runs(runs)))

    notes = check_repeat_consistency(runs)
    for n in notes:
        log(f"⚠ {n}")
    if args.repeat > 1 and not notes:
        log(f"✔ {args.repeat} lần lặp cho cùng token và cùng câu trả lời.")

    if not args.no_save:
        doc = build_results_doc(ctx, runs, notes)
        jp, mp = save_results(doc, build_markdown(config, ctx, runs))
        log(f"\n💾 Đã lưu {jp} và {mp}")
    return 0


# --------------------------------------------------------------------------------------
# Gom kết quả theo câu hỏi + Markdown (dùng chung cho CLI và dashboard)
# --------------------------------------------------------------------------------------

def question_pairs(runs: list[RunResult]):
    """[(question_id, question, run A, run B, trung vị thời gian A, trung vị thời gian B)] theo thứ tự câu hỏi."""
    order = []
    for r in runs:
        if r.question not in order:
            order.append(r.question)
    out = []
    for qtext in order:
        rs = [r for r in runs if r.question == qtext]
        first = [r for r in rs if r.repeat_index == 0]
        a = next((r for r in first if r.mode == "direct"), None)
        b = next((r for r in first if r.mode == "search"), None)

        def lat(mode):
            v = [r.metrics["latency_ms_excl_load"] for r in rs if r.mode == mode]
            return statistics.median(v) if v else None
        out.append((rs[0].question_id, qtext, a, b, lat("direct"), lat("search")))
    return out


def build_markdown(config: Config, ctx: Context, runs: list[RunResult]) -> str:
    st = catalog_stats(ctx.catalog)
    md = ["# Kết quả benchmark\n",
          f"- Model: `{config.model}` | embed: `{config.embed_model}` | num_ctx: {config.num_ctx} | top_k: "
          f"{config.top_k} | store: {ctx.store_name or config.store} | catalog: {st['tool_count']} tool "
          f"({st['tools_tokens']:,} token)",
          f"- Hiệu chỉnh: `{json.dumps(ctx.calibration, ensure_ascii=False)}`\n"]
    pairs = question_pairs(runs)
    for qid, qtext, a, b, lat_a, lat_b in pairs:
        title = f"{qid or 'Câu tự nhập'}: {qtext}"
        md += [f"## {escape_md(title)}\n", markdown_table(comparison_rows(a, b, lat_a, lat_b)), ""]
        if b and b.search:
            md.append(f"- Search queries: {[s['query'] for s in b.search['searches']]}\n")
        for r in (a, b):
            if r is None:
                continue
            md.append(f"- **{r.mode}** gọi tool: {r.called_tools} — trả lời: {r.answer.strip()!r}\n")
            if r.correct is False:
                md.append(f"  - ❌ lý do: {r.fail_reasons}\n")
    if len(pairs) > 1:
        md += ["## Tổng kết\n", markdown_table(summary_rows(summarize_runs(runs))), ""]
    return "\n".join(md)


def escape_md(s: str) -> str:
    return s.replace("|", "\\|")


if __name__ == "__main__":
    sys.exit(main())
