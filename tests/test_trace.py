"""Chạy trọn run_question với client giả, lưu file kết quả rồi dựng lại số liệu chỉ từ trace."""

import pytest

from agent.runner import (Context, build_results_doc, load_results, reconstruct_run, run_question, runs_from_doc,
                          save_results, summarize_runs, UnsupportedSchema)
from backend.tools import TOOLS
from catalog.store import MemoryStore
from config import Config
from tests.conftest import ScriptedClient, answer, call
from questions import DEFAULT_QUESTION

GOOD = "TCK-1042 và TCK-1077 đang mở, urgent. Hóa đơn INV-2291 quá hạn, chưa thanh toán."


def _ctx(client, hash_embedder, tmp_path):
    cfg = Config()
    store = MemoryStore(hash_embedder, cache_dir=tmp_path, log=lambda *_: None)
    store.index(TOOLS)
    return Context(config=cfg, catalog=dict(TOOLS), client=client, embedder=hash_embedder, store=store,
                   calibration={"reported_includes_cached": True}, log=lambda *_: None)


def _run_both(hash_embedder, tmp_path):
    direct_client = ScriptedClient([
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "list_tickets_by_customer",
                          "arguments": {"customer_id": "CUS-007", "status": "open", "priority": "urgent"}}},
            {"function": {"name": "get_latest_invoice", "arguments": {"customer_id": "CUS-007"}}}]},
        answer(GOOD),
    ])
    ctx = _ctx(direct_client, hash_embedder, tmp_path)
    events = []
    a = run_question(DEFAULT_QUESTION, "direct", ctx.config, on_event=events.append, ctx=ctx)

    search_client = ScriptedClient([
        call("search_tools", query="list tickets of a customer by status and priority"),
        call("run_tool", name="list_tickets_by_customer",
             arguments={"customer_id": "CUS-007", "status": "open", "priority": "urgent"}),
        call("search_tools", query="latest invoice of a customer"),
        call("run_tool", name="get_latest_invoice", arguments='{"customer_id": "CUS-007"}'),
        answer(GOOD),
    ])
    ctx.client = search_client
    b = run_question(DEFAULT_QUESTION, "search", ctx.config, ctx=ctx)
    return ctx, a, b, events, direct_client, search_client


def test_both_modes_end_to_end(hash_embedder, tmp_path):
    ctx, a, b, events, dc, sc = _run_both(hash_embedder, tmp_path)
    assert a.correct and b.correct
    assert a.metrics["llm_calls"] == 2 and b.metrics["llm_calls"] == 5
    # Direct gửi đủ 90 tool mỗi lượt; Search luôn đúng 2 tool
    assert all(len(c["tools"]) == 90 for c in dc.calls)
    assert all(len(c["tools"]) == 2 for c in sc.calls)
    assert b.search["search_count"] == 2 and b.search["argument_repairs"] == 1
    assert b.metrics["prompt_tokens_estimated"] < a.metrics["prompt_tokens_estimated"]
    # event được phát qua callback với step/mode/t_ms
    assert {e["type"] for e in events} >= {"llm_call", "tool_call", "tool_result", "final_answer"}
    assert all({"step", "mode", "t_ms"} <= set(e) for e in events)
    assert a.called_tools == ["list_tickets_by_customer", "get_latest_invoice"]
    assert b.called_tools == ["list_tickets_by_customer", "get_latest_invoice"]
    # breakdown cộng lại xấp xỉ tổng payload
    for e in a.events + b.events:
        if e["type"] == "llm_call":
            s = e["stats"]
            assert abs(sum(s["breakdown"].values()) - s["prompt_tokens_estimated"]) <= 0.02 * s["prompt_tokens_estimated"] + 20
    # search mode: kết quả search nằm trong breakdown "search_results" từ lượt thứ 2
    calls_b = [e for e in b.events if e["type"] == "llm_call"]
    assert calls_b[0]["stats"]["breakdown"]["search_results"] == 0
    assert calls_b[1]["stats"]["breakdown"]["search_results"] > 0


def test_results_file_roundtrip_reconstructs_table(hash_embedder, tmp_path):
    ctx, a, b, *_ = _run_both(hash_embedder, tmp_path)
    doc = build_results_doc(ctx, [a, b])
    jp, mp = save_results(doc, "# test", results_dir=tmp_path / "results")
    loaded = load_results(jp)
    assert loaded["schema_version"] == 1
    # 90 định nghĩa chỉ lưu một lần, event chỉ tham chiếu
    assert len(loaded["tool_sets"]["catalog"]["definitions"]) == 90
    for run, orig in zip(loaded["runs"], (a, b)):
        rec = reconstruct_run(run)
        assert rec["llm_calls"] == orig.metrics["llm_calls"]
        assert rec["prompt_tokens_estimated"] == orig.metrics["prompt_tokens_estimated"]
        assert rec["prompt_tokens_reported"] == orig.metrics["prompt_tokens_reported"]
        llm = [e for e in orig.events if e["type"] == "llm_call"]
        assert rec["breakdowns"] == [e["stats"]["breakdown"] for e in llm]
        assert set(rec["tools_refs"]) == {"catalog" if orig.mode == "direct" else "gateway"}
        assert all("definitions" not in e for e in run["events"])
    assert summarize_runs(runs_from_doc(loaded)) == loaded["summary"]


def test_unknown_schema_version_is_rejected(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"schema_version": 999, "runs": []}')
    with pytest.raises(UnsupportedSchema, match="Không đọc được phiên bản này"):
        load_results(p)


def test_max_steps_counts_as_failure(hash_embedder, tmp_path):
    client = ScriptedClient([call("search_tools", query="tickets")] * 3)
    ctx = _ctx(client, hash_embedder, tmp_path)
    cfg = Config(max_steps=3)
    ctx.config = cfg
    r = run_question(DEFAULT_QUESTION, "search", cfg, ctx=ctx)
    assert r.hit_max_steps and r.correct is False and "chạm MAX_STEPS" in r.fail_reasons


def test_ctx_overflow_flag(hash_embedder, tmp_path):
    cfg = Config(num_ctx=8192)
    client = ScriptedClient([answer("không biết")], cfg)
    ctx = _ctx(client, hash_embedder, tmp_path)
    ctx.config = cfg
    r = run_question(DEFAULT_QUESTION, "direct", cfg, ctx=ctx)
    assert r.metrics["ctx_overflow"] is True


def test_prefix_cache_metric():
    from metrics.tokens import aggregate

    base = {"prompt_tokens_reported": 0, "tools_bytes": 1, "output_tokens": 1, "latency_ms": 10, "load_ms": 0,
            "breakdown": {}}
    agg = aggregate([{**base, "prompt_tokens_estimated": 1000}, {**base, "prompt_tokens_estimated": 1300},
                     {**base, "prompt_tokens_estimated": 1350}])
    assert agg["prompt_tokens_estimated"] == 3650
    assert agg["prompt_tokens_incremental"] == 1350
