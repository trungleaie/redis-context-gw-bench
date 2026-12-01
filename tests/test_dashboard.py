"""Nạp từng trang dashboard bằng streamlit AppTest với một file kết quả mẫu; không được có exception."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agent.runner import build_results_doc, save_results  # noqa: E402
from run_benchmark import build_markdown, comparison_rows  # noqa: E402
from tests.test_trace import _run_both  # noqa: E402

DASH = Path(__file__).resolve().parent.parent / "dashboard"
PAGES = ["app.py", "pages/0_thiet_lap.py", "pages/1_chay_thu.py", "pages/2_trace_ab.py", "pages/3_phong_thi_nghiem_search.py",
         "pages/4_quet_tham_so.py", "pages/5_lich_su.py"]


@pytest.fixture
def sample_results(tmp_path, hash_embedder, monkeypatch):
    ctx, a, b, *_ = _run_both(hash_embedder, tmp_path)
    rdir = tmp_path / "results"
    save_results(build_results_doc(ctx, [a, b]), build_markdown(ctx.config, ctx, [a, b]), rdir)
    # một bản thứ hai để trang Lịch sử có thể so sánh, và một file có schema lạ
    doc2 = build_results_doc(ctx.__class__(**{**ctx.__dict__, "config": ctx.config.with_(top_k=3)}), [a, b])
    (rdir / "20990101-000000.json").write_text(json.dumps(doc2, ensure_ascii=False))
    (rdir / "00000000-000000.json").write_text(json.dumps({"schema_version": 999, "runs": []}))
    monkeypatch.setenv("LAB_RESULTS_DIR", str(rdir))
    monkeypatch.setenv("LAB_FORCE_OFFLINE", "1")  # giả lập Ollama tắt: trang cần Ollama phải báo rõ, không văng lỗi
    return rdir, a, b


@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads_without_exception_when_offline(sample_results, page):
    at = AppTest.from_file(str(DASH / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_trace_page_numbers_match_cli_table(sample_results):
    rdir, a, b = sample_results
    at = AppTest.from_file(str(DASH / "pages/2_trace_ab.py"), default_timeout=60)
    # file do save_results tạo (không phải bản phụ top_k=3 hay file schema lạ)
    at.session_state["selected_result"] = str(next(p for p in rdir.glob("*.json")
                                                   if not p.name.startswith(("0000", "2099"))))
    at.run()
    assert not at.exception
    table = at.dataframe[0].value
    cli_rows = comparison_rows(a, b)
    for (label, va, vb, delta), (_, row) in zip(cli_rows, table.iterrows()):
        if label.startswith("Thời gian"):
            continue
        assert row["Chỉ số"] == label and row["Direct (A)"] == va and row["Search (B)"] == vb, label


def test_unknown_schema_is_reported_not_raised(sample_results):
    rdir, *_ = sample_results
    at = AppTest.from_file(str(DASH / "pages/2_trace_ab.py"), default_timeout=60)
    at.session_state["selected_result"] = str(rdir / "00000000-000000.json")
    at.run()
    assert not at.exception
    assert any("Không đọc được phiên bản này" in e.value for e in at.error)


def test_offline_pages_explain_what_is_missing(sample_results):
    at = AppTest.from_file(str(DASH / "pages/3_phong_thi_nghiem_search.py"), default_timeout=60).run()
    assert any("cần Ollama" in e.value for e in at.error)


def test_run_page_executes_batch_and_saves(sample_results, hash_embedder, tmp_path):
    """Bấm 'Chạy cả hai' trên trang Chạy thử: chạy thật qua run_question (client giả), hiện bảng, lưu file."""
    from agent import runner
    from config import Config
    from dashboard import state
    from tests.conftest import ScriptedClient, answer, call
    from tests.test_trace import GOOD, _ctx

    rdir, *_ = sample_results
    base = state.default_config()
    cfg = Config(model=base.model, embed_model=base.embed_model, num_ctx=base.num_ctx, top_k=base.top_k,
                 max_steps=base.max_steps, think=base.think, store=base.store, redis_url=base.redis_url, scale=90)
    client = ScriptedClient([
        call("list_tickets_by_customer", customer_id="CUS-007", status="open", priority="urgent"),
        call("get_latest_invoice", customer_id="CUS-007"), answer(GOOD),
        call("search_tools", query="tickets of a customer"),
        call("run_tool", name="list_tickets_by_customer",
             arguments={"customer_id": "CUS-007", "status": "open", "priority": "urgent"}),
        call("search_tools", query="latest invoice"),
        call("run_tool", name="get_latest_invoice", arguments={"customer_id": "CUS-007"}),
        answer(GOOD),
    ], cfg)
    ctx = _ctx(client, hash_embedder, tmp_path)
    ctx.config = cfg
    key = tuple(sorted(cfg.to_dict().items()))
    runner._CTX_CACHE[key] = ctx
    try:
        before = set(rdir.glob("*.json"))
        at = AppTest.from_file(str(DASH / "pages/1_chay_thu.py"), default_timeout=60)
        at.session_state["pending_modes"] = ["direct", "search"]  # như vừa bấm nút "Chạy cả hai"
        at.session_state[state.KEY_RUNNING] = True
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        run_errors = [e.value for e in at.error if e.value.startswith("Lỗi khi chạy")]
        assert not run_errors, run_errors
        new = set(rdir.glob("*.json")) - before
        assert len(new) == 1
        doc = runner.load_results(new.pop())
        assert [r["mode"] for r in doc["runs"]] == ["direct", "search"]
        assert all(r["correct"] for r in doc["runs"])
        assert at.session_state[state.KEY_RUNNING] is False
        assert any(df.value.iloc[-1, 1] == "✅" for df in at.dataframe)  # bảng kết quả giống dòng lệnh
    finally:
        runner._CTX_CACHE.pop(key, None)
