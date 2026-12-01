import json

from agent.search_agent import SearchLog, make_executor
from backend.tools import TOOLS
from catalog.store import MemoryStore


def _executor(hash_embedder, tmp_path):
    store = MemoryStore(hash_embedder, cache_dir=tmp_path, log=lambda *_: None)
    store.index(TOOLS)
    log = SearchLog()
    return make_executor(TOOLS, store, 5, log), log


def test_run_tool_unknown_name_suggests(hash_embedder, tmp_path):
    ex, log = _executor(hash_embedder, tmp_path)
    res, meta = ex("run_tool", {"name": "get_latest_invoices", "arguments": {"customer_id": "CUS-007"}})
    assert "unknown tool" in res["error"]
    assert "get_latest_invoice" in res["hint"]
    assert log.run_tool_errors == 1


def test_run_tool_bad_arguments_reports_missing_field(hash_embedder, tmp_path):
    ex, _ = _executor(hash_embedder, tmp_path)
    res, _ = ex("run_tool", {"name": "list_tickets_by_customer", "arguments": {"status": "open"}})
    assert res["error"].startswith("invalid arguments")
    assert "customer_id" in res["hint"]
    res, _ = ex("run_tool", {"name": "get_customer", "arguments": {"customer_id": "ACME Corp"}})
    assert "does not match" in res["error"]


def test_run_tool_parses_string_arguments_and_counts_repairs(hash_embedder, tmp_path):
    ex, log = _executor(hash_embedder, tmp_path)
    res, meta = ex("run_tool", {"name": "get_latest_invoice", "arguments": json.dumps({"customer_id": "CUS-007"})})
    assert res["invoice"]["id"] == "INV-2291"
    assert log.argument_repairs == 1
    # cả payload của run_tool là chuỗi JSON
    res, _ = ex("run_tool", json.dumps({"name": "get_invoice", "arguments": {"invoice_id": "INV-2291"}}))
    assert res["id"] == "INV-2291"
    assert log.argument_repairs == 2


def test_search_tools_returns_full_definitions_and_logs(hash_embedder, tmp_path):
    ex, log = _executor(hash_embedder, tmp_path)
    res, meta = ex("search_tools", {"query": "latest invoice of a customer", "top_k": 3})
    assert len(res["tools"]) == 3
    assert set(res["tools"][0]) == {"name", "description", "parameters"}
    assert log.search_count == 1 and log.searches[0]["top_k"] == 3


def test_direct_call_of_catalog_tool_is_rejected_in_search_mode(hash_embedder, tmp_path):
    ex, _ = _executor(hash_embedder, tmp_path)
    res, _ = ex("get_invoice", {"invoice_id": "INV-2291"})
    assert "not directly callable" in res["error"]
