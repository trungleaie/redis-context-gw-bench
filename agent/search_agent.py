"""Chế độ B (Search): danh sách tool gửi lên API LUÔN chỉ có 2 tool gateway.

- search_tools(query, top_k): tìm trong catalog, trả về định nghĩa đầy đủ của các tool khớp nhất
  (đi vào lịch sử dưới dạng message role=tool, KHÔNG thêm vào tham số `tools` của API).
- run_tool(name, arguments): kiểm tra tên + schema rồi chuyển lời gọi tới tool thật ở backend.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from agent.loop import SYSTEM_BASE, EventSink, LoopResult, run_loop
from backend.tools import execute, suggest_names
from config import TOP_K_MAX

MODE = "search"
SYSTEM_SEARCH = (SYSTEM_BASE + " Bạn có thể dùng hàng chục tool nhưng chưa thấy chúng. Hãy gọi search_tools để "
                 "tìm tool phù hợp, đọc schema, rồi gọi run_tool. Nếu bước tiếp theo cần loại dữ liệu khác, "
                 "hãy search lại.")

SEARCH_TOOLS_DEF = {
    "type": "function",
    "function": {
        "name": "search_tools",
        "description": (
            "Search the catalog of internal business tools (support tickets, CRM accounts and deals, billing "
            "invoices, payments and subscriptions) and return the FULL definitions (name, description, JSON "
            "parameters) of the best matching tools. Catalog tools cannot be called directly: search first, read "
            "the returned schema, then call run_tool. Write the query in English and describe the action you need, "
            "one kind of data per search, e.g. 'list tickets of a customer by status and priority' or 'get latest "
            "invoice of a customer'. If a later step needs a different kind of data, call search_tools again."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "English description of the action you need."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": TOP_K_MAX,
                          "description": f"How many tools to return (1-{TOP_K_MAX}). Optional."},
            },
            "required": ["query"],
        },
    },
}

RUN_TOOL_DEF = {
    "type": "function",
    "function": {
        "name": "run_tool",
        "description": (
            "Execute one catalog tool that you found with search_tools. Pass its exact name and an arguments "
            "object that matches its parameters schema. If the call is invalid you get {error, hint}: fix the "
            "name or arguments and call again."),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Exact tool name returned by search_tools."},
                "arguments": {"type": "object", "description": "Arguments matching that tool's parameters schema."},
            },
            "required": ["name", "arguments"],
        },
    },
}

GATEWAY_TOOLS = [SEARCH_TOOLS_DEF, RUN_TOOL_DEF]


@dataclass
class SearchLog:
    searches: list[dict] = field(default_factory=list)  # {query, top_k, results: [name...], scores}
    argument_repairs: int = 0
    run_tool_errors: int = 0

    @property
    def search_count(self) -> int:
        return len(self.searches)

    def to_dict(self) -> dict:
        return {"search_count": self.search_count, "searches": self.searches,
                "argument_repairs": self.argument_repairs, "run_tool_errors": self.run_tool_errors,
                "found_tools": sorted({n for s in self.searches for n in s["results"]})}


def make_executor(catalog: dict, store, default_top_k: int, log: SearchLog):
    def do_search(args):
        if isinstance(args, str):
            try:
                args = json.loads(args)
                log.argument_repairs += 1
            except json.JSONDecodeError:
                args = {"query": args}
        query = (args or {}).get("query")
        if not isinstance(query, str) or not query.strip():
            return {"error": "query is required", "hint": "Call search_tools with {\"query\": \"...\"} in English."}, \
                {"kind": "search_tools"}
        try:
            top_k = int(args.get("top_k") or default_top_k)
        except (TypeError, ValueError):
            top_k = default_top_k
        top_k = max(1, min(TOP_K_MAX, top_k))
        scored = store.search_scored(query, top_k)
        from catalog.store import public_definition

        results = [public_definition(catalog[n]) for n, _ in scored]
        log.searches.append({"query": query, "top_k": top_k, "results": [n for n, _ in scored],
                             "scores": [round(s, 4) for _, s in scored]})
        payload = {"query": query, "tools": results,
                   "next": "Pick the right tool and call run_tool with its exact name and arguments."}
        return payload, {"kind": "search_tools", "query": query, "found": [n for n, _ in scored],
                         "scores": [round(s, 4) for _, s in scored]}

    def do_run(args):
        if isinstance(args, str):
            try:
                args = json.loads(args)
                log.argument_repairs += 1
            except json.JSONDecodeError:
                log.run_tool_errors += 1
                return {"error": "run_tool arguments are not valid JSON",
                        "hint": "Pass {\"name\": \"...\", \"arguments\": {...}}."}, {"kind": "run_tool"}
        args = args or {}
        name = args.get("name")
        inner = args.get("arguments", {})
        # arguments của tool đích đến dưới dạng chuỗi JSON: parse lại và đếm số lần sửa
        if isinstance(inner, str):
            try:
                inner = json.loads(inner) if inner.strip() else {}
                log.argument_repairs += 1
            except json.JSONDecodeError:
                log.run_tool_errors += 1
                return {"error": "arguments must be a JSON object, got an unparseable string",
                        "hint": "Pass arguments as an object, e.g. {\"customer_id\": \"CUS-007\"}."}, \
                    {"kind": "run_tool", "target": name}
        if not isinstance(name, str) or not name:
            log.run_tool_errors += 1
            return {"error": "name is required", "hint": "Use the exact tool name returned by search_tools."}, \
                {"kind": "run_tool"}
        if name not in catalog:
            log.run_tool_errors += 1
            close = suggest_names(name, catalog)
            return {"error": f"unknown tool '{name}'",
                    "hint": (f"Did you mean {close}? " if close else "") + "Call search_tools to find the exact name."}, \
                {"kind": "run_tool", "target": name}
        result = execute(name, inner, catalog)
        if isinstance(result, dict) and "error" in result and result.get("error", "").startswith("invalid arguments"):
            log.run_tool_errors += 1
        return result, {"kind": "run_tool", "target": name, "target_arguments": inner}

    def executor(name, args):
        if name == "search_tools":
            return do_search(args)
        if name == "run_tool":
            return do_run(args)
        # Model gọi thẳng tên tool catalog (không qua run_tool): không cho phép, nhắc lại cách dùng.
        log.run_tool_errors += 1
        return {"error": f"'{name}' is not directly callable in this mode",
                "hint": "Only search_tools and run_tool are available. Call run_tool with "
                        f"{{\"name\": \"{name}\", \"arguments\": {{...}}}}."}, {"kind": "invalid_direct_call"}

    return executor


def run_search(question: str, catalog: dict, store, client, config, sink: EventSink) -> tuple[LoopResult, SearchLog]:
    log = SearchLog()
    executor = make_executor(catalog, store, config.top_k, log)

    def guard(tools):
        # Bất biến quan trọng nhất của chế độ B: chỉ 2 tool gateway trong tham số `tools` của API.
        assert len(tools) == 2, f"Chế độ search phải gửi đúng 2 tool, đang gửi {len(tools)}"

    result = run_loop(mode=MODE, system_prompt=SYSTEM_SEARCH, question=question, tools=GATEWAY_TOOLS,
                      tools_ref="gateway", executor=executor, client=client, max_steps=config.max_steps,
                      sink=sink, before_call=guard)
    return result, log
