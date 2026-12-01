"""Đếm byte, ước tính token và gom số liệu từng lượt gọi model.

Chỉ số chính là `prompt_tokens_estimated`: đếm bằng tiktoken (cl100k_base) trên toàn bộ payload
gửi đi (messages + tools đã serialize JSON). Nó tất định và không phụ thuộc KV cache của Ollama,
nhưng KHÔNG phải tokenizer thật của Qwen; tỷ lệ lệch được đo ở bước hiệu chỉnh.
"""

from __future__ import annotations

import json
from functools import lru_cache

import tiktoken

BREAKDOWN_KEYS = ("system", "tool_defs", "question", "assistant", "search_results", "tool_results")
SEARCH_TOOL_NAME = "search_tools"


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("cl100k_base")


@lru_cache(maxsize=4096)
def _count_cached(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))


def count_tokens(text: str) -> int:
    return _count_cached(text)


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def json_bytes(obj) -> int:
    return len(dumps(obj).encode("utf-8"))


def message_category(msg: dict) -> str:
    role = msg.get("role")
    if role == "system":
        return "system"
    if role == "user":
        return "question"
    if role == "assistant":
        return "assistant"
    if role == "tool":
        return "search_results" if msg.get("tool_name") == SEARCH_TOOL_NAME else "tool_results"
    return "assistant"


def estimate_prompt(messages: list[dict], tools: list[dict]) -> tuple[int, dict]:
    """Trả (tổng token ước tính của payload, breakdown theo thành phần).

    Tổng đếm trên JSON của cả payload; breakdown đếm từng phần riêng, nên tổng các phần
    xấp xỉ (không bằng tuyệt đối) tổng payload do các dấu ngoặc/ dấu phẩy nối giữa các phần.
    """
    total = count_tokens(dumps({"messages": messages, "tools": tools}))
    bd = {k: 0 for k in BREAKDOWN_KEYS}
    bd["tool_defs"] = count_tokens(dumps(tools)) if tools else 0
    for m in messages:
        bd[message_category(m)] += count_tokens(dumps(m))
    return total, bd


def aggregate(llm_stats: list[dict]) -> dict:
    """Gom số liệu của một lượt chạy (một câu hỏi, một chế độ) từ stats của từng lượt gọi model."""
    calls = len(llm_stats)
    est = [s["prompt_tokens_estimated"] for s in llm_stats]
    # Token mới nếu có prefix cache: lượt đầu tính đủ, các lượt sau chỉ tính phần prompt dài ra.
    incremental = 0
    prev = 0
    for e in est:
        incremental += e if prev == 0 else max(0, e - prev)
        prev = e
    breakdown_total = {k: sum(s["breakdown"].get(k, 0) for s in llm_stats) for k in BREAKDOWN_KEYS}
    return {
        "llm_calls": calls,
        "tool_defs_bytes_per_call": max((s["tools_bytes"] for s in llm_stats), default=0),
        "tool_defs_kb_per_call": round(max((s["tools_bytes"] for s in llm_stats), default=0) / 1024, 1),
        "prompt_tokens_estimated": sum(est),
        "prompt_tokens_reported": sum(s["prompt_tokens_reported"] or 0 for s in llm_stats),
        "prompt_tokens_incremental": incremental,
        "output_tokens": sum(s["output_tokens"] or 0 for s in llm_stats),
        "latency_ms": sum(s["latency_ms"] for s in llm_stats),
        "load_ms": sum(s["load_ms"] for s in llm_stats),
        "latency_ms_excl_load": sum(max(0, s["latency_ms"] - s["load_ms"]) for s in llm_stats),
        "max_prompt_tokens_estimated": max(est, default=0),
        "breakdown_total": breakdown_total,
        "ctx_overflow": any(s.get("ctx_overflow") for s in llm_stats),
    }


def pct_change(a: float, b: float) -> str:
    if not a:
        return "-"
    return f"{(b - a) / a * 100:+.0f}%"
