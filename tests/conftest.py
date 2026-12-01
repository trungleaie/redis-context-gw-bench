"""Cấu hình pytest.

Hai nhóm test:
- Không cần Ollama: chạy mọi lúc.
- @pytest.mark.ollama: cần Ollama đang chạy và đã pull model embedding; tự skip nếu chưa có.
- @pytest.mark.redis: cần thêm Redis (docker compose up -d --wait); tự skip nếu chưa có.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import db  # noqa: E402
from config import Config  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "ollama: cần Ollama đang chạy (tự skip nếu không có)")
    config.addinivalue_line("markers", "redis: cần Redis Stack/Redis 8 đang chạy (tự skip nếu không có)")


def _ollama_ok(embed_model: str) -> tuple[bool, str]:
    try:
        import ollama

        names = {m.model for m in ollama.Client(timeout=3).list().models}
        if not any(n.split(":")[0] == embed_model.split(":")[0] for n in names):
            return False, f"chưa pull model embedding {embed_model}"
        return True, ""
    except Exception as exc:
        return False, f"Ollama chưa chạy ({type(exc).__name__})"


def pytest_collection_modifyitems(config, items):
    embed_model = os.environ.get("LAB_EMBED_MODEL", "bge-m3")
    ok, why = _ollama_ok(embed_model)
    redis_url = os.environ.get("LAB_REDIS_URL", "redis://localhost:6379")
    from catalog.store import redis_available

    r_ok, r_why = redis_available(redis_url, timeout=0.5)
    for item in items:
        if "ollama" in item.keywords and not ok:
            item.add_marker(pytest.mark.skip(reason=why))
        if "redis" in item.keywords and not r_ok:
            item.add_marker(pytest.mark.skip(reason=f"Redis không sẵn sàng: {r_why}"))


@pytest.fixture(autouse=True)
def fresh_db():
    db.reset()
    yield
    db.reset()


class HashEmbedder:
    """Embedder giả, tất định: bag-of-words băm vào 256 chiều. Đủ để test luồng search mà không cần Ollama."""

    model = "fake-hash-embed"

    def embed(self, texts, kind="document"):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace("_", " ").replace("|", " ").split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


class ScriptedClient:
    """ChatClient giả: trả lần lượt các message được kịch bản sẵn, nhưng đo token như client thật."""

    def __init__(self, script, config=None):
        from agent.llm import ModelInfo

        self.script = list(script)
        self.config = config or Config()
        self.model_info = ModelInfo("fake", ["tools"], 262144, True, False)
        self.calls = []

    def chat(self, messages, tools):
        from metrics.tokens import estimate_prompt, json_bytes

        self.calls.append({"tools": list(tools), "messages": list(messages)})
        est, bd = estimate_prompt(messages, tools)
        msg = self.script.pop(0)
        stats = {"prompt_tokens_estimated": est, "prompt_tokens_reported": int(est * 0.9),
                 "tools_bytes": json_bytes(tools), "tools_count": len(tools), "output_tokens": 20,
                 "latency_ms": 100.0, "load_ms": 0.0, "prompt_eval_ms": 50.0, "breakdown": bd,
                 "ctx_overflow": est * 1.25 > self.config.num_ctx, "messages_count": len(messages),
                 "had_thinking": False, "warnings": []}
        return msg, stats


def call(tool_name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": tool_name, "arguments": arguments}}]}


def answer(text):
    return {"role": "assistant", "content": text}


@pytest.fixture
def hash_embedder():
    return HashEmbedder()
