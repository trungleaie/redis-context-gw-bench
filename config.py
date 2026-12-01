"""Cấu hình của benchmark.

Mọi hàm lõi nhận `config` qua tham số, không đọc biến môi trường lúc import,
để dashboard (giai đoạn 2) có thể đổi tham số ngay trong lúc chạy.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace

# Tiền tố bắt buộc cho một số model embedding (theo tên model).
# nomic-embed-text cần tiền tố riêng cho văn bản được index và cho câu truy vấn.
EMBED_PREFIXES: dict[str, dict[str, str]] = {
    "nomic-embed-text": {"document": "search_document: ", "query": "search_query: "},
}

TOP_K_MAX = 10
VALID_STORES = ("memory", "redis")


def embed_prefix(embed_model: str, kind: str) -> str:
    """Trả về tiền tố cho `kind` = "document" hoặc "query" (rỗng nếu model không cần)."""
    base = embed_model.split(":")[0]
    return EMBED_PREFIXES.get(base, {}).get(kind, "")


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    model: str = "qwen3.5:9b"
    embed_model: str = "bge-m3"
    num_ctx: int = 49152
    top_k: int = 5
    max_steps: int = 12
    think: bool = False
    store: str = "memory"
    redis_url: str = "redis://localhost:6379"
    scale: int = 90  # tổng số tool trong catalog (>= 90)
    temperature: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= TOP_K_MAX:
            raise ValueError(f"top_k phải trong khoảng 1..{TOP_K_MAX}, nhận {self.top_k}")
        if self.store not in VALID_STORES:
            raise ValueError(f"store phải là một trong {VALID_STORES}, nhận {self.store!r}")
        if self.scale < 90:
            raise ValueError("scale phải >= 90 (90 tool gốc luôn có mặt)")
        if self.max_steps < 1:
            raise ValueError("max_steps phải >= 1")

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, **overrides) -> "Config":
        """Đọc cấu hình từ biến môi trường `LAB_*`, sau đó áp `overrides` (từ CLI)."""
        env = dict(os.environ if env is None else env)
        d = cls()
        cfg = cls(
            model=env.get("LAB_MODEL") or d.model,
            embed_model=env.get("LAB_EMBED_MODEL") or d.embed_model,
            num_ctx=int(env.get("LAB_NUM_CTX") or d.num_ctx),
            top_k=int(env.get("LAB_TOP_K") or d.top_k),
            max_steps=int(env.get("LAB_MAX_STEPS") or d.max_steps),
            think=_env_bool(env.get("LAB_THINK"), d.think),
            store=(env.get("LAB_STORE") or d.store).lower(),
            redis_url=env.get("LAB_REDIS_URL") or d.redis_url,
        )
        overrides = {k: v for k, v in overrides.items() if v is not None}
        return replace(cfg, **overrides) if overrides else cfg

    def with_(self, **changes) -> "Config":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)
