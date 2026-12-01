"""Vector store cho catalog tool.

- MemoryStore: numpy, cosine trong RAM (mặc định, và là phương án dự phòng khi Redis không chạy).
- RedisStore: Redis 8 + redisvl, index `tool_catalog`.

Hai backend phải trả về cùng thứ tự kết quả cho cùng query (có test).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

import numpy as np

from catalog.indexer import CACHE_DIR, EmbedderLike, embed_catalog

INDEX_NAME = "tool_catalog"


def public_definition(spec) -> dict:
    """Phần định nghĩa trả cho model trong kết quả search_tools: name, description, parameters."""
    fn = spec.definition["function"]
    return {"name": fn["name"], "description": fn["description"], "parameters": fn["parameters"]}


class VectorStore(ABC):
    name = "base"

    def __init__(self, embedder: EmbedderLike, cache_dir=CACHE_DIR, log=print):
        self.embedder = embedder
        self.cache_dir = cache_dir
        self.log = log
        self.catalog: dict = {}
        self.names: list[str] = []
        self.vectors: np.ndarray | None = None

    def index(self, tools: dict) -> None:
        """Embed (có cache) rồi nạp toàn bộ catalog vào store."""
        self.catalog = tools
        self.names, self.vectors = embed_catalog(tools, self.embedder, self.cache_dir, self.log)
        self._load()

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.embed([query], kind="query")[0]

    def search_scored(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Trả [(tên tool, điểm cosine)] giảm dần."""
        return self.search_vector(self.embed_query(query), top_k)

    def search(self, query: str, top_k: int) -> list[dict]:
        """Trả định nghĩa đầy đủ của top_k tool khớp nhất."""
        return [public_definition(self.catalog[n]) for n, _ in self.search_scored(query, top_k)]

    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def search_vector(self, vec: np.ndarray, top_k: int) -> list[tuple[str, float]]: ...


class MemoryStore(VectorStore):
    name = "memory"

    def _load(self) -> None:
        pass  # vector đã chuẩn hóa nằm sẵn trong self.vectors

    def search_vector(self, vec, top_k):
        scores = self.vectors @ vec.astype(np.float32)
        # sắp xếp ổn định: điểm giảm dần, hòa điểm thì theo tên
        order = sorted(range(len(self.names)), key=lambda i: (-float(scores[i]), self.names[i]))[:top_k]
        return [(self.names[i], float(scores[i])) for i in order]


class RedisStore(VectorStore):
    name = "redis"

    def __init__(self, embedder, redis_url: str, cache_dir=CACHE_DIR, log=print):
        super().__init__(embedder, cache_dir, log)
        self.redis_url = redis_url
        self._index = None

    def _load(self) -> None:
        from redisvl.index import SearchIndex

        dim = int(self.vectors.shape[1])
        schema = {
            "index": {"name": INDEX_NAME, "prefix": "tool", "storage_type": "hash"},
            "fields": [
                {"name": "name", "type": "tag"},
                {"name": "domain", "type": "tag"},
                {"name": "embedding", "type": "vector",
                 "attrs": {"dims": dim, "distance_metric": "cosine", "algorithm": "flat", "datatype": "float32"}},
            ],
            # field `definition` (JSON của tool) được lưu trong hash nhưng KHÔNG khai báo trong schema:
            # không cần full-text search trên nó.
        }
        index = SearchIndex.from_dict(schema, redis_url=self.redis_url)
        index.create(overwrite=True, drop=True)  # xóa và dựng lại index mỗi lần chạy
        records = [{
            "name": n, "domain": self.catalog[n].domain,
            "embedding": self.vectors[i].astype(np.float32).tobytes(),
            "definition": json.dumps(public_definition(self.catalog[n]), ensure_ascii=False),
        } for i, n in enumerate(self.names)]
        index.load(records, id_field="name")
        self._index = index
        self.log(f"[catalog] Đã nạp {len(records)} tool vào Redis index '{INDEX_NAME}'")

    def search_vector(self, vec, top_k):
        from redisvl.query import VectorQuery

        q = VectorQuery(vector=vec.astype(np.float32).tolist(), vector_field_name="embedding",
                        return_fields=["name"], num_results=top_k)
        rows = self._index.query(q)
        out = [(r["name"], 1.0 - float(r["vector_distance"])) for r in rows]
        # cùng quy tắc hòa điểm với MemoryStore (làm tròn để bỏ nhiễu float32)
        out.sort(key=lambda x: (-round(x[1], 5), x[0]))
        return out


def redis_available(url: str, timeout: float = 1.0) -> tuple[bool, str]:
    try:
        import redis

        r = redis.Redis.from_url(url, socket_connect_timeout=timeout, socket_timeout=timeout)
        r.ping()
        try:
            r.execute_command("FT._LIST")
        except Exception as exc:  # Redis không có module search
            return False, f"Redis chạy nhưng không hỗ trợ vector search (FT.*): {exc}"
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def make_store(store: str, redis_url: str, embedder: EmbedderLike, log=print,
               cache_dir=CACHE_DIR) -> VectorStore:
    """Tạo store theo tên; chọn redis mà không kết nối được thì rơi về memory (in một dòng thông báo)."""
    if store == "redis":
        ok, why = redis_available(redis_url)
        if ok:
            return RedisStore(embedder, redis_url, cache_dir, log)
        log(f"[catalog] ⚠ Không kết nối được Redis tại {redis_url} ({why}) -> dùng store 'memory'.")
    return MemoryStore(embedder, cache_dir, log)
