"""Embed mô tả tool bằng Ollama, có cache trên đĩa.

Văn bản embed cho mỗi tool: "{domain} | {name} | {description}".
Cache: catalog/.cache/<hash>.npz, hash = sha256(tên model embed + tiền tố + toàn bộ văn bản).
Sửa mô tả, đổi model hoặc đổi --scale thì hash đổi và tự embed lại.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from config import embed_prefix

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
BATCH = 32


class EmbedderLike(Protocol):
    model: str

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray: ...


class OllamaEmbedder:
    """Gọi ollama.embed theo lô; trả về ma trận float32 đã chuẩn hóa L2 (để cosine = tích vô hướng)."""

    def __init__(self, model: str, client=None):
        import ollama

        self.model = model
        self.client = client or ollama.Client()
        self.dim: int | None = None  # lấy từ kết quả embed thật, không ghi cứng

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        prefix = embed_prefix(self.model, kind)
        out = []
        for i in range(0, len(texts), BATCH):
            chunk = [prefix + t for t in texts[i:i + BATCH]]
            resp = self.client.embed(model=self.model, input=chunk)
            out.extend(resp.embeddings)
        mat = np.asarray(out, dtype=np.float32)
        self.dim = int(mat.shape[1])
        return normalize(mat)


def normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


def tool_text(spec) -> str:
    fn = spec.definition["function"]
    return f"{spec.domain} | {fn['name']} | {fn['description']}"


def cache_key(model: str, texts: list[str]) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(embed_prefix(model, "document").encode())
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode())
    return h.hexdigest()[:24]


def embed_catalog(catalog: dict, embedder: EmbedderLike, cache_dir: Path | None = CACHE_DIR,
                  log=print) -> tuple[list[str], np.ndarray]:
    """Trả (danh sách tên tool, ma trận vector) theo đúng thứ tự của catalog."""
    names = list(catalog)
    texts = [tool_text(catalog[n]) for n in names]
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"{cache_key(embedder.model, texts)}.npz"
        if path.exists():
            data = np.load(path, allow_pickle=False)
            if list(data["names"]) == names:
                log(f"[catalog] Dùng cache embedding {path.name} ({len(names)} tool)")
                return names, data["vectors"].astype(np.float32)
    log(f"[catalog] Embed {len(names)} mô tả tool bằng {embedder.model} ...")
    vectors = embedder.embed(texts, kind="document")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, names=np.array(names), vectors=vectors)
    return names, vectors
