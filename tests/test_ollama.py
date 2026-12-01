"""Test cần Ollama (và Redis cho test so sánh store). Tự skip khi chưa sẵn sàng."""

import os

import pytest

from backend.tools import TOOLS
from catalog.indexer import OllamaEmbedder
from catalog.store import MemoryStore, RedisStore

EMBED = os.environ.get("LAB_EMBED_MODEL", "bge-m3")
REDIS_URL = os.environ.get("LAB_REDIS_URL", "redis://localhost:6379")


@pytest.fixture(scope="module")
def memory_store():
    store = MemoryStore(OllamaEmbedder(EMBED), log=lambda *_: None)
    store.index(TOOLS)
    return store


@pytest.mark.ollama
@pytest.mark.parametrize("query", ["unpaid invoice", "hóa đơn chưa thanh toán"])
def test_invoice_queries_hit_billing(memory_store, query):
    top = memory_store.search_scored(query, 5)
    domains = [TOOLS[n].domain for n, _ in top]
    assert domains[0] == "billing", top
    assert domains.count("billing") >= 4, top


@pytest.mark.ollama
def test_embedding_dimension_comes_from_model(memory_store):
    assert memory_store.vectors.shape == (90, memory_store.embedder.dim)


@pytest.mark.ollama
@pytest.mark.redis
def test_memory_and_redis_same_order(memory_store):
    rstore = RedisStore(memory_store.embedder, REDIS_URL, log=lambda *_: None)
    rstore.index(TOOLS)
    for q in ["latest invoice of a customer", "open urgent tickets for a customer", "khách hàng sắp rời bỏ",
              "pipeline stage of a deal", "refund a payment"]:
        vec = memory_store.embed_query(q)
        m = [n for n, _ in memory_store.search_vector(vec, 5)]
        r = [n for n, _ in rstore.search_vector(vec, 5)]
        assert m == r, (q, m, r)
