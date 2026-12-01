"""Phòng thí nghiệm search: chỉ cần model embedding, không cần model chat."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from backend.tools import build_catalog  # noqa: E402
from catalog.indexer import OllamaEmbedder  # noqa: E402
from catalog.store import MemoryStore, public_definition  # noqa: E402
from config import TOP_K_MAX  # noqa: E402
from dashboard import charts, state  # noqa: E402
from questions import RETRIEVAL_LABELS, recall_at_k  # noqa: E402

st.set_page_config(page_title="Phòng thí nghiệm search", page_icon="🧪", layout="wide")
st.title("🧪 Phòng thí nghiệm search")
st.caption("Thử bước `search_tools` riêng lẻ: query nào tìm ra tool nào, và catalog nằm ra sao trong không gian embedding.")

cfg = state.default_config()
with st.sidebar:
    embed_model = st.text_input("Model embedding", value=cfg.embed_model)
    scale = st.select_slider("Kích thước catalog (scale)", options=[90, 150, 300, 600], value=90)

status = state.ollama_status()
if not status.ok:
    st.error(f"Trang này cần Ollama để embed query. {status.error}")
    st.stop()
if not state.has_model(status, embed_model):
    st.error(f"Chưa có model embedding `{embed_model}`. Chạy: `ollama pull {embed_model}`")
    st.stop()


@st.cache_resource(show_spinner="Đang embed catalog (lần đầu, sau đó dùng cache)...")
def get_store(model: str, scale: int) -> MemoryStore:
    store = MemoryStore(OllamaEmbedder(model), log=lambda *_: None)
    store.index(build_catalog(scale))
    return store


try:
    store = get_store(embed_model, scale)
except Exception as exc:
    st.error(f"Không embed được catalog bằng `{embed_model}`: {type(exc).__name__}: {exc}")
    st.stop()

# ---------------- Thử query ----------------
c1, c2 = st.columns([4, 1])
query = c1.text_input("Query (tiếng Anh hoặc tiếng Việt)", value="get the latest invoice of a customer")
top_k = c2.slider("top_k", 1, TOP_K_MAX, cfg.top_k)

qvec = store.embed_query(query) if query.strip() else None
scored = store.search_vector(qvec, top_k) if qvec is not None else []
for rank, (name, score) in enumerate(scored, start=1):
    spec = store.catalog[name]
    color = charts.domain_color(spec.domain)
    with st.expander(f"{rank}. {name} — cosine {score:.3f} · {spec.domain}"):
        st.markdown(f"<span style='color:{color};font-weight:600'>■ {spec.domain}</span>", unsafe_allow_html=True)
        st.json(public_definition(spec), expanded=True)

# ---------------- Bản đồ catalog ----------------
st.subheader("Bản đồ catalog")
coords, q_xy = charts.pca_2d(store.vectors, qvec[None, :] if qvec is not None else None)
domains = [store.catalog[n].domain for n in store.names]
st.plotly_chart(charts.catalog_map(store.names, domains, coords, q_xy[0] if q_xy is not None else None,
                                   [n for n, _ in scored], query), width="stretch")
st.caption("PCA chỉ giữ 2 chiều của vector nhiều chiều, nên khoảng cách trên hình chỉ gần đúng với cosine thật.")

# ---------------- Recall@k ----------------
st.subheader(f"Recall@k trên {len(RETRIEVAL_LABELS)} nhãn retrieval")


def search_fn(q, k):
    return [n for n, _ in store.search_scored(q, k)]


results = {k: recall_at_k(search_fn, k) for k in (1, 3, 5, 10)}
st.dataframe(pd.DataFrame([{"k": k, "recall": round(r, 3)} for k, (r, _) in results.items()]), hide_index=True)
k_sel = st.radio("Xem query bị trượt ở k =", [1, 3, 5, 10], index=2, horizontal=True)
misses = [r for r in results[k_sel][1] if not r["hit"]]
if misses:
    st.dataframe(pd.DataFrame([{"query": m["query"], "tool mong đợi": m["expected"],
                                "đứng thứ": m["rank"] or "> 10", "top": ", ".join(m["top"])} for m in misses]),
                 hide_index=True, width="stretch")
else:
    st.success(f"Không có query nào bị trượt ở k = {k_sel}.")
