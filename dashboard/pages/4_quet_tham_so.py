"""Quét tham số: kích thước catalog (chỉ đếm token) và top_k (có gọi model, cần xác nhận)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent.runner import get_context, run_question  # noqa: E402
from dashboard import charts, state  # noqa: E402
from questions import DEFAULT_QUESTION, QUESTIONS, QUESTIONS_BY_ID  # noqa: E402

st.set_page_config(page_title="Quét tham số", page_icon="📈", layout="wide")
st.title("📈 Quét tham số")
base = state.default_config()

# ---------------- Quét kích thước catalog: không gọi model chat ----------------
st.subheader("Kích thước catalog (chỉ đếm token, không gọi model)")
c1, c2 = st.columns([3, 1])
num_ctx = c2.number_input("num_ctx để so", value=base.num_ctx, step=4096)
q_scale = c1.selectbox("Câu hỏi dùng để đếm", [q.id for q in QUESTIONS], index=0)
scales = [90, 150, 300, 600]


@st.cache_data(show_spinner="Đang đếm token...")
def scale_rows(question_text: str) -> list[dict]:
    rows = []
    for s in scales:
        a, b = state.first_call_tokens(s, question_text)
        rows.append({"scale": s, "direct": a, "search": b})
    return rows


rows = scale_rows(QUESTIONS_BY_ID[q_scale].text)
st.plotly_chart(charts.scale_sweep(rows, int(num_ctx)), width="stretch")
df = pd.DataFrame(rows).rename(columns={"scale": "số tool", "direct": "token lượt đầu A", "search": "token lượt đầu B"})
df["A vừa num_ctx (×1.25)?"] = ["✅" if r["direct"] * 1.25 <= num_ctx else "⚠" for r in rows]
st.dataframe(df, hide_index=True)
st.caption("Chế độ B gần như không đổi theo kích thước catalog vì chỉ gửi 2 tool gateway; kết quả search mới vào "
           "prompt ở các lượt sau.")

# ---------------- Quét top_k: có gọi model ----------------
st.subheader("top_k của chế độ B (có gọi model chat)")
status = state.ollama_status()
if not status.ok:
    st.error(f"Phần này cần Ollama. {status.error}")
    st.stop()
missing = [m for m in (base.model, base.embed_model) if not state.has_model(status, m)]
if missing:
    st.error(f"Thiếu model: {missing}. Chạy `ollama pull <tên model>` trước.")
    st.stop()

topks = st.multiselect("Các giá trị top_k", [1, 3, 5, 7, 10], default=[3, 5, 10])
qs = st.multiselect("Câu hỏi", [q.id for q in QUESTIONS], default=[DEFAULT_QUESTION.id])
n_runs = len(topks) * len(qs)
st.info(f"Sẽ chạy **{n_runs} lượt** chế độ B (model `{base.model}`). Mỗi lượt mất từ vài giây đến khoảng một phút.")
confirm = st.checkbox(f"Tôi xác nhận chạy {n_runs} lượt")
if st.button("Bắt đầu quét top_k", disabled=not (confirm and n_runs), type="primary"):
    results = []
    prog = st.progress(0.0)
    done = 0
    for k in sorted(topks):
        cfg = base.with_(top_k=k)
        ctx = get_context(cfg)
        if ctx.calibration is None:
            ctx.ensure_store()
            ctx.prepare()
        runs = []
        for qid in qs:
            runs.append(run_question(QUESTIONS_BY_ID[qid], "search", cfg, ctx=ctx))
            done += 1
            prog.progress(done / n_runs, text=f"top_k={k} · {qid}")
        path = state.save_runs(ctx, runs)
        graded = [r for r in runs if r.correct is not None]
        results.append({"top_k": k, "tokens": sum(r.metrics["prompt_tokens_estimated"] for r in runs),
                        "accuracy": (sum(r.correct for r in graded) / len(graded)) if graded else 0.0,
                        "searches": sum(r.search["search_count"] for r in runs), "file": path.name})
    st.session_state["topk_results"] = results

if st.session_state.get("topk_results"):
    res = st.session_state["topk_results"]
    st.plotly_chart(charts.topk_sweep(res), width="stretch")
    st.dataframe(pd.DataFrame(res).rename(columns={"tokens": "tổng input token (ước tính)", "accuracy": "tỷ lệ đúng",
                                                   "searches": "số lần search", "file": "file kết quả"}),
                 hide_index=True)
