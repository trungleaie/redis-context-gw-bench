"""Lịch sử: bảng các lần chạy trong results/ và so sánh hai lần chạy."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import state  # noqa: E402

st.set_page_config(page_title="Lịch sử", page_icon="🗂", layout="wide")
st.title("🗂 Lịch sử các lần chạy")

loaded = state.load_all()
if not loaded:
    st.info("Chưa có file kết quả nào trong `results/`.")
    st.stop()


def row(x: state.Loaded) -> dict:
    if x.doc is None:
        return {"file": x.path.stem, "lỗi": x.error}
    d = x.doc
    c, s = d["config"], d.get("summary", {})
    A, B = s.get("direct", {}), s.get("search", {})

    def acc(m):
        return f"{m['correct']}/{m['graded']}" if m and m.get("graded") else ("-" if not m else "chưa chấm")
    return {
        "file": x.path.stem, "thời điểm": d.get("created_at"), "model": c["model"], "num_ctx": c["num_ctx"],
        "top_k": c["top_k"], "store": d.get("environment", {}).get("store_actual") or c["store"],
        "catalog": d["tool_sets"]["catalog"]["tool_count"], "số câu": len({r["question"] for r in d["runs"]}),
        "token A": A.get("prompt_tokens_estimated"), "token B": B.get("prompt_tokens_estimated"),
        "đúng A": acc(A), "đúng B": acc(B), "lỗi": "",
    }


df = pd.DataFrame([row(x) for x in loaded])
st.dataframe(df, hide_index=True, width="stretch")

bad = [x for x in loaded if x.doc is None]
for x in bad:
    st.warning(f"{x.path.name}: {x.error}")

good = [x for x in loaded if x.doc is not None]
if len(good) < 2:
    st.caption("Cần ít nhất 2 file kết quả đọc được để so sánh.")
    st.stop()

st.subheader("So sánh hai lần chạy")
labels = [state.short_label(x) for x in good]
c1, c2 = st.columns(2)
i1 = c1.selectbox("Lần chạy 1", range(len(good)), index=min(1, len(good) - 1), format_func=lambda i: labels[i])
i2 = c2.selectbox("Lần chạy 2", range(len(good)), index=0, format_func=lambda i: labels[i])
d1, d2 = good[i1].doc, good[i2].doc

cfg_rows = [{"tham số": k, "lần 1": d1["config"].get(k), "lần 2": d2["config"].get(k)}
            for k in sorted(set(d1["config"]) | set(d2["config"])) if d1["config"].get(k) != d2["config"].get(k)]
st.markdown("**Cấu hình khác nhau**")
if cfg_rows:
    st.dataframe(pd.DataFrame(cfg_rows).astype(str), hide_index=True, width="stretch")
else:
    st.caption("Cấu hình giống hệt nhau.")
q1 = {r["question_id"] or r["question"] for r in d1["runs"]}
q2 = {r["question_id"] or r["question"] for r in d2["runs"]}
if q1 != q2:
    st.caption(f"⚠ Bộ câu hỏi khác nhau: lần 1 {sorted(q1)} · lần 2 {sorted(q2)} — so sánh tổng chỉ mang tính tham khảo.")

st.markdown("**Chỉ số thay đổi**")
metric_names = {"prompt_tokens_estimated": "Input token (ước tính)", "prompt_tokens_reported": "Input token (Ollama)",
                "prompt_tokens_incremental": "Token mới nếu có prefix cache", "llm_calls": "Số lượt gọi model",
                "output_tokens": "Output token", "latency_ms_median_total": "Thời gian (ms, trung vị)",
                "correct": "Số câu đúng", "search_count": "Số lần search"}
rows = []
for mode in ("direct", "search"):
    s1, s2 = d1.get("summary", {}).get(mode), d2.get("summary", {}).get(mode)
    if not s1 and not s2:
        continue
    for k, label in metric_names.items():
        v1, v2 = (s1 or {}).get(k), (s2 or {}).get(k)
        if v1 is None and v2 is None:
            continue
        delta = (v2 - v1) if isinstance(v1, (int, float)) and isinstance(v2, (int, float)) else None
        pct = f"{delta / v1 * 100:+.0f}%" if delta is not None and v1 else ""
        rows.append({"chế độ": mode, "chỉ số": label, "lần 1": v1, "lần 2": v2,
                     "chênh": delta, "%": pct})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
