"""Trace A/B: đặt hai chế độ cạnh nhau cho cùng một câu hỏi, dựng lại hoàn toàn từ file kết quả."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent.runner import runs_from_doc  # noqa: E402
from dashboard import charts, state  # noqa: E402
from run_benchmark import comparison_rows, question_pairs  # noqa: E402

st.set_page_config(page_title="Trace A/B", page_icon="🔎", layout="wide")
st.title("🔎 Trace A/B")

files = state.list_result_files()
if not files:
    st.info("Chưa có file kết quả nào trong `results/`. Chạy `python run_benchmark.py` trước.")
    st.stop()

loaded = [state.load(p) for p in files]
labels = [state.short_label(x) for x in loaded]
default = 0
sel = st.session_state.get(state.KEY_SELECTED)
if sel:
    for i, x in enumerate(loaded):
        if str(x.path) == str(sel):
            default = i
idx = st.selectbox("File kết quả", range(len(loaded)), index=default, format_func=lambda i: labels[i])
cur = loaded[idx]
st.session_state[state.KEY_SELECTED] = str(cur.path)
if cur.doc is None:
    st.error(cur.error)
    st.stop()

doc = cur.doc
cfg = doc["config"]
env = doc.get("environment", {})
st.caption(f"model `{cfg['model']}` · embed `{cfg['embed_model']}` · num_ctx {cfg['num_ctx']:,} · top_k {cfg['top_k']} · "
           f"store {env.get('store_actual') or cfg['store']} · catalog {doc['tool_sets']['catalog']['tool_count']} tool · "
           f"Ollama {env.get('ollama_version') or '?'}")

runs = runs_from_doc(doc)
pairs = question_pairs(runs)
q_labels = [f"{qid or 'tự nhập'} — {qtext[:100]}" for qid, qtext, *_ in pairs]
qi = st.selectbox("Câu hỏi", range(len(pairs)), format_func=lambda i: q_labels[i])
qid, qtext, a, b, lat_a, lat_b = pairs[qi]
st.markdown(f"**Câu hỏi:** {qtext}")

# ---------------- Bảng tổng kết (cùng hàm với dòng lệnh) ----------------
rows = comparison_rows(a, b, lat_a, lat_b)
st.dataframe(pd.DataFrame(rows, columns=["Chỉ số", "Direct (A)", "Search (B)", "Chênh"]), hide_index=True,
             width="stretch")

run_dicts = {r.mode: r.to_dict() for r in (a, b) if r is not None}
tool_sets = doc["tool_sets"]


def card_title(ev: dict) -> str:
    t = ev["type"]
    s = f"{ev['t_ms'] / 1000:.1f}s"
    if t == "llm_call":
        st_ = ev["stats"]
        nxt = "→ gọi tool" if ev["tool_calls"] else "→ trả lời"
        return (f"🧠 Gọi model #{ev['step']} · vào ≈{st_['prompt_tokens_estimated']:,} (Ollama "
                f"{st_['prompt_tokens_reported']}) · ra {st_['output_tokens']} · {st_['latency_ms'] / 1000:.1f}s {nxt}")
    if t == "tool_call":
        if ev["name"] == "search_tools":
            return f"🔍 search_tools · “{(ev['arguments'] or {}).get('query', '') if isinstance(ev['arguments'], dict) else ev['arguments']}”"
        if ev["name"] == "run_tool":
            target = ev["arguments"].get("name") if isinstance(ev["arguments"], dict) else "?"
            return f"▶ run_tool → {target}"
        return f"🛠 Tool thật · {ev['name']}"
    if t == "tool_result":
        if ev.get("kind") == "search_tools":
            return f"   ↳ tìm được {len(ev.get('found', []))} tool · {s}"
        err = isinstance(ev["result"], dict) and "error" in ev["result"]
        return f"   ↳ {'⚠ lỗi' if err else 'kết quả'} · {ev['duration_ms']} ms"
    if t == "final_answer":
        return "✅ Trả lời cuối"
    return f"⚠ {ev.get('message', '')[:90]}"


def render_timeline(run: dict) -> None:
    for ev in run["events"]:
        with st.expander(card_title(ev), expanded=False):
            if ev["type"] == "llm_call":
                ts = tool_sets[ev["tools_ref"]]
                st.caption(f"Tool gửi kèm: `{ev['tools_ref']}` — {ts['tool_count']} tool, "
                           f"{ts['tools_bytes'] / 1024:.1f} KB (định nghĩa lưu một lần ở đầu file kết quả)")
                st.json({"stats": ev["stats"], "content": ev["content"], "tool_calls": ev["tool_calls"]},
                        expanded=False)
            elif ev["type"] == "tool_call":
                st.json(ev["arguments"])
            elif ev["type"] == "tool_result":
                if ev.get("kind") == "search_tools":
                    st.dataframe(pd.DataFrame({"tool": ev.get("found", []), "cosine": ev.get("scores", [])}),
                                 hide_index=True)
                st.json(ev["result"], expanded=False)
            elif ev["type"] == "final_answer":
                st.markdown(ev["content"])
            else:
                st.warning(ev.get("message"))


st.subheader("Dòng thời gian từng bước")
cols = st.columns(2)
for col, mode in zip(cols, ("direct", "search")):
    with col:
        st.markdown(f"#### {charts.MODE_LABELS[mode]}")
        if mode in run_dicts:
            render_timeline(run_dicts[mode])
        else:
            st.caption("Lần chạy này không có chế độ này.")

# ---------------- Thành phần prompt ----------------
st.subheader("Thành phần prompt mỗi lượt gọi")
y_max = max((e["stats"]["prompt_tokens_estimated"] for r in run_dicts.values() for e in charts.llm_calls(r)),
            default=0)
cols = st.columns(2)
for col, mode in zip(cols, ("direct", "search")):
    if mode in run_dicts:
        col.plotly_chart(charts.breakdown_bar(run_dicts[mode], y_max), width="stretch")

# ---------------- Token cộng dồn ----------------
st.subheader("Token cộng dồn qua các lượt")
st.plotly_chart(charts.cumulative_line(list(run_dicts.values())), width="stretch")

# ---------------- Câu trả lời cuối ----------------
st.subheader("Câu trả lời cuối và kết quả chấm")
cols = st.columns(2)
for col, r in zip(cols, (a, b)):
    with col:
        if r is None:
            continue
        mark = "chưa chấm" if r.correct is None else ("✅ đúng" if r.correct else "❌ sai")
        st.markdown(f"**{charts.MODE_LABELS[r.mode]}** — {mark}")
        if r.fail_reasons and r.correct is not None:
            st.caption("Lý do: " + "; ".join(r.fail_reasons))
        st.markdown(r.answer or "_(trống)_")
        if r.search:
            st.caption(f"Search {r.search['search_count']} lần · sửa tham số {r.search['argument_repairs']} · "
                       f"query: {json.dumps([s['query'] for s in r.search['searches']], ensure_ascii=False)}")
        st.caption(f"Tool đã gọi: {r.called_tools} · tool mong đợi: {r.expected_tools}")
