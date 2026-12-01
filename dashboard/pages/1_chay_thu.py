"""Chạy thử: chọn tham số và bộ câu hỏi, kiểm tra trước, chạy A/B và xem từng bước ngay khi event về.

Thay được mọi lệnh của run_benchmark.py: một câu, cả 8 câu (--all), câu tự nhập (--ask), lặp N lần (--repeat).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from agent.llm import ModelError  # noqa: E402
from agent.runner import check_repeat_consistency, get_context, run_question, summarize_runs  # noqa: E402
from config import TOP_K_MAX, Config  # noqa: E402
from dashboard import charts, state  # noqa: E402
from metrics.tokens import dumps  # noqa: E402
from questions import QUESTIONS, QUESTIONS_BY_ID  # noqa: E402
from run_benchmark import comparison_rows, question_pairs, summary_rows  # noqa: E402
import pandas as pd  # noqa: E402

st.set_page_config(page_title="Chạy thử", page_icon="▶", layout="wide")
st.title("▶ Chạy thử")

base = state.default_config()
status = state.ollama_status()
st.session_state.setdefault(state.KEY_RUNNING, False)

# ---------------- Thanh bên: tham số ----------------
with st.sidebar:
    st.header("Tham số")
    chat_models = [m for m in status.models if "embed" not in m and not m.startswith("bge")] or [base.model]
    model = st.selectbox("Model chat", chat_models,
                         index=chat_models.index(base.model) if base.model in chat_models else 0)
    num_ctx = st.select_slider("num_ctx", options=[8192, 16384, 32768, 49152, 65536, 98304, 131072],
                               value=base.num_ctx if base.num_ctx in (8192, 16384, 32768, 49152, 65536, 98304, 131072)
                               else 49152)
    top_k = st.slider("top_k", 1, TOP_K_MAX, base.top_k)
    store = st.radio("Vector store", ["memory", "redis"], index=0 if base.store == "memory" else 1, horizontal=True)
    scale = st.select_slider("Kích thước catalog (scale)", options=[90, 150, 300, 600], value=90)
    think = st.toggle("Bật thinking (nếu model hỗ trợ)", value=base.think)
    st.divider()
    st.header("Câu hỏi")
    q_mode = st.radio("Bộ câu hỏi", ["Một câu", "Cả 8 câu", "Chọn nhiều câu", "Tự nhập"], horizontal=True)
    ids = [q.id for q in QUESTIONS]
    fmt = lambda i: f"{i} — {QUESTIONS_BY_ID[i].text[:55]}"  # noqa: E731
    if q_mode == "Một câu":
        picked = [st.selectbox("Câu hỏi", ids, format_func=fmt)]
    elif q_mode == "Cả 8 câu":
        picked = ids
    elif q_mode == "Chọn nhiều câu":
        picked = st.multiselect("Câu hỏi", ids, default=ids[:2], format_func=fmt)
    else:
        picked = []
    custom = st.text_area("Câu hỏi tự nhập (không có luật chấm)", "") if q_mode == "Tự nhập" else ""
    repeat = st.number_input("Lặp mỗi câu (lấy trung vị thời gian)", 1, 5, 1)

questions = [QUESTIONS_BY_ID[i] for i in picked] if q_mode != "Tự nhập" else ([custom.strip()] if custom.strip() else [])
q_text = questions[0].text if questions and not isinstance(questions[0], str) else (questions[0] if questions else "")
config = Config(model=model, embed_model=base.embed_model, num_ctx=num_ctx, top_k=top_k, max_steps=base.max_steps,
                think=think, store=store, redis_url=base.redis_url, scale=scale)

# ---------------- Kiểm tra trước khi chạy ----------------
st.subheader("Kiểm tra trước khi chạy")
checks_ok = True
c1, c2, c3 = st.columns(3)
with c1:
    if status.ok:
        st.success("Ollama đang chạy")
    else:
        st.error(status.error)
        checks_ok = False
with c2:
    if status.ok:
        caps, ctx_len, err = state.model_capabilities(model)
        if err:
            st.error(f"Không đọc được model `{model}`: {err}")
            checks_ok = False
        elif "tools" not in caps:
            st.error(f"`{model}` không có khả năng tools ({caps})")
            checks_ok = False
        else:
            st.success(f"`{model}` có tools · context tối đa {ctx_len:,}" if ctx_len else f"`{model}` có tools")
            if ctx_len and num_ctx > ctx_len:
                st.warning(f"num_ctx {num_ctx:,} > context tối đa {ctx_len:,}")
        if not state.has_model(status, base.embed_model):
            st.error(f"Thiếu model embedding `{base.embed_model}` (cần cho chế độ B): `ollama pull {base.embed_model}`")
            checks_ok = False
    else:
        st.info("Bỏ qua kiểm tra model vì Ollama chưa chạy.")
with c3:
    r_ok, r_why = state.redis_status(config.redis_url)
    if r_ok:
        st.success("Redis healthy")
    elif store == "redis":
        st.warning(f"Redis không sẵn sàng ({r_why}). Chế độ B sẽ tự rơi về `memory`.")
    else:
        st.info("Redis không chạy (không cần với store memory).")

if not checks_ok:
    state.page_link("pages/0_thiet_lap.py", "Thiếu điều kiện? Sang trang Thiết lập để sửa bằng nút bấm", "⚙")

a_tok, b_tok = state.first_call_tokens(scale, q_text or "?")
ratio = a_tok * 1.25 / num_ctx
st.markdown(f"**Token ước tính lượt đầu của chế độ A:** {a_tok:,} × 1.25 = {int(a_tok * 1.25):,} / num_ctx {num_ctx:,} "
            f"({ratio:.0%}) · chế độ B: {b_tok:,}")
st.progress(min(1.0, ratio))
if ratio > 1:
    st.warning("Chế độ A có thể vượt num_ctx: Ollama có thể cắt prompt và model trả lời sai. Đây cũng là một thử "
               "nghiệm hợp lệ.")

# ---------------- Nút chạy ----------------
running = st.session_state[state.KEY_RUNNING]
pending = st.session_state.pop("pending_modes", None)
if running and pending is None:
    st.warning("Lượt chạy trước đã bị ngắt giữa chừng (trang được tải lại).")
    if st.button("Mở khóa"):
        st.session_state[state.KEY_RUNNING] = False
        st.rerun()


def request(modes):
    st.session_state["pending_modes"] = modes
    st.session_state[state.KEY_RUNNING] = True


n_q = len(questions)
st.caption(f"Sẽ chạy {n_q} câu × {int(repeat)} lần cho mỗi chế độ đã chọn. Lượt đầu của chế độ A có thể mất 1–2 phút.")
disabled = running or not checks_ok or not questions
b1, b2, b3 = st.columns(3)
b1.button("Chạy chế độ A (Direct)", disabled=disabled, on_click=request, args=(["direct"],), width="stretch")
b2.button("Chạy chế độ B (Search)", disabled=disabled, on_click=request, args=(["search"],), width="stretch")
b3.button("Chạy cả hai (A rồi B)", disabled=disabled, on_click=request, args=(["direct", "search"],),
          type="primary", width="stretch")
if q_mode == "Tự nhập":
    st.caption("Câu hỏi tự nhập không có luật chấm: kết quả sẽ hiện **chưa chấm**.")


def render_event(container, ev: dict) -> None:
    t = ev["type"]
    if t == "llm_call":
        s = ev["stats"]
        container.markdown(f"🧠 **Gọi model #{ev['step']}** · vào ≈{s['prompt_tokens_estimated']:,} (Ollama "
                           f"{s['prompt_tokens_reported']}) · ra {s['output_tokens']} · {s['tools_count']} tool "
                           f"({s['tools_bytes'] / 1024:.1f} KB) · {s['latency_ms'] / 1000:.1f}s")
    elif t == "tool_call":
        container.markdown(f"&nbsp;&nbsp;&nbsp;🔧 `{ev['name']}` `{dumps(ev['arguments'])[:200]}`")
    elif t == "tool_result":
        if ev.get("kind") == "search_tools":
            found = ", ".join(f"{n} ({s:.2f})" for n, s in zip(ev.get("found", []), ev.get("scores", [])))
            container.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↳ tìm được: {found}")
        else:
            with container.expander(f"↳ kết quả {ev['name']} ({ev['duration_ms']} ms)"):
                st.json(ev["result"], expanded=False)
    elif t == "final_answer":
        container.success(ev["content"] or "(trống)")
    elif t == "warning":
        container.warning(ev["message"])


# ---------------- Thực thi ----------------
if pending:
    try:
        ctx = get_context(config)
        if ctx.calibration is None:
            with st.spinner("Lượt khởi động + hiệu chỉnh (một lần cho mỗi cấu hình)..."):
                ctx.ensure_client()
                if "search" in pending:
                    ctx.ensure_store()
                ctx.prepare()
        runs = []
        total = len(pending) * len(questions) * int(repeat)
        prog = st.progress(0.0)
        done = 0
        # Chạy HẾT chế độ A rồi mới sang B (giống dòng lệnh) để A tận dụng KV cache.
        for rep_i in range(int(repeat)):
            for mode in pending:
                for q in questions:
                    label = getattr(q, "id", "tự nhập")
                    with st.expander(f"{charts.MODE_LABELS[mode]} · {label} · lần {rep_i + 1}", expanded=total == 1
                                     or done == total - 1):
                        box = st.container()
                        prog.progress(done / total, text=f"Đang chạy {charts.MODE_LABELS[mode]} · {label} "
                                                         f"({done + 1}/{total})")
                        r = run_question(q, mode, config, on_event=lambda ev, box=box: render_event(box, ev),
                                         ctx=ctx, repeat_index=rep_i)
                        mark = "chưa chấm" if r.correct is None else ("✅ đúng" if r.correct else "❌ sai")
                        st.markdown(f"**Kết quả:** {mark} · {r.metrics['llm_calls']} lượt gọi · "
                                    f"{r.metrics['prompt_tokens_estimated']:,} token ước tính")
                        if r.correct is False:
                            st.caption("Lý do: " + "; ".join(r.fail_reasons))
                    runs.append(r)
                    done += 1
        prog.progress(1.0, text="Xong")
        st.session_state["last_runs"] = runs
        path = state.save_runs(ctx, runs)
        st.session_state[state.KEY_SELECTED] = str(path)
        st.session_state["last_saved"] = str(path)
        st.success(f"Đã lưu `{path.name}` vào results/")
    except ModelError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Lỗi khi chạy: {type(exc).__name__}: {exc}")
    finally:
        st.session_state[state.KEY_RUNNING] = False

last_runs = st.session_state.get("last_runs")
if last_runs and not st.session_state[state.KEY_RUNNING]:
    st.subheader("Kết quả lần chạy gần nhất")
    cols_ = ["Chỉ số", "Direct (A)", "Search (B)", "Chênh"]
    pairs = question_pairs(last_runs)
    if len(pairs) > 1:
        st.markdown("**Tổng kết**")
        st.dataframe(pd.DataFrame(summary_rows(summarize_runs(last_runs)), columns=cols_), hide_index=True,
                     width="stretch")
    for qid, qtext, a, b, lat_a, lat_b in pairs:
        with st.expander(f"{qid or 'tự nhập'}: {qtext[:90]}", expanded=len(pairs) == 1):
            st.dataframe(pd.DataFrame(comparison_rows(a, b, lat_a, lat_b), columns=cols_), hide_index=True,
                         width="stretch")
    for note in check_repeat_consistency(last_runs):
        st.warning(note)

if st.session_state.get("last_saved") and not st.session_state[state.KEY_RUNNING]:
    if st.button("Mở kết quả vừa chạy ở trang Trace A/B"):
        st.session_state[state.KEY_SELECTED] = st.session_state["last_saved"]
        st.switch_page("pages/2_trace_ab.py")
