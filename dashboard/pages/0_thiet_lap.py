"""Thiết lập: chuẩn bị và dọn dẹp môi trường bằng nút bấm, không cần gõ lệnh."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import setup_ops as ops  # noqa: E402
from dashboard import state  # noqa: E402

st.set_page_config(page_title="Thiết lập", page_icon="⚙", layout="wide")
st.title("⚙ Thiết lập môi trường")
st.caption("Mỗi bước có trạng thái và nút bấm. Làm từ trên xuống; bước đã ✅ thì bỏ qua.")

cfg = state.default_config()
offline = state.ollama_status()  # tôn trọng LAB_FORCE_OFFLINE khi test


def show(result: ops.CmdResult, success_msg: str | None = None) -> None:
    if result.ok:
        st.success(success_msg or result.output or "Xong.")
    else:
        st.error(result.output or "Thất bại.")


# ---------------- Tổng quan ----------------
py = ops.python_info()
tk_ok, tk_msg = ops.tiktoken_ready()
oll_ok = offline.ok
models = offline.models
need = [cfg.model, cfg.embed_model]
models_ok = oll_ok and all(state.has_model(offline, m) for m in need)
docker_ok = ops.docker_daemon_ok()
redis_ok, redis_why = state.redis_status(cfg.redis_url)

st.subheader("Tổng quan")
overview = [
    ("Python ≥ 3.12 trong venv", py["ok"] and py["in_venv"], f"{py['version']} · {py['executable']}"),
    ("tiktoken đã có encoding", tk_ok, tk_msg),
    ("Ollama đang chạy", oll_ok, offline.error or "ok"),
    (f"Đã có model {cfg.model} và {cfg.embed_model}", models_ok, ", ".join(models) or "-"),
    ("Docker đang chạy (chỉ cần cho Redis)", docker_ok, "" if docker_ok else "tùy chọn"),
    ("Redis healthy (tùy chọn, không có thì dùng memory)", redis_ok, "" if redis_ok else redis_why),
]
for label, ok, detail in overview:
    st.markdown(f"{'✅' if ok else ('⚪' if 'tùy chọn' in label or 'chỉ cần' in label else '❌')} **{label}** "
                f"<span style='color:gray'>— {detail}</span>", unsafe_allow_html=True)
if py["ok"] and tk_ok and models_ok:
    st.success("Đã đủ điều kiện để chạy benchmark.")
    state.page_link("pages/1_chay_thu.py", "→ Sang trang Chạy thử", "▶")

# ---------------- 1. Python ----------------
st.divider()
st.subheader("1. Python và thư viện")
if not py["in_venv"]:
    st.warning("Dashboard không chạy trong venv. Hãy khởi động bằng `./start.sh` để mọi thứ nằm trong `.venv`.")
with st.expander("Phiên bản các gói đã cài"):
    st.dataframe(pd.DataFrame(ops.package_versions()), hide_index=True, width="stretch")
if not tk_ok and st.button("Tải encoding tiktoken (cần mạng một lần)"):
    ok, msg = ops.tiktoken_ready()
    (st.success if ok else st.error)(msg)

# ---------------- 2. Ollama ----------------
st.divider()
st.subheader("2. Ollama")
if oll_ok:
    st.success("Ollama đang chạy.")
else:
    st.error(offline.error)
    if not ops.ollama_binary() and not ops.ollama_app_installed():
        st.markdown("Chưa cài Ollama: tải tại [ollama.com/download](https://ollama.com/download), cài xong quay lại "
                    "bấm nút bên dưới.")
    if st.button("Bật Ollama", type="primary"):
        with st.spinner("Đang bật Ollama..."):
            show(ops.start_ollama())
        st.rerun()

# ---------------- 3. Model ----------------
st.divider()
st.subheader("3. Model")
if not oll_ok:
    st.info("Cần bật Ollama trước.")
else:
    rows = []
    for name, role, size in ops.SUGGESTED_MODELS:
        rows.append({"model": name, "vai trò": role, "dung lượng": size,
                     "trạng thái": "✅ đã có" if state.has_model(offline, name) else "chưa tải"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    missing = [n for n, *_ in ops.SUGGESTED_MODELS if not state.has_model(offline, n)]
    defaults = [m for m in need if m in missing]
    c1, c2 = st.columns([3, 2])
    to_pull = c1.multiselect("Chọn model để tải", missing, default=defaults)
    custom = c2.text_input("Hoặc nhập tên model khác (ví dụ llama3.1:8b)")
    if custom.strip():
        if ops.valid_model_name(custom.strip()):
            to_pull = to_pull + [custom.strip()]
        else:
            c2.error("Tên model không hợp lệ.")
    st.caption("Giữ trang này mở trong lúc tải; chuyển trang có thể làm ngắt việc tải (bấm lại để tải tiếp phần còn lại).")
    if st.button(f"Tải {len(to_pull)} model", disabled=not to_pull, type="primary"):
        for name in to_pull:
            st.markdown(f"**{name}**")
            bar = st.progress(0.0, text="bắt đầu...")
            try:
                for p in ops.pull_model(name):
                    frac = p["completed"] / p["total"] if p["total"] else 0.0
                    gb = f" · {p['completed'] / 1e9:.2f}/{p['total'] / 1e9:.2f} GB" if p["total"] else ""
                    bar.progress(min(1.0, frac), text=f"{p['status']}{gb}")
                bar.progress(1.0, text="xong ✅")
            except Exception as exc:
                st.error(f"Tải {name} thất bại: {type(exc).__name__}: {exc}")
        st.rerun()

    loaded = ops.loaded_models()
    st.markdown("**Model đang nằm trong RAM**")
    if loaded:
        for m in loaded:
            c1, c2 = st.columns([4, 1])
            c1.write(f"`{m['model']}` · {m['size_gb']} GB (VRAM {m['vram_gb']} GB)")
            if c2.button("Giải phóng RAM", key=f"unload-{m['model']}"):
                show(ops.unload_model(m["model"]))
                st.rerun()
    else:
        st.caption("Không có model nào đang được nạp.")

# ---------------- 4. Redis ----------------
st.divider()
st.subheader("4. Redis (tùy chọn)")
st.caption("Không có Redis thì chế độ B dùng vector store trong RAM. Redis chạy bằng Docker Compose, chỉ mở cổng "
           "127.0.0.1:6379.")
c1, c2, c3 = st.columns(3)
if not docker_ok:
    c1.warning("Docker chưa chạy.")
    if c1.button("Bật Docker Desktop"):
        with st.spinner("Đang bật Docker Desktop (có thể mất 1 phút)..."):
            show(ops.start_docker_desktop())
        st.rerun()
if redis_ok:
    c2.success("Redis healthy")
if c2.button("Bật Redis", disabled=not docker_ok or redis_ok, type="primary"):
    with st.spinner("docker compose up -d --wait ..."):
        show(ops.redis_up(), "Redis đã bật và healthy.")
    st.rerun()
if c3.button("Tắt Redis", disabled=not docker_ok):
    with st.spinner("docker compose down ..."):
        show(ops.redis_down(), "Đã tắt và xóa container Redis.")
    st.rerun()
if docker_ok:
    with st.expander("Trạng thái container"):
        st.code(ops.compose("ps").output or "(không có container)")

# ---------------- 5. Kiểm thử ----------------
st.divider()
st.subheader("5. Kiểm thử (pytest)")
st.caption("Test cần Ollama/Redis tự bỏ qua nếu chưa sẵn sàng. Mất khoảng 10–30 giây.")
if st.button("Chạy toàn bộ test"):
    with st.spinner("Đang chạy pytest..."):
        r = ops.run_pytest()
    (st.success if r.ok else st.error)("Tất cả test pass." if r.ok else "Có test lỗi, xem chi tiết bên dưới.")
    st.code(r.output[-6000:] or "(không có output)")

# ---------------- 6. Dọn dẹp ----------------
st.divider()
st.subheader("6. Dọn dẹp")
c1, c2, c3 = st.columns(3)
if c1.button("Dọn dẹp khi xong việc", help="Tắt Redis và giải phóng mọi model khỏi RAM"):
    msgs = []
    if docker_ok:
        msgs.append(("Redis", ops.redis_down()))
    for m in ops.loaded_models():
        msgs.append((m["model"], ops.unload_model(m["model"])))
    for name, r in msgs:
        (st.success if r.ok else st.error)(f"{name}: {r.output[:200] or 'xong'}")
    if not msgs:
        st.info("Không có gì cần dọn.")
n_cache = len(ops.embedding_cache_files())
if c2.button(f"Xóa cache embedding ({n_cache} file)", disabled=not n_cache):
    st.success(f"Đã xóa {ops.clear_embedding_cache()} file; lần chạy sau sẽ embed lại.")
n_res = len(state.list_result_files())
confirm = c3.checkbox(f"Xác nhận xóa {n_res} file kết quả")
if c3.button("Xóa toàn bộ kết quả", disabled=not (confirm and n_res)):
    st.success(f"Đã xóa {ops.clear_results(state.results_dir())} file trong results/.")
