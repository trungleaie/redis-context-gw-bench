"""Trang chủ dashboard. Chạy: streamlit run dashboard/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from dashboard import state  # noqa: E402

st.set_page_config(page_title="Context Gateway Bench", page_icon="🧰", layout="wide")

st.title("🧰 Context Gateway Bench — dashboard")
st.caption("Quan sát và điều khiển bài benchmark Direct (nạp cả catalog) vs Search (search_tools + run_tool). "
           "Mọi số liệu đến từ `agent/runner.py` và thư mục `results/`, giống hệt dòng lệnh.")

c1, c2, c3 = st.columns(3)
files = state.list_result_files()
c1.metric("File kết quả", len(files))
oll = state.ollama_status()
c2.metric("Ollama", "đang chạy" if oll.ok else "không kết nối", help=oll.error)
cfg = state.default_config()
r_ok, r_why = state.redis_status(cfg.redis_url)
c3.metric("Redis", "healthy" if r_ok else "không có", help=None if r_ok else r_why)

if not oll.ok or not (state.has_model(oll, cfg.model) and state.has_model(oll, cfg.embed_model)):
    st.warning("Môi trường chưa sẵn sàng (Ollama hoặc model). Mở trang **Thiết lập** để sửa bằng nút bấm.")
    st.page_link("pages/0_thiet_lap.py", label="⚙ Mở trang Thiết lập", icon="⚙")

st.subheader("Các trang")
pages = [
    ("pages/0_thiet_lap.py", "⚙ Thiết lập", "Bật Ollama, tải model, bật/tắt Redis, chạy test, dọn dẹp: tất cả bằng "
                                           "nút bấm, không cần gõ lệnh."),
    ("pages/2_trace_ab.py", "🔎 Trace A/B", "Mỗi chế độ đã làm gì từng bước, prompt mỗi lượt gồm những gì, "
                                           "token cộng dồn ra sao? (không cần Ollama)"),
    ("pages/5_lich_su.py", "🗂 Lịch sử", "Các lần chạy trước, và hai lần chạy khác nhau ở cấu hình / chỉ số nào? "
                                        "(không cần Ollama)"),
    ("pages/3_phong_thi_nghiem_search.py", "🧪 Phòng thí nghiệm search", "Một query tìm ra tool nào, catalog trông "
                                                                         "ra sao trong không gian embedding, recall@k? "
                                                                         "(cần model embedding)"),
    ("pages/1_chay_thu.py", "▶ Chạy thử", "Chạy một câu, cả 8 câu hoặc câu tự nhập, lặp N lần, với tham số tùy chọn; xem từng bước ngay khi xảy ra. "
                                         "(cần Ollama)"),
    ("pages/4_quet_tham_so.py", "📈 Quét tham số", "Catalog phình ra thì chế độ A tốn bao nhiêu? top_k ảnh hưởng "
                                                  "token và độ đúng của B thế nào?"),
]
for path, label, desc in pages:
    st.page_link(path, label=label)
    st.caption(desc)

if not files:
    st.info("Chưa có kết quả nào trong `results/`. Hãy chạy `python run_benchmark.py` hoặc dùng trang **Chạy thử**.")
