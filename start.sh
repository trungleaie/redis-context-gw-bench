#!/usr/bin/env bash
# Khởi động dashboard bằng một lệnh: ./start.sh
# Tự tạo .venv (Python 3.12), cài thư viện (chỉ cài lại khi requirements đổi), tải encoding tiktoken,
# rồi mở dashboard. Mọi bước còn lại (Ollama, model, Redis, test, dọn dẹp) làm trên trang "Thiết lập".
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3.12}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "❌ Không tìm thấy $PY. Cài Python 3.12 (macOS: brew install python@3.12) rồi chạy lại." >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "▶ Tạo môi trường .venv bằng $PY ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

STAMP=".venv/.requirements.sha"
CURRENT="$(cat requirements.txt requirements-dashboard.txt | shasum | cut -d' ' -f1)"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$CURRENT" ]; then
  echo "▶ Cài thư viện (lần đầu mất vài phút) ..."
  python -m pip install -q --upgrade pip
  python -m pip install -q -r requirements.txt -r requirements-dashboard.txt
  echo "$CURRENT" > "$STAMP"
fi

python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
  || echo "⚠ Chưa tải được encoding tiktoken (cần mạng lần đầu). Có thể thử lại ở trang Thiết lập."

echo "▶ Mở dashboard tại http://127.0.0.1:8501 (Ctrl+C để dừng)"
exec streamlit run dashboard/app.py "$@"
