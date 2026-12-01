"""Đọc results/, kiểm tra môi trường (Ollama, Redis), giữ trạng thái phiên.

Dashboard là lớp mỏng: mọi số liệu đến từ agent.runner (run_question, load_results...) và từ
các file trong results/. Không tự chạy agent, không tự đếm token, không tự chấm điểm.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.runner import RESULTS_DIR, UnsupportedSchema, load_results  # noqa: E402
from config import Config  # noqa: E402

# Biến dùng riêng cho dashboard: thư mục kết quả, và giả lập "Ollama tắt" (để test / demo).
ENV_RESULTS_DIR = "LAB_RESULTS_DIR"
ENV_FORCE_OFFLINE = "LAB_FORCE_OFFLINE"

KEY_SELECTED = "selected_result"  # session_state: đường dẫn file kết quả đang xem
KEY_RUNNING = "running"


def results_dir() -> Path:
    return Path(os.environ.get(ENV_RESULTS_DIR) or RESULTS_DIR)


def list_result_files() -> list[Path]:
    d = results_dir()
    if not d.exists():
        return []
    return sorted(d.glob("*.json"), key=lambda p: p.name, reverse=True)


@dataclass
class Loaded:
    path: Path
    doc: dict | None
    error: str | None


def load(path: Path) -> Loaded:
    """Đọc một file kết quả; schema lạ hoặc file hỏng -> trả lỗi dễ đọc, không ném exception."""
    try:
        return Loaded(path, load_results(path), None)
    except UnsupportedSchema as exc:
        return Loaded(path, None, str(exc))
    except Exception as exc:
        return Loaded(path, None, f"Không đọc được file {path.name}: {type(exc).__name__}: {exc}")


def load_all() -> list[Loaded]:
    return [load(p) for p in list_result_files()]


# --------------------------------------------------------------------------------------
# Kiểm tra môi trường
# --------------------------------------------------------------------------------------

@dataclass
class OllamaStatus:
    ok: bool
    models: list[str]
    error: str | None = None


def ollama_status() -> OllamaStatus:
    if os.environ.get(ENV_FORCE_OFFLINE) == "1":
        return OllamaStatus(False, [], "Đang giả lập Ollama tắt (LAB_FORCE_OFFLINE=1).")
    try:
        import ollama

        models = sorted(m.model for m in ollama.Client(timeout=3).list().models)
        return OllamaStatus(True, models)
    except Exception as exc:
        return OllamaStatus(False, [], f"Không kết nối được Ollama ({type(exc).__name__}). "
                                       f"Hãy mở Ollama: `open -a Ollama` hoặc `ollama serve`.")


def has_model(status: OllamaStatus, name: str) -> bool:
    want = name if ":" in name else f"{name}:latest"
    return want in status.models or name in status.models


def model_capabilities(model: str) -> tuple[list[str] | None, int | None, str | None]:
    """(capabilities, context_length, lỗi)."""
    try:
        import ollama

        info = ollama.Client(timeout=5).show(model)
        ctx = next((int(v) for k, v in (info.modelinfo or {}).items() if k.endswith(".context_length")), None)
        return list(info.capabilities or []), ctx, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def redis_status(url: str) -> tuple[bool, str]:
    if os.environ.get(ENV_FORCE_OFFLINE) == "1":
        return False, "giả lập offline"
    from catalog.store import redis_available

    return redis_available(url, timeout=0.5)


def default_config() -> Config:
    try:
        return Config.from_env()
    except ValueError:
        return Config()


def short_label(loaded: Loaded) -> str:
    if loaded.doc is None:
        return f"{loaded.path.stem} (không đọc được)"
    c = loaded.doc["config"]
    n = len({r["question"] for r in loaded.doc["runs"]})
    modes = "+".join(sorted({r["mode"] for r in loaded.doc["runs"]}))
    return f"{loaded.path.stem} · {c['model']} · top_k={c['top_k']} · {n} câu · {modes}"


# --------------------------------------------------------------------------------------
# Tiện ích dùng chung cho trang Chạy thử / Quét tham số
# --------------------------------------------------------------------------------------

def first_call_tokens(scale: int, question: str) -> tuple[int, int]:
    """Token ước tính của lượt gọi đầu tiên ở chế độ A và B (không gọi model)."""
    from agent.direct_agent import SYSTEM_DIRECT
    from agent.search_agent import GATEWAY_TOOLS, SYSTEM_SEARCH
    from backend.tools import build_catalog
    from metrics.tokens import estimate_prompt

    defs = [s.definition for s in build_catalog(scale).values()]
    a, _ = estimate_prompt([{"role": "system", "content": SYSTEM_DIRECT}, {"role": "user", "content": question}], defs)
    b, _ = estimate_prompt([{"role": "system", "content": SYSTEM_SEARCH}, {"role": "user", "content": question}],
                           GATEWAY_TOOLS)
    return a, b


def save_runs(ctx, runs) -> Path:
    """Lưu kết quả giống hệt dòng lệnh (JSON có trace + Markdown) vào results/."""
    from agent.runner import build_results_doc, check_repeat_consistency, save_results
    from run_benchmark import build_markdown

    doc = build_results_doc(ctx, runs, check_repeat_consistency(runs))
    jp, _ = save_results(doc, build_markdown(ctx.config, ctx, runs), results_dir())
    return jp


def page_link(path: str, label: str, icon: str | None = None) -> None:
    """st.page_link nhưng không văng lỗi khi trang được nạp riêng lẻ (ví dụ trong AppTest)."""
    import streamlit as st

    try:
        st.page_link(path, label=label, icon=icon)
    except Exception:
        st.markdown(f"{icon or '→'} {label} (mở ở thanh bên trái)")
