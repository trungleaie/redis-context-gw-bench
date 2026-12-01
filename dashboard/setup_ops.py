"""Thao tác môi trường cho trang Thiết lập: bật Ollama, tải model, bật/tắt Redis, chạy test, dọn dẹp.

Module này không phụ thuộc Streamlit để có thể test riêng. Mọi lệnh hệ thống dùng danh sách tham số cố định
(không ghép chuỗi shell từ dữ liệu người dùng). Tên model được kiểm tra bằng regex trước khi gửi cho Ollama.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
IS_MAC = platform.system() == "Darwin"
MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._\-/]*(:[a-zA-Z0-9._\-]+)?$")

# Gợi ý model cho trang Thiết lập: (tên, vai trò, dung lượng tải ước chừng)
SUGGESTED_MODELS = [
    ("qwen3.5:9b", "Model chat mặc định (có tool calling, context 256K)", "≈ 7 GB"),
    ("bge-m3", "Model embedding mặc định (đa ngôn ngữ)", "≈ 1.2 GB"),
    ("qwen3.8:27b", "Model chat lớn hơn, chậm hơn, nên có 32 GB RAM", "≈ 18 GB"),
    ("qwen3:8b", "Model chat dự phòng (context 40K, sát giới hạn chế độ A)", "≈ 5 GB"),
]


@dataclass
class CmdResult:
    ok: bool
    output: str


def _run(args: list[str], timeout: int = 120, cwd: Path = ROOT) -> CmdResult:
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return CmdResult(p.returncode == 0, (p.stdout + p.stderr).strip())
    except FileNotFoundError:
        return CmdResult(False, f"Không tìm thấy lệnh `{args[0]}`.")
    except subprocess.TimeoutExpired:
        return CmdResult(False, f"Lệnh `{' '.join(args)}` quá {timeout}s chưa xong.")


def _wait(pred, timeout: float, interval: float = 1.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(interval)
    return pred()


# --------------------------------------------------------------------------------------
# Python / thư viện
# --------------------------------------------------------------------------------------

def python_info() -> dict:
    return {"version": platform.python_version(), "executable": sys.executable,
            "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix), "ok": sys.version_info[:2] >= (3, 12)}


def package_versions(req_files=("requirements.txt", "requirements-dashboard.txt")) -> list[dict]:
    rows = []
    for f in req_files:
        path = ROOT / f
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            name = re.split(r"[<>=!~\[ ]", line, maxsplit=1)[0]
            try:
                ver = md.version(name)
            except md.PackageNotFoundError:
                ver = None
            rows.append({"gói": name, "yêu cầu": line[len(name):] or "*", "đã cài": ver or "❌ chưa cài", "file": f})
    return rows


def tiktoken_ready() -> tuple[bool, str]:
    try:
        import tiktoken

        tiktoken.get_encoding("cl100k_base")
        return True, "đã có encoding cl100k_base"
    except Exception as exc:  # thường là lỗi mạng ở lần tải đầu
        return False, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------------------------

def ollama_binary() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    for p in ("/usr/local/bin/ollama", "/opt/homebrew/bin/ollama",
              "/Applications/Ollama.app/Contents/Resources/ollama"):
        if Path(p).exists():
            return p
    return None


def ollama_app_installed() -> bool:
    return IS_MAC and Path("/Applications/Ollama.app").exists()


def ollama_running() -> bool:
    try:
        import ollama

        ollama.Client(timeout=2).list()
        return True
    except Exception:
        return False


def start_ollama(wait_s: float = 30) -> CmdResult:
    """macOS có app Ollama: `open -a Ollama`. Nếu không: chạy nền `ollama serve`."""
    if ollama_running():
        return CmdResult(True, "Ollama đã chạy sẵn.")
    if ollama_app_installed():
        r = _run(["open", "-a", "Ollama"], timeout=20)
        if not r.ok:
            return r
    else:
        binary = ollama_binary()
        if not binary:
            return CmdResult(False, "Chưa cài Ollama. Tải tại https://ollama.com/download rồi bấm lại.")
        subprocess.Popen([binary, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)  # tách khỏi tiến trình dashboard
    if _wait(ollama_running, wait_s):
        return CmdResult(True, "Ollama đã chạy.")
    return CmdResult(False, f"Đã ra lệnh bật nhưng sau {wait_s:.0f}s Ollama vẫn chưa trả lời.")


def valid_model_name(name: str) -> bool:
    return bool(MODEL_NAME_RE.match(name or ""))


def pull_model(name: str) -> Iterator[dict]:
    """Tải model qua API của Ollama, phát tiến độ: {status, completed, total}."""
    if not valid_model_name(name):
        raise ValueError(f"Tên model không hợp lệ: {name!r}")
    import ollama

    for p in ollama.Client().pull(name, stream=True):
        yield {"status": p.status or "", "completed": p.completed or 0, "total": p.total or 0}


def loaded_models() -> list[dict]:
    """Các model đang nằm trong RAM/VRAM (tương đương `ollama ps`)."""
    try:
        import ollama

        return [{"model": m.model, "size_gb": round((m.size or 0) / 1e9, 1),
                 "vram_gb": round((m.size_vram or 0) / 1e9, 1)} for m in ollama.Client(timeout=3).ps().models]
    except Exception:
        return []


def unload_model(name: str) -> CmdResult:
    """Giải phóng RAM (tương đương `ollama stop <model>`): gửi keep_alive=0."""
    if not valid_model_name(name):
        return CmdResult(False, f"Tên model không hợp lệ: {name!r}")
    try:
        import ollama

        ollama.Client(timeout=30).generate(model=name, prompt="", keep_alive=0)
        return CmdResult(True, f"Đã giải phóng {name} khỏi RAM.")
    except Exception as exc:
        return CmdResult(False, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------------------
# Docker / Redis
# --------------------------------------------------------------------------------------

def docker_binary() -> str | None:
    found = shutil.which("docker")
    if found:
        return found
    for p in ("/usr/local/bin/docker", "/opt/homebrew/bin/docker",
              "/Applications/Docker.app/Contents/Resources/bin/docker"):
        if Path(p).exists():
            return p
    return None


def docker_daemon_ok() -> bool:
    d = docker_binary()
    return bool(d) and _run([d, "info", "--format", "{{.ServerVersion}}"], timeout=10).ok


def start_docker_desktop(wait_s: float = 90) -> CmdResult:
    if docker_daemon_ok():
        return CmdResult(True, "Docker đã chạy sẵn.")
    if not IS_MAC:
        return CmdResult(False, "Trên Linux hãy bật Docker bằng `sudo systemctl start docker` (cần quyền root).")
    if not Path("/Applications/Docker.app").exists():
        return CmdResult(False, "Chưa cài Docker Desktop. Tải tại https://www.docker.com/products/docker-desktop/")
    r = _run(["open", "-a", "Docker"], timeout=20)
    if not r.ok:
        return r
    if _wait(docker_daemon_ok, wait_s, interval=3):
        return CmdResult(True, "Docker Desktop đã sẵn sàng.")
    return CmdResult(False, f"Docker Desktop chưa sẵn sàng sau {wait_s:.0f}s; đợi thêm rồi bấm lại.")


def compose(*args: str, timeout: int = 180) -> CmdResult:
    d = docker_binary()
    if not d:
        return CmdResult(False, "Không tìm thấy lệnh docker.")
    return _run([d, "compose", *args], timeout=timeout)


def redis_up() -> CmdResult:
    return compose("up", "-d", "--wait")


def redis_down() -> CmdResult:
    return compose("down")


# --------------------------------------------------------------------------------------
# Test, cache, kết quả
# --------------------------------------------------------------------------------------

def run_pytest(extra: list[str] | None = None, timeout: int = 900) -> CmdResult:
    return _run([sys.executable, "-m", "pytest", "-q", "-rs", *(extra or [])], timeout=timeout)


def embedding_cache_files() -> list[Path]:
    d = ROOT / "catalog" / ".cache"
    return sorted(d.glob("*.npz")) if d.exists() else []


def clear_embedding_cache() -> int:
    files = embedding_cache_files()
    for f in files:
        f.unlink()
    return len(files)


def clear_results(results_dir: Path) -> int:
    n = 0
    for pattern in ("*.json", "*.md"):
        for f in results_dir.glob(pattern):
            f.unlink()
            n += 1
    return n
