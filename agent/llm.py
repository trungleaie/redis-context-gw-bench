"""Wrapper gọi Ollama (API native, không dùng endpoint OpenAI-compatible) và đo token.

- Luôn truyền options={"num_ctx": ...}: context mặc định của Ollama nhỏ, tùy phiên bản có thể cắt prompt mà không báo.
- Kiểm tra khả năng của model bằng ollama.show(): không có `tools` thì dừng.
- Model có khả năng `thinking`: truyền think=config.think; không có thì không truyền tham số think.
- Nội dung thinking không bao giờ được đưa vào lịch sử hội thoại.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field

from config import Config
from metrics.tokens import dumps, estimate_prompt, json_bytes

CTX_SAFETY = 1.25  # prompt ước tính × 1.25 vượt num_ctx thì cảnh báo (tiktoken lệch với tokenizer thật)
TRUNCATION_RATIO = 0.70


class ModelError(RuntimeError):
    pass


@dataclass
class ModelInfo:
    name: str
    capabilities: list[str]
    context_length: int | None
    supports_tools: bool
    supports_thinking: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def probe_model(config: Config, client) -> ModelInfo:
    """Gọi ollama.show(model) và kiểm tra khả năng của model."""
    try:
        info = client.show(config.model)
    except Exception as exc:
        raise ModelError(f"Không lấy được thông tin model '{config.model}': {exc}. "
                         f"Ollama đã chạy chưa? Đã `ollama pull {config.model}` chưa?") from exc
    caps = list(info.capabilities or [])
    ctx = None
    for k, v in (info.modelinfo or {}).items():
        if k.endswith(".context_length"):
            ctx = int(v)
            break
    mi = ModelInfo(config.model, caps, ctx, "tools" in caps, "thinking" in caps)
    if not mi.supports_tools:
        raise ModelError(f"Model '{config.model}' không có khả năng 'tools' (capabilities={caps}). "
                         f"Hãy chọn model hỗ trợ tool calling, ví dụ qwen3.5:9b.")
    if ctx is not None and config.num_ctx > ctx:
        mi.warnings.append(f"num_ctx={config.num_ctx} lớn hơn context tối đa của model ({ctx}).")
    return mi


def _tool_calls_to_dicts(tool_calls) -> list[dict]:
    out = []
    for tc in tool_calls or []:
        fn = tc.function
        args = fn.arguments
        # arguments thường là dict; giữ nguyên chuỗi nếu model trả chuỗi (run_tool sẽ tự parse lại)
        if hasattr(args, "items"):
            args = {k: v for k, v in args.items()}
        out.append({"function": {"name": fn.name, "arguments": args}})
    return out


class ChatClient:
    """Một client chat dùng chung cho cả 2 chế độ (cùng model, cùng options)."""

    def __init__(self, config: Config, client=None, model_info: ModelInfo | None = None):
        import ollama

        self.config = config
        self.client = client or ollama.Client()
        self.model_info = model_info or probe_model(config, self.client)
        # Kết quả bước hiệu chỉnh: None = chưa đo
        self.reported_includes_cached: bool | None = None

    @property
    def options(self) -> dict:
        return {"num_ctx": self.config.num_ctx, "temperature": self.config.temperature, "seed": self.config.seed}

    def _raw_chat(self, messages, tools, extra_options: dict | None = None):
        kwargs = {"model": self.config.model, "messages": messages, "options": {**self.options, **(extra_options or {})}}
        if tools:
            kwargs["tools"] = tools
        if self.model_info.supports_thinking:
            kwargs["think"] = bool(self.config.think)
        return self.client.chat(**kwargs)

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, dict]:
        """Gọi model một lượt. Trả (message của assistant dạng dict, stats)."""
        est, breakdown = estimate_prompt(messages, tools)
        warnings = []
        ctx_overflow = est * CTX_SAFETY > self.config.num_ctx
        if ctx_overflow:
            warnings.append(f"⚠ PROMPT CÓ THỂ VƯỢT num_ctx: ước tính {est:,} token × {CTX_SAFETY} > num_ctx "
                            f"{self.config.num_ctx:,}. Ollama có thể cắt prompt.")
        t0 = time.perf_counter()
        resp = self._raw_chat(messages, tools)
        latency_ms = (time.perf_counter() - t0) * 1000
        msg = resp.message
        out = {"role": "assistant", "content": msg.content or ""}
        tcs = _tool_calls_to_dicts(msg.tool_calls)
        if tcs:
            out["tool_calls"] = tcs
        reported = resp.prompt_eval_count
        if (self.reported_includes_cached and reported is not None and est > 0
                and reported < TRUNCATION_RATIO * est):
            warnings.append(f"⚠ Prompt có thể đã bị cắt: Ollama báo {reported:,} token, "
                            f"ước tính {est:,} (< {TRUNCATION_RATIO:.0%}).")
        stats = {
            "prompt_tokens_estimated": est,
            "prompt_tokens_reported": reported,
            "tools_bytes": json_bytes(tools) if tools else 0,
            "tools_count": len(tools or []),
            "output_tokens": resp.eval_count,
            "latency_ms": round(latency_ms, 1),
            "load_ms": round((resp.load_duration or 0) / 1e6, 1),
            "prompt_eval_ms": round((resp.prompt_eval_duration or 0) / 1e6, 1),
            "breakdown": breakdown,
            "ctx_overflow": ctx_overflow,
            "messages_count": len(messages),
            "had_thinking": bool(getattr(msg, "thinking", None)),  # chỉ ghi cờ, không lưu nội dung
            "warnings": warnings,
        }
        return out, stats

    def warmup(self) -> float:
        """Lượt khởi động ngắn để model được nạp vào RAM trước khi đo."""
        t0 = time.perf_counter()
        self._raw_chat([{"role": "user", "content": "ping"}], None, {"num_predict": 1})
        return round((time.perf_counter() - t0) * 1000, 1)

    def calibrate(self, sample_text: str) -> dict:
        """Gửi cùng một prompt 2 lần liên tiếp, so prompt_eval_count.

        - Bằng nhau: Ollama báo đủ token kể cả phần đã cache -> dùng được để phát hiện prompt bị cắt.
        - Lần 2 thấp hơn: Ollama không tính phần đã cache -> số reported chỉ để minh họa KV cache.
        Tỷ lệ reported/estimated của lần 1 (nguội) cho biết tiktoken lệch bao nhiêu so với tokenizer thật.
        """
        nonce = uuid.uuid4().hex[:8]  # tránh trúng cache từ lần chạy trước
        messages = [{"role": "user", "content": f"[{nonce}] Đọc dữ liệu sau và trả lời OK.\n{sample_text}"}]
        est, _ = estimate_prompt(messages, [])
        r1 = self._raw_chat(messages, None, {"num_predict": 1})
        r2 = self._raw_chat(messages, None, {"num_predict": 1})
        c1, c2 = r1.prompt_eval_count or 0, r2.prompt_eval_count or 0
        self.reported_includes_cached = c2 >= c1 * 0.95
        return {
            "estimated": est, "reported_first": c1, "reported_second": c2,
            "reported_includes_cached": self.reported_includes_cached,
            "ratio_reported_over_estimated": round(c1 / est, 3) if est else None,
        }


def ollama_version(host: str | None = None) -> str | None:
    """Phiên bản server Ollama (GET /api/version)."""
    try:
        import httpx

        base = host or "http://127.0.0.1:11434"
        import os

        base = os.environ.get("OLLAMA_HOST", base)
        if not base.startswith("http"):
            base = "http://" + base
        return httpx.get(base.rstrip("/") + "/api/version", timeout=2).json().get("version")
    except Exception:
        return None


def describe_message(msg: dict) -> str:
    """Tóm tắt một message để log."""
    if msg.get("tool_calls"):
        return "; ".join(f"{tc['function']['name']}({dumps(tc['function']['arguments'])})" for tc in msg["tool_calls"])
    return (msg.get("content") or "")[:200]
