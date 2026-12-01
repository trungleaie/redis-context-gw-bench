"""Vòng lặp agent dùng chung cho cả 2 chế độ.

Gọi model -> nếu có tool_calls thì chạy TẤT CẢ lời gọi trong lượt đó, thêm message assistant và
các message role=tool vào lịch sử rồi gọi tiếp -> dừng khi model trả lời bằng text.
Chạm max_steps thì dừng và tính là thất bại.

Mỗi việc xảy ra đều phát một event có cấu trúc qua `on_event` (llm_call, tool_call, tool_result,
final_answer, warning). Cờ --verbose của CLI và dashboard đều chỉ là người nghe các event này.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.db import TODAY
from metrics.tokens import dumps

SYSTEM_BASE = ("Bạn là trợ lý chăm sóc khách hàng nội bộ. Chỉ trả lời dựa trên dữ liệu lấy từ tool. "
               "Trả lời bằng tiếng Việt và luôn nêu rõ mã (ticket, hóa đơn, deal...). "
               f"Hôm nay là {TODAY.isoformat()}.")

EventCallback = Callable[[dict], None]
# executor(name, arguments) -> (kết quả dict, meta dict). meta có thể chứa "kind", "target", ...
Executor = Callable[[str, Any], tuple[dict, dict]]


@dataclass
class LoopResult:
    answer: str
    events: list[dict]
    llm_stats: list[dict]
    hit_max_steps: bool
    steps: int
    messages: list[dict] = field(default_factory=list)


class EventSink:
    """Gắn step/mode/t_ms vào event, lưu lại và chuyển cho callback (nếu có)."""

    def __init__(self, mode: str, on_event: EventCallback | None, t0: float | None = None):
        self.mode = mode
        self.on_event = on_event
        self.t0 = t0 if t0 is not None else time.perf_counter()
        self.events: list[dict] = []
        self.step = 0

    def emit(self, type_: str, **data) -> dict:
        ev = {"type": type_, "step": self.step, "mode": self.mode,
              "t_ms": round((time.perf_counter() - self.t0) * 1000, 1), **data}
        self.events.append(ev)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:  # callback hỏng không được làm hỏng lượt chạy
                pass
        return ev


def run_loop(*, mode: str, system_prompt: str, question: str, tools: list[dict], tools_ref: str,
             executor: Executor, client, max_steps: int, sink: EventSink,
             before_call: Callable[[list[dict]], None] | None = None) -> LoopResult:
    messages: list[dict] = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]
    llm_stats: list[dict] = []
    answer = ""
    hit_max = True

    for step in range(1, max_steps + 1):
        sink.step = step
        if before_call:
            before_call(tools)
        msg, stats = client.chat(messages, tools)
        llm_stats.append(stats)
        for w in stats.get("warnings", []):
            sink.emit("warning", message=w)
        sink.emit("llm_call", stats=stats, tools_ref=tools_ref, content=msg.get("content", ""),
                  tool_calls=msg.get("tool_calls", []))
        messages.append(msg)  # không bao giờ chứa nội dung thinking

        calls = msg.get("tool_calls") or []
        if not calls:
            answer = msg.get("content", "")
            sink.emit("final_answer", content=answer)
            hit_max = False
            break

        for tc in calls:
            name = tc["function"]["name"]
            args = tc["function"]["arguments"]
            sink.emit("tool_call", name=name, arguments=args)
            t = time.perf_counter()
            result, meta = executor(name, args)
            dur = round((time.perf_counter() - t) * 1000, 1)
            sink.emit("tool_result", name=name, result=result, duration_ms=dur, **meta)
            messages.append({"role": "tool", "content": dumps(result), "tool_name": name})

    if hit_max:
        sink.emit("warning", message=f"Chạm MAX_STEPS ({max_steps}) mà model chưa trả lời bằng text.")
    return LoopResult(answer=answer, events=sink.events, llm_stats=llm_stats, hit_max_steps=hit_max,
                      steps=len(llm_stats), messages=messages)
