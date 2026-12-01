"""Chế độ A (Direct): mỗi lượt gọi model đều gửi ĐỦ toàn bộ catalog (90 tool, hoặc hơn với --scale)."""

from __future__ import annotations

from agent.loop import SYSTEM_BASE, EventSink, LoopResult, run_loop
from backend.tools import execute

MODE = "direct"
SYSTEM_DIRECT = (SYSTEM_BASE + " Bạn có sẵn toàn bộ danh sách tool trong lời gọi này. "
                 "Hãy gọi trực tiếp tool phù hợp với tham số đúng schema, rồi trả lời.")


def run_direct(question: str, catalog: dict, client, config, sink: EventSink) -> LoopResult:
    tools = [spec.definition for spec in catalog.values()]

    def executor(name, args):
        return execute(name, args, catalog), {"kind": "tool"}

    return run_loop(mode=MODE, system_prompt=SYSTEM_DIRECT, question=question, tools=tools, tools_ref="catalog",
                    executor=executor, client=client, max_steps=config.max_steps, sink=sink)
