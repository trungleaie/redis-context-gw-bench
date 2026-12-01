"""Kho dữ liệu in-memory cho backend giả.

Dữ liệu sinh một lần từ data.seed rồi giữ bản gốc; reset() sao chép sâu bản gốc
để mọi lượt chạy (mỗi chế độ, mỗi câu hỏi) bắt đầu từ cùng một trạng thái.
"""

from __future__ import annotations

import copy

from data.seed import TODAY, build_dataset

_PRISTINE: dict | None = None
_DATA: dict | None = None


def reset() -> None:
    """Đưa toàn bộ dữ liệu về trạng thái ban đầu."""
    global _PRISTINE, _DATA
    if _PRISTINE is None:
        _PRISTINE = build_dataset()
    _DATA = copy.deepcopy(_PRISTINE)


def table(name: str) -> dict:
    """Trả về bảng `name` (dict id -> record). Tự reset ở lần dùng đầu."""
    if _DATA is None:
        reset()
    return _DATA[name]


def next_id(table_name: str, prefix: str, width: int) -> str:
    """Sinh id kế tiếp cho bảng, ví dụ next_id('tickets', 'TCK-', 4)."""
    nums = [int(k[len(prefix):]) for k in table(table_name) if k.startswith(prefix) and k[len(prefix):].isdigit()]
    return f"{prefix}{(max(nums) + 1 if nums else 1):0{width}d}"


__all__ = ["TODAY", "reset", "table", "next_id"]
