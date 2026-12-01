"""Các hàm vẽ biểu đồ dùng chung. Màu cố định xuyên suốt mọi trang."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

MODE_COLORS = {"direct": "#D1495B", "search": "#2E86AB"}
MODE_LABELS = {"direct": "Direct (A)", "search": "Search (B)"}
DOMAIN_COLORS = {"support": "#F4A259", "crm": "#5B8E7D", "billing": "#8E6C8A"}
OTHER_DOMAIN_COLOR = "#B8B8B8"  # domain gây nhiễu khi --scale
BREAKDOWN_COLORS = {
    "system": "#6C757D", "tool_defs": "#E07A5F", "question": "#3D405B",
    "assistant": "#81B29A", "search_results": "#2E86AB", "tool_results": "#F2CC8F",
}
BREAKDOWN_LABELS = {
    "system": "System prompt", "tool_defs": "Định nghĩa tool", "question": "Câu hỏi",
    "assistant": "Assistant", "search_results": "Kết quả search", "tool_results": "Kết quả tool",
}


def domain_color(domain: str) -> str:
    return DOMAIN_COLORS.get(domain, OTHER_DOMAIN_COLOR)


def _layout(fig: go.Figure, title: str, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), **kw)
    return fig


def llm_calls(run: dict) -> list[dict]:
    return [e for e in run["events"] if e["type"] == "llm_call"]


def breakdown_bar(run: dict, y_max: float | None = None) -> go.Figure:
    """Cột chồng: thành phần prompt của từng lượt gọi model."""
    calls = llm_calls(run)
    x = [f"Lượt {e['step']}" for e in calls]
    fig = go.Figure()
    for key, label in BREAKDOWN_LABELS.items():
        fig.add_bar(name=label, x=x, y=[e["stats"]["breakdown"].get(key, 0) for e in calls],
                    marker_color=BREAKDOWN_COLORS[key])
    fig.update_layout(barmode="stack")
    if y_max:
        fig.update_yaxes(range=[0, y_max * 1.05])
    fig.update_yaxes(title="token (ước tính)")
    return _layout(fig, f"Thành phần prompt — {MODE_LABELS[run['mode']]}")


def cumulative_line(runs: list[dict]) -> go.Figure:
    """Token cộng dồn qua các lượt; nét đứt = token mới nếu có prefix cache."""
    fig = go.Figure()
    for run in runs:
        est = [e["stats"]["prompt_tokens_estimated"] for e in llm_calls(run)]
        cum, inc, prev, acc_i = [], [], 0, 0
        acc = 0
        for v in est:
            acc += v
            acc_i += v if prev == 0 else max(0, v - prev)
            prev = v
            cum.append(acc)
            inc.append(acc_i)
        x = list(range(1, len(est) + 1))
        color = MODE_COLORS[run["mode"]]
        fig.add_scatter(x=x, y=cum, mode="lines+markers", name=f"{MODE_LABELS[run['mode']]} — cộng dồn",
                        line=dict(color=color, width=3))
        fig.add_scatter(x=x, y=inc, mode="lines+markers", name=f"{MODE_LABELS[run['mode']]} — nếu có prefix cache",
                        line=dict(color=color, dash="dash"))
    fig.update_xaxes(title="lượt gọi model", dtick=1)
    fig.update_yaxes(title="input token (ước tính)")
    return _layout(fig, "Token cộng dồn qua các lượt")


def scale_sweep(rows: list[dict], num_ctx: int) -> go.Figure:
    fig = go.Figure()
    x = [r["scale"] for r in rows]
    fig.add_scatter(x=x, y=[r["direct"] for r in rows], mode="lines+markers", name=MODE_LABELS["direct"],
                    line=dict(color=MODE_COLORS["direct"], width=3))
    fig.add_scatter(x=x, y=[r["search"] for r in rows], mode="lines+markers", name=MODE_LABELS["search"],
                    line=dict(color=MODE_COLORS["search"], width=3))
    fig.add_hline(y=num_ctx, line_dash="dot", line_color="#444", annotation_text=f"num_ctx = {num_ctx:,}")
    fig.add_hline(y=num_ctx / 1.25, line_dash="dot", line_color="#999",
                  annotation_text="ngưỡng cảnh báo (num_ctx / 1.25)", annotation_position="bottom right")
    fig.update_xaxes(title="số tool trong catalog")
    fig.update_yaxes(title="token lượt gọi đầu (ước tính)")
    return _layout(fig, "Token lượt đầu theo kích thước catalog")


def topk_sweep(rows: list[dict]) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [str(r["top_k"]) for r in rows]
    fig.add_bar(x=x, y=[r["tokens"] for r in rows], name="Tổng input token (B)", marker_color=MODE_COLORS["search"],
                secondary_y=False)
    fig.add_scatter(x=x, y=[r["accuracy"] for r in rows], name="Tỷ lệ đúng (B)", mode="lines+markers",
                    line=dict(color="#222", width=3), secondary_y=True)
    fig.update_yaxes(title_text="input token (ước tính)", secondary_y=False)
    fig.update_yaxes(title_text="tỷ lệ đúng", range=[0, 1.05], secondary_y=True)
    fig.update_xaxes(title_text="top_k")
    return _layout(fig, "Chế độ B theo top_k")


def pca_2d(vectors: np.ndarray, extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """PCA 2 chiều bằng numpy (SVD). Trả (tọa độ của vectors, tọa độ của extra)."""
    mean = vectors.mean(axis=0)
    centered = vectors - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    comp = vt[:2].T
    proj = centered @ comp
    proj_extra = (extra - mean) @ comp if extra is not None else None
    return proj, proj_extra


def catalog_map(names: list[str], domains: list[str], coords: np.ndarray, query_xy=None,
                top_names: list[str] | None = None, query: str = "") -> go.Figure:
    fig = go.Figure()
    for d in sorted(set(domains)):
        idx = [i for i, x in enumerate(domains) if x == d]
        fig.add_scatter(x=coords[idx, 0], y=coords[idx, 1], mode="markers", name=d,
                        marker=dict(color=domain_color(d), size=9, line=dict(width=0.5, color="#fff")),
                        text=[names[i] for i in idx], hovertemplate="%{text}<extra>" + d + "</extra>")
    if query_xy is not None:
        pos = {n: i for i, n in enumerate(names)}
        for n in top_names or []:
            i = pos[n]
            fig.add_scatter(x=[query_xy[0], coords[i, 0]], y=[query_xy[1], coords[i, 1]], mode="lines",
                            line=dict(color="#222", width=1, dash="dot"), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=[query_xy[0]], y=[query_xy[1]], mode="markers+text", name="query",
                        marker=dict(symbol="star", size=18, color="#111"), text=["query"], textposition="top center",
                        hovertext=[query], hoverinfo="text")
    fig.update_xaxes(showticklabels=False, title="PC1")
    fig.update_yaxes(showticklabels=False, title="PC2")
    return _layout(fig, "Bản đồ catalog (PCA 2 chiều của embedding)", height=520)
