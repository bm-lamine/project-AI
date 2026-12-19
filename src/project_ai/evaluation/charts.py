from __future__ import annotations

from pathlib import Path
from typing import Any


def _svg_bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    y_label: str,
    width: int = 900,
    height: int = 360,
) -> str:
    if not values:
        values = [0.0]
    if not labels:
        labels = [""]
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 50, 80
    iw = width - margin_left - margin_right
    ih = height - margin_top - margin_bottom
    max_v = max(values) if max(values) > 0 else 1.0
    bar_w = iw / max(1, len(values))
    pad = bar_w * 0.18

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="#fbfcfe"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="18" font-family="sans-serif" fill="#17324d">{_esc(title)}</text>',
        f'<text x="18" y="{margin_top + ih / 2}" transform="rotate(-90 18 {margin_top + ih / 2})" text-anchor="middle" font-size="12" font-family="sans-serif" fill="#5b6b7c">{_esc(y_label)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + ih}" stroke="#94a3b8"/>',
        f'<line x1="{margin_left}" y1="{margin_top + ih}" x2="{margin_left + iw}" y2="{margin_top + ih}" stroke="#94a3b8"/>',
    ]
    for i in range(5):
        v = max_v * i / 4
        y = margin_top + ih - (v / max_v * ih)
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + iw}" y2="{y:.1f}" stroke="#e5eaf0"/>'
        )
        parts.append(
            f'<text x="{margin_left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" font-family="sans-serif" fill="#5b6b7c">{v:.2f}</text>'
        )

    colors = ["#2b6da3", "#4a8f6a", "#c47a2c", "#8a5aa3", "#3e8b8b", "#b85c5c"]
    for idx, (label, value) in enumerate(zip(labels, values)):
        x = margin_left + idx * bar_w + pad
        bw = max(1, bar_w - 2 * pad)
        bh = (value / max_v) * ih
        y = margin_top + ih - bh
        color = colors[idx % len(colors)]
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>'
        )
        parts.append(
            f'<text x="{x + bw / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-size="10" font-family="sans-serif" fill="#334155">{value:.2f}</text>'
        )
        short = label if len(label) <= 18 else label[:17] + "…"
        parts.append(
            f'<text x="{x + bw / 2:.1f}" y="{margin_top + ih + 18:.1f}" text-anchor="middle" font-size="10" font-family="sans-serif" fill="#334155">{_esc(short)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def generate_charts(
    results: list[dict[str, Any]], output_dir: str | Path
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = [r["case_id"] for r in results]
    charts = {
        "total_time_chart.svg": _svg_bar_chart(
            "Total Verification Time by Case",
            labels,
            [
                float(r.get("total_time_ms_mean", r.get("total_time_ms", 0.0)))
                for r in results
            ],
            "Time (ms)",
        ),
        "solver_time_chart.svg": _svg_bar_chart(
            "Solver Time by Case",
            labels,
            [float(r.get("solver_time_ms_mean") or 0.0) for r in results],
            "Solver time (ms)",
        ),
        "memory_chart.svg": _svg_bar_chart(
            "Peak Python Memory by Case",
            labels,
            [
                float(r.get("peak_memory_kb_max", r.get("peak_memory_kb", 0.0)))
                for r in results
            ],
            "Peak tracemalloc (KB)",
        ),
    }
    paths: dict[str, str] = {}
    for name, svg in charts.items():
        path = out / name
        path.write_text(svg, encoding="utf-8")
        paths[name] = str(path)
    return paths


def chart_svgs(results: list[dict[str, Any]]) -> dict[str, str]:
    labels = [r["case_id"] for r in results]
    return {
        "Total time (ms)": _svg_bar_chart(
            "Total Verification Time by Case",
            labels,
            [
                float(r.get("total_time_ms_mean", r.get("total_time_ms", 0.0)))
                for r in results
            ],
            "Time (ms)",
        ),
        "Solver time (ms)": _svg_bar_chart(
            "Solver Time by Case",
            labels,
            [float(r.get("solver_time_ms_mean") or 0.0) for r in results],
            "Solver time (ms)",
        ),
        "Peak memory (KB)": _svg_bar_chart(
            "Peak Python Memory by Case",
            labels,
            [
                float(r.get("peak_memory_kb_max", r.get("peak_memory_kb", 0.0)))
                for r in results
            ],
            "Peak tracemalloc (KB)",
        ),
    }
