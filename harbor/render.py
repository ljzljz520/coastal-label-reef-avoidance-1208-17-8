"""Static SVG rendering of verification charts (the 60 对照图)."""

from __future__ import annotations

from .charts import Chart
from .geometry import LAND, REEF, ROUTE

_STYLE = """
<defs>
  <style>
    .land { fill: #d8c9a3; stroke: #6b5a2e; stroke-width: 0.35; }
    .reef { fill: #c9b18a; stroke: #7a5a22; stroke-width: 0.3; }
    .route { fill: #cfe0f5; stroke: #2f5f9e; stroke-width: 0.3;
             stroke-dasharray: 2 1.2; }
    .coast { fill: none; stroke: #4a3d1e; stroke-width: 0.5; }
    .cand { fill: none; stroke: #888; stroke-width: 0.18; }
    .glyph { fill: #1f5c99; stroke: #1f5c99; stroke-width: 0.12;
             font-family: serif; font-weight: bold; }
    .blocked { fill: #b3261e; stroke: #b3261e; }
    .mark { fill: none; stroke: #b3261e; stroke-width: 0.35; }
    .reefno { fill: #5a3d12; font-family: sans-serif; font-size: 2.2px; }
    .meta { fill: #222; font-family: sans-serif; font-size: 2.6px; }
    .small { font-size: 2.1px; }
  </style>
</defs>
"""


def _poly(points) -> str:
    return " ".join(f"{p.x:.3f},{p.y:.3f}" for p in points)


def render_svg(chart: Chart) -> str:
    from .charts import CHART_H, CHART_W
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CHART_W}mm" '
        f'height="{CHART_H}mm" viewBox="0 0 {CHART_W} {CHART_H}">',
        _STYLE,
        f'<rect x="0" y="0" width="{CHART_W}" height="{CHART_H}" '
        'fill="#fbfaf4" stroke="#999" stroke-width="0.3"/>',
    ]
    for ob in chart.obstacles:
        cls = {LAND: "land", REEF: "reef", ROUTE: "route"}[ob.kind]
        parts.append(f'<polygon class="{cls}" points="{_poly(ob.points)}"/>')
        if ob.kind == REEF:
            cx = sum(p.x for p in ob.points) / len(ob.points)
            cy = sum(p.y for p in ob.points) / len(ob.points)
            parts.append(
                f'<text class="reefno" x="{cx:.2f}" y="{cy + 0.8:.2f}" '
                f'text-anchor="middle">{ob.feature_no}</text>')
        if ob.kind == ROUTE:
            cx = sum(p.x for p in ob.points) / len(ob.points)
            cy = min(p.y for p in ob.points) - 0.8
            parts.append(
                f'<text class="reefno" x="{cx:.2f}" y="{cy:.2f}" '
                'text-anchor="middle">reserved route</text>')

    parts.append(f'<polyline class="coast" points="{_poly(chart.coast)}"/>')

    gt = {g["label_id"]: g for g in chart.ground_truth}
    for cand in chart.candidates:
        g = gt[cand.label_id]
        parts.append(
            f'<polyline class="cand" points="{_poly(cand.polyline)}"/>')
        blocked_idx = {b["char"]: b for b in g["all_blocks"]}
        for ch in cand.chars:
            q = ch.quad
            cx = sum(p.x for p in q) / 4
            cy = sum(p.y for p in q) / 4
            cls = "glyph blocked" if ch.index in blocked_idx else "glyph"
            parts.append(
                f'<text class="{cls}" x="{cx:.2f}" y="{cy + chart.font_height_mm * 0.32:.2f}" '
                f'font-size="{chart.font_height_mm:.2f}" text-anchor="middle">'
                f'{cand.text[ch.index]}</text>')
            if ch.index in blocked_idx:
                b = blocked_idx[ch.index]
                tag = (f'R{b["feature_no"]}' if b["kind"] == REEF
                       else "route" if b["kind"] == ROUTE else "land")
                parts.append(
                    f'<rect class="mark" x="{ch.box[0]:.2f}" y="{ch.box[1]:.2f}" '
                    f'width="{ch.box[2] - ch.box[0]:.2f}" '
                    f'height="{ch.box[3] - ch.box[1]:.2f}"/>')
                parts.append(
                    f'<text class="reefno" x="{ch.box[2] + 0.6:.2f}" '
                    f'y="{ch.box[1]:.2f}">{tag}</text>')

    lines = [
        f"{chart.chart_id} [{chart.group}] seed={chart.rng_seed} "
        f"font={chart.font_height_mm:.2f}mm",
        "red = blocked char; box tag = blocker (R# = reef number); "
        "arc lengths in mm",
    ]
    for g in chart.ground_truth:
        status = "PRINT" if g["printable"] else (
            f'block@{g["first_blocked_char"]} '
            f'kind={g["blocker_kind"]} reefNo={g["blocker_feature_no"]}')
        lines.append(
            f'L{g["label_id"]} {g["text"]}: usable={g["usable_arc_mm"]:.2f} '
            f'remaining={g["remaining_arc_mm"]:.2f} {status}')
    y = 4.0
    for line in lines:
        cls = "meta" if y == 4.0 or y < 8 else "meta small"
        parts.append(f'<text class="{cls}" x="2" y="{y:.1f}">{line}</text>')
        y += 3.0 if y < 8 else 2.6
    parts.append("</svg>")
    return "\n".join(parts)


def write_svgs(charts: list[Chart], out_dir: str) -> None:
    import os
    os.makedirs(out_dir, exist_ok=True)
    for chart in charts:
        with open(os.path.join(out_dir, f"{chart.chart_id}.svg"), "w",
                  encoding="utf-8") as fh:
            fh.write(render_svg(chart))
