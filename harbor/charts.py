"""Synthetic 60-chart verification suite.

Each chart is fully described in publication-paper millimetres and carries:
  * a mainland polygon with a narrow bay and a slender peninsula,
  * numbered isolated reefs,
  * a reserved shipping-route corridor (group B charts),
  * a set of curved candidate label paths offset from the coastline,
  * ground truth produced by the pure-Python edge-traversal oracle.

The random source is a fixed LCG, so every chart is reproducible byte for byte.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from .geometry import (
    GLYPH_BOX,
    LAND,
    REEF,
    ROUTE,
    CandidateLabel,
    Obstacle,
    Point,
    build_candidate,
    offset_polyline,
    resample_by_arc,
)
from .reference import ReferenceEngine

CHART_W = 297.0   # A4 landscape, mm
CHART_H = 210.0
SHEET_MARGIN = 12.0

LABEL_TEXTS = [
    "北港长地名试排",
    "铜锣湾外海岬角",
    "东沙群岛避风塘",
    "鹿角半岛潮间带",
    "燕尾礁北灯桩区",
    "三沙湾深水锚地",
    "青屿门限航水道",
]


class Lcg:
    """Deterministic LCG (Numerical Recipes constants)."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def next_u32(self) -> int:
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return self.state

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * (self.next_u32() / 4294967296.0)

    def int(self, lo: int, hi: int) -> int:
        return lo + self.next_u32() % (hi - lo + 1)


@dataclass
class Chart:
    chart_id: str
    group: str
    rng_seed: int
    font_height_mm: float
    obstacles: list[Obstacle] = field(default_factory=list)
    coast: list[Point] = field(default_factory=list)
    candidates: list[CandidateLabel] = field(default_factory=list)
    ground_truth: list[dict] = field(default_factory=list)
    manual_usable_mm: list[float] = field(default_factory=list)


def coastline(rng: Lcg) -> list[Point]:
    """North-south coastline travelling top->bottom.

    A narrow bay cuts west (smaller x) into the coast and a slender peninsula
    juts east (larger x, the open-sea side). Land fills the west side.
    """
    pts: list[Point] = []
    y0, y1 = SHEET_MARGIN, CHART_H - SHEET_MARGIN
    n = 60
    bay_y = rng.uniform(55, 85)
    pen_y = rng.uniform(130, 165)
    pen_w = rng.uniform(4.0, 6.0)
    pen_h = rng.uniform(14.0, 22.0)
    base_x = 95.0
    for i in range(n + 1):
        y = y0 + (y1 - y0) * i / n
        wave = 3.0 * math.sin(y * 0.08) + 1.8 * math.sin(y * 0.21 + 1.7)
        # bay: coastline retreats west (negative x)
        bay = -16.0 * math.exp(-((y - bay_y) / 5.0) ** 2)
        # peninsula: coastline reaches east (positive x)
        pen_shape = pen_h * math.exp(-((y - pen_y) / pen_w) ** 2)
        pts.append(Point(base_x + wave + bay + pen_shape, y))
    return pts


def _land_polygon(coast: list[Point]) -> list[Point]:
    """Land is everything west (smaller x) of the coastline."""
    left = SHEET_MARGIN
    ring = [Point(p.x, p.y) for p in coast]
    ring.append(Point(left, coast[-1].y))
    ring.append(Point(left, coast[0].y))
    return ring


def _reef_at(rng: Lcg, reef_no: int, cx: float, cy: float,
             size: float) -> Obstacle:
    sides = rng.int(5, 8)
    rot = rng.uniform(0, math.tau)
    pts = []
    for k in range(sides):
        ang = rot + math.tau * k / sides
        r = size * rng.uniform(0.75, 1.25)
        pts.append(Point(cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return Obstacle(REEF, tuple(pts), feature_no=reef_no,
                    name=f"reef {reef_no}")


def _route_corridor(rng: Lcg) -> Obstacle:
    """Long thin reserved lane running north-south through the seaward label
    band, slightly tilted so different candidate paths meet it at different
    characters."""
    x = rng.uniform(145.0, 160.0)
    dx = rng.uniform(-5.0, 5.0)
    half_w = rng.uniform(4.0, 5.0)
    pts = [
        Point(x - half_w, SHEET_MARGIN),
        Point(x + dx - half_w, CHART_H - SHEET_MARGIN),
        Point(x + dx + half_w, CHART_H - SHEET_MARGIN),
        Point(x + half_w, SHEET_MARGIN),
    ]
    return Obstacle(ROUTE, tuple(pts), feature_no=-1,
                    name="reserved route")


def _clip_to_sheet(path: list[Point]) -> list[Point]:
    """Clip a polyline to the printable sheet rectangle (Cohen-Sutherland
    per segment, keeping the original shape inside the bounds)."""
    xmin, xmax = SHEET_MARGIN, CHART_W - SHEET_MARGIN
    ymin, ymax = SHEET_MARGIN, CHART_H - SHEET_MARGIN

    def code(p: Point) -> int:
        c = 0
        if p.x < xmin: c |= 1
        elif p.x > xmax: c |= 2
        if p.y < ymin: c |= 4
        elif p.y > ymax: c |= 8
        return c

    out: list[Point] = []
    for a, b in zip(path, path[1:]):
        ca, cb = code(a), code(b)
        seg_pts = []
        while True:
            if not (ca | cb):
                seg_pts = [a, b]
                break
            if ca & cb:
                break
            c = ca or cb
            if c & 8:
                x = a.x + (b.x - a.x) * (ymax - a.y) / (b.y - a.y)
                y = ymax
            elif c & 4:
                x = a.x + (b.x - a.x) * (ymin - a.y) / (b.y - a.y)
                y = ymin
            elif c & 2:
                y = a.y + (b.y - a.y) * (xmax - a.x) / (b.x - a.x)
                x = xmax
            else:
                y = a.y + (b.y - a.y) * (xmin - a.x) / (b.x - a.x)
                x = xmin
            if c == ca:
                a = Point(x, y)
                ca = code(a)
            else:
                b = Point(x, y)
                cb = code(b)
        if seg_pts:
            if not out or out[-1] != seg_pts[0]:
                out.append(seg_pts[0])
            out.append(seg_pts[1])
    return out


def _make_candidates(chart_id: str, coast: list[Point], rng: Lcg,
                     font_h: float) -> list[CandidateLabel]:
    candidates = []
    # coast travels top->bottom; the right normal points east (open sea),
    # the left normal points west (into land)
    offsets_mm = [font_h * 0.9, font_h * 1.7, font_h * 2.6, 30.0]
    cid = 0
    for sign_side in ("left", "right"):
        for off in offsets_mm:
            coarse = offset_polyline(coast, off, sign_side)
            clipped = _clip_to_sheet(coarse)
            if len(clipped) < 2:
                continue
            path = resample_by_arc(clipped, 1.0)
            text = LABEL_TEXTS[cid % len(LABEL_TEXTS)]
            # vary the start along the coast so glyphs meet reefs at
            # different character indices
            start = rng.uniform(0.0, 18.0)
            path = [Point(p.x, p.y + start) for p in path]
            path = _clip_to_sheet(path)
            if len(path) < 2 or path[-1].y - path[0].y < 4 * font_h:
                continue
            candidates.append(build_candidate(cid, text, font_h, path))
            cid += 1
    return candidates


def build_chart(chart_id: str, group: str, seed: int) -> Chart:
    rng = Lcg(seed)
    font_h = rng.uniform(3.4, 4.2)
    coast = coastline(rng)
    obstacles = [Obstacle(LAND, tuple(_land_polygon(coast)), name="mainland")]

    if group == "A_contour":
        n_reef = rng.int(3, 6)
        reef_size = rng.uniform(1.4, 2.6)
    elif group == "B_low_batch":
        n_reef = rng.int(2, 4)
        reef_size = rng.uniform(1.2, 2.0)
        obstacles.append(_route_corridor(rng))
    else:  # C_dense
        n_reef = rng.int(40, 60)
        reef_size = rng.uniform(0.6, 1.3)

    chart = Chart(chart_id, group, seed, round(font_h, 4), obstacles, coast)
    chart.candidates = _make_candidates(chart_id, coast, rng, font_h)

    # reefs belong to open water east (larger x) of the coastline. Keep a
    # safety gap so a reef polygon can never cross into the mainland.
    coast_east = max(p.x for p in coast)
    x_band = (coast_east + 4.0, CHART_W - SHEET_MARGIN - 4.0)
    y_band = (SHEET_MARGIN + 4.0, CHART_H - SHEET_MARGIN - 4.0)
    # Reef placement: half the reefs are jittered onto distinct glyph centres
    # of the four seaward candidates (guaranteed reef/glyph collisions spread
    # along the whole coast); the rest are stratified uniformly across the
    # open-sea band so the chart shows a populated reef field.
    # offset_polyline: coast travels top->bottom. The RIGHT-hand normal
    # points east (open sea); the LEFT-hand normal points west (into land).
    # The loop emits left-side ids 0..3 then right-side ids 4..7, so the
    # seaward band candidates carry label_id >= 4.
    seaward_cands = [c for c in chart.candidates if c.label_id >= 4]
    # sample points uniformly by arc length along each seaward path, so
    # anchors span the whole coast even when the label text is short
    anchor_pts: list[Point] = []
    per_path = max(8, n_reef // max(1, len(seaward_cands)) + 2)
    for cand in seaward_cands:
        path = cand.polyline
        total = cand.arc_length_mm
        for k in range(per_path):
            target = total * (k + 0.5) / per_path
            walked = 0.0
            for a, b in zip(path, path[1:]):
                seg = math.hypot(b.x - a.x, b.y - a.y)
                if walked + seg >= target:
                    t = 0.0 if seg == 0 else (target - walked) / seg
                    anchor_pts.append(
                        Point(a.x + (b.x - a.x) * t,
                              a.y + (b.y - a.y) * t))
                    break
                walked += seg
    n_anchored = min((n_reef + 1) // 2, len(anchor_pts))
    n_free = max(1, n_reef - n_anchored)
    # jittered grid covering the whole open-sea band for free-placed reefs
    grid_n = int(math.ceil(math.sqrt(n_free * 1.6)))
    for r in range(n_reef):
        if r < n_anchored and anchor_pts:
            anchor = anchor_pts[r % len(anchor_pts)]
            cx = anchor.x + rng.uniform(-reef_size * 0.4, reef_size * 0.4)
            cy = anchor.y + rng.uniform(-reef_size * 0.4, reef_size * 0.4)
        else:
            slot = r - n_anchored
            gx = slot % grid_n
            gy = slot // grid_n
            fx = (gx + 0.5) / grid_n
            fy = (gy + 0.5) / max(1, math.ceil(n_free / grid_n))
            cx = x_band[0] + fx * (x_band[1] - x_band[0]) \
                + rng.uniform(-2.0, 2.0)
            cy = y_band[0] + fy * (y_band[1] - y_band[0]) \
                + rng.uniform(-2.0, 2.0)
        cx = min(max(cx, x_band[0]), x_band[1])
        cy = min(max(cy, y_band[0]), y_band[1])
        obstacles.append(_reef_at(rng, r + 1, cx, cy, reef_size))

    chart = Chart(chart_id, group, seed, round(font_h, 4), obstacles, coast)
    chart.candidates = _make_candidates(chart_id, coast, rng, font_h)

    engine = ReferenceEngine(obstacles)
    for cand in chart.candidates:
        verdicts = engine.evaluate(cand)
        blocked = [v for v in verdicts if v.blocked]
        first = blocked[0] if blocked else None
        if first is None:
            usable = cand.arc_length_mm
            remaining = 0.0
        else:
            usable = (first.char_index + 0.5) * font_h
            remaining = max(0.0, cand.arc_length_mm - usable)
        chart.ground_truth.append({
            "label_id": cand.label_id,
            "text": cand.text,
            "arc_length_mm": round(cand.arc_length_mm, 6),
            "printable": first is None,
            "first_blocked_char": -1 if first is None else first.char_index,
            "blocker_kind": -1 if first is None else first.kind,
            "blocker_feature_no": -1 if first is None else first.feature_no,
            "blocker_edge": -1 if first is None else first.edge_index,
            "all_blocks": [
                {"char": v.char_index, "kind": v.kind,
                 "feature_no": v.feature_no, "edge": v.edge_index}
                for v in blocked
            ],
            "usable_arc_mm": round(usable, 6),
            "remaining_arc_mm": round(remaining, 6),
        })
        chart.manual_usable_mm.append(round(usable, 6))
    return chart


def build_suite(n_per_group: int = 20, base_seed: int = 20261212
                ) -> list[Chart]:
    charts = []
    groups = ("A_contour", "B_low_batch", "C_dense")
    for gi, group in enumerate(groups):
        for k in range(n_per_group):
            idx = gi * n_per_group + k
            charts.append(build_chart(f"{group[0]}{k:02d}", group,
                                      base_seed + idx * 7919))
    return charts


def chart_to_dict(chart: Chart) -> dict:
    return {
        "chart_id": chart.chart_id,
        "group": chart.group,
        "rng_seed": chart.rng_seed,
        "font_height_mm": chart.font_height_mm,
        "glyph_box_ratio": GLYPH_BOX,
        "obstacles": [
            {"kind": o.kind, "feature_no": o.feature_no, "name": o.name,
             "points": [[round(p.x, 6), round(p.y, 6)] for p in o.points]}
            for o in chart.obstacles
        ],
        "coast": [[round(p.x, 6), round(p.y, 6)] for p in chart.coast],
        "candidates": [
            {"label_id": c.label_id, "text": c.text,
             "arc_length_mm": round(c.arc_length_mm, 6),
             "path": [[round(p.x, 6), round(p.y, 6)] for p in c.polyline],
             "char_boxes": [list(ch.box) for ch in c.chars]}
            for c in chart.candidates
        ],
        "ground_truth": chart.ground_truth,
    }


def write_suite(charts: list[Chart], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for chart in charts:
        d = chart_to_dict(chart)
        with open(os.path.join(out_dir, f"{chart.chart_id}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
        manifest.append({"chart_id": chart.chart_id, "group": chart.group,
                         "file": f"{chart.chart_id}.json"})
    with open(os.path.join(out_dir, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"charts": manifest,
                   "tolerance_mm": 0.3,
                   "coordinate_system": "publication paper millimetres"},
                  fh, ensure_ascii=False, indent=1)
