"""Publication-paper geometry for curved coastline labels.

Every coordinate in this package is a millimetre coordinate on the printed
chart. Zoom/pan of the on-screen window only changes how those millimetres are
mapped to pixels; the geometry fed to the native engine is never rescaled, so
intersection verdicts cannot change between zoom levels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

LAND = 0
REEF = 1
ROUTE = 2

# Full-width Chinese glyph: 1.0 em advance, glyph box 0.88 em square.
ADVANCE = 1.0
GLYPH_BOX = 0.88
# Coordinates are paper millimetres. Verdicts snap to this grid so tiny
# floating-point wobble from view transforms can never flip a decision.
SNAP_MM = 1e-6


def snap(value: float) -> float:
    return round(value / SNAP_MM) * SNAP_MM


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Obstacle:
    kind: int
    points: tuple[Point, ...]
    feature_no: int = -1
    name: str = ""

    @property
    def box(self) -> tuple[float, float, float, float]:
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass(frozen=True)
class CharPlacement:
    index: int
    quad: tuple[Point, Point, Point, Point]
    box: tuple[float, float, float, float]


@dataclass
class CandidateLabel:
    label_id: int
    text: str
    font_height_mm: float
    polyline: list[Point]
    chars: list[CharPlacement] = field(default_factory=list)
    arc_length_mm: float = 0.0


def polyline_length(points: list[Point] | tuple[Point, ...]) -> float:
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += math.hypot(b.x - a.x, b.y - a.y)
    return total


def resample_by_arc(points: list[Point], step_mm: float) -> list[Point]:
    """Resample a polyline with equal arc-length steps (endpoints kept)."""
    if len(points) < 2:
        return list(points)
    length = polyline_length(points)
    n = max(2, int(math.ceil(length / step_mm)) + 1)
    targets = [length * i / (n - 1) for i in range(n)]
    out: list[Point] = []
    seg = 0
    walked = 0.0
    for target in targets:
        while seg < len(points) - 2:
            seg_len = math.hypot(points[seg + 1].x - points[seg].x,
                                 points[seg + 1].y - points[seg].y)
            if walked + seg_len >= target:
                break
            walked += seg_len
            seg += 1
        a, b = points[seg], points[seg + 1]
        seg_len = math.hypot(b.x - a.x, b.y - a.y)
        t = 0.0 if seg_len == 0.0 else (target - walked) / seg_len
        out.append(Point(snap(a.x + (b.x - a.x) * t),
                         snap(a.y + (b.y - a.y) * t)))
    return out


def offset_polyline(points: list[Point], distance_mm: float,
                    side: str) -> list[Point]:
    """Offset a polyline to one side ("left"/"right" of its travel direction).

    Miter joins with a clamp; the output is then arc-length resampled by the
    caller so glyph centres sample a smooth, evenly spaced curve.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    sign = 1.0 if side == "left" else -1.0
    normals: list[tuple[float, float]] = []
    for a, b in zip(points, points[1:]):
        dx, dy = b.x - a.x, b.y - a.y
        length = math.hypot(dx, dy)
        if length == 0.0:
            normals.append((0.0, 0.0))
        else:
            normals.append((-dy / length * sign, dx / length * sign))

    out = [Point(points[0].x + normals[0][0] * distance_mm,
                 points[0].y + normals[0][1] * distance_mm)]
    miter_limit = 1.5
    for i in range(1, len(points) - 1):
        n0, n1 = normals[i - 1], normals[i]
        mx, my = n0[0] + n1[0], n0[1] + n1[1]
        norm = math.hypot(mx, my)
        if norm < 1e-9:
            mx, my = n1
            norm = math.hypot(mx, my) or 1.0
        scale = min(1.0 / max(norm, 1e-12) * 2.0, miter_limit)
        base = points[i]
        out.append(Point(snap(base.x + mx * scale * distance_mm),
                         snap(base.y + my * scale * distance_mm)))
    out.append(Point(points[-1].x + normals[-1][0] * distance_mm,
                     points[-1].y + normals[-1][1] * distance_mm))
    return out


def _frame_at(points: list[Point], distance_mm: float
              ) -> tuple[Point, tuple[float, float], tuple[float, float]]:
    """Point + unit (tangent, normal) at the given arc distance."""
    remaining = distance_mm
    for a, b in zip(points, points[1:]):
        seg_len = math.hypot(b.x - a.x, b.y - a.y)
        if remaining <= seg_len:
            t = 0.0 if seg_len == 0.0 else remaining / seg_len
            center = Point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
            if seg_len == 0.0:
                tx, ty = 1.0, 0.0
            else:
                tx, ty = (b.x - a.x) / seg_len, (b.y - a.y) / seg_len
            return center, (tx, ty), (-ty, tx)
        remaining -= seg_len
    a, b = points[-2], points[-1]
    seg_len = math.hypot(b.x - a.x, b.y - a.y) or 1.0
    tx, ty = (b.x - a.x) / seg_len, (b.y - a.y) / seg_len
    return points[-1], (tx, ty), (-ty, tx)


def build_candidate(label_id: int, text: str, font_height_mm: float,
                    path: list[Point]) -> CandidateLabel:
    """Place full-width glyphs along path; character i is centred at
    (i + 0.5) em of arc length."""
    advance = font_height_mm * ADVANCE
    half = font_height_mm * GLYPH_BOX / 2.0
    cand = CandidateLabel(label_id, text, font_height_mm, path)
    cand.arc_length_mm = polyline_length(path)
    for i, _ch in enumerate(text):
        dist = (i + 0.5) * advance
        center, tangent, normal = _frame_at(path, dist)
        tx, ty = tangent
        nx, ny = normal
        corners = []
        for u, v in ((-half, -half), (half, -half), (half, half),
                     (-half, half)):
            corners.append(Point(
                snap(center.x + tx * u + nx * v),
                snap(center.y + ty * u + ny * v),
            ))
        xs = [p.x for p in corners]
        ys = [p.y for p in corners]
        box = (snap(min(xs)), snap(min(ys)), snap(max(xs)), snap(max(ys)))
        cand.chars.append(CharPlacement(i, tuple(corners), box))
    return cand
