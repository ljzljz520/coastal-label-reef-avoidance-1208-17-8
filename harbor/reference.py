"""Pure-Python reference engine.

This deliberately mirrors every predicate in native/coast_label.c but uses no
spatial index: each character box is walked against every boundary edge of
every obstacle, in a fixed order. It is the oracle for the 60-chart checks and
the "traverse every island boundary" baseline used in the timing comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import CandidateLabel, Obstacle


def orient(ax, ay, bx, by, cx, cy) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def on_segment(ax, ay, bx, by, px, py) -> bool:
    if orient(ax, ay, bx, by, px, py) != 0.0:
        return False
    return (min(ax, bx) <= px <= max(ax, bx)
            and min(ay, by) <= py <= max(ay, by))


def segments_cross(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    if (((o1 > 0 > o2) or (o1 < 0 < o2))
            and ((o3 > 0 > o4) or (o3 < 0 < o4))):
        return True
    if o1 == 0.0 and on_segment(ax, ay, bx, by, cx, cy):
        return True
    if o2 == 0.0 and on_segment(ax, ay, bx, by, dx, dy):
        return True
    if o3 == 0.0 and on_segment(cx, cy, dx, dy, ax, ay):
        return True
    if o4 == 0.0 and on_segment(cx, cy, dx, dy, bx, by):
        return True
    return False


def point_in_polygon(px, py, pts) -> bool:
    inside = False
    n = len(pts)
    for i in range(n):
        j = (i - 1) % n
        xi, yi = pts[i].x, pts[i].y
        xj, yj = pts[j].x, pts[j].y
        if (yi > py) != (yj > py):
            x_cross = xj + (xi - xj) * (py - yj) / (yi - yj)
            if x_cross > px:
                inside = not inside
    return inside


@dataclass(frozen=True)
class CharVerdict:
    char_index: int
    blocked: bool
    obstacle_id: int = -1
    kind: int = -1
    feature_no: int = -1
    edge_index: int = -1


def _segment_vs_box(ax, ay, bx, by, box) -> bool:
    minx, miny, maxx, maxy = box
    if max(ax, bx) < minx or min(ax, bx) > maxx:
        return False
    if max(ay, by) < miny or min(ay, by) > maxy:
        return False
    if minx <= ax <= maxx and miny <= ay <= maxy:
        return True
    if minx <= bx <= maxx and miny <= by <= maxy:
        return True
    if segments_cross(ax, ay, bx, by, minx, miny, maxx, miny):
        return True
    if segments_cross(ax, ay, bx, by, maxx, miny, maxx, maxy):
        return True
    if segments_cross(ax, ay, bx, by, maxx, maxy, minx, maxy):
        return True
    if segments_cross(ax, ay, bx, by, minx, maxy, minx, miny):
        return True
    return False


def _better(best, oid, edge):
    if best is None:
        return True
    if oid != best[0]:
        return oid < best[0]
    return edge < best[1]


class ReferenceEngine:
    def __init__(self, obstacles: list[Obstacle]):
        self.obstacles = obstacles
        self.boxes = [o.box for o in obstacles]

    def classify_char(self, box, ch_index=0) -> CharVerdict | None:
        best = None
        for oid, ob in enumerate(self.obstacles):
            if (box[2] < self.boxes[oid][0] or box[0] > self.boxes[oid][2]
                    or box[3] < self.boxes[oid][1]
                    or box[1] > self.boxes[oid][3]):
                continue
            pts = ob.points
            n = len(pts)
            for k in range(n):
                a, b = pts[k], pts[(k + 1) % n]
                if _segment_vs_box(a.x, a.y, b.x, b.y, box):
                    if _better(best, oid, k):
                        best = (oid, k)
        if best is not None:
            oid, edge = best
            ob = self.obstacles[oid]
            return CharVerdict(ch_index, True, oid, ob.kind,
                               ob.feature_no, edge)

        cx = (box[0] + box[2]) * 0.5
        cy = (box[1] + box[3]) * 0.5
        for oid, ob in enumerate(self.obstacles):
            b = self.boxes[oid]
            if not (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]):
                continue
            if point_in_polygon(cx, cy, ob.points):
                return CharVerdict(ch_index, True, oid, ob.kind,
                                   ob.feature_no, -1)
        return None

    def evaluate(self, candidate: CandidateLabel) -> list[CharVerdict]:
        verdicts: list[CharVerdict] = []
        for ch in candidate.chars:
            hit = self.classify_char(ch.box, ch.index)
            if hit is None:
                verdicts.append(CharVerdict(ch.index, False))
            else:
                verdicts.append(CharVerdict(ch.index, True, hit.obstacle_id,
                                            hit.kind, hit.feature_no,
                                            hit.edge_index))
        return verdicts
