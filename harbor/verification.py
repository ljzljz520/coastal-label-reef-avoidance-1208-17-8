"""Cross-check native verdicts against the edge-traversal oracle."""

from __future__ import annotations

from dataclasses import dataclass, field

from .charts import Chart
from .engine import NativeEngine
from .geometry import Point, build_candidate
from .reference import ReferenceEngine

ARC_TOLERANCE_MM = 0.3


@dataclass
class ChartCheck:
    chart_id: str
    group: str
    char_mismatches: list[str] = field(default_factory=list)
    arc_errors_mm: list[float] = field(default_factory=list)
    ok: bool = True

    @property
    def max_arc_error_mm(self) -> float:
        return max(self.arc_errors_mm, default=0.0)


def _verdicts_to_dicts(evaluations):
    out = {}
    for ev in evaluations:
        out[ev.label_id] = {
            "printable": ev.printable,
            "first_blocked_char": ev.first_block_index,
            "all_blocks": {b.char_index: (b.kind, b.feature_no, b.edge_index)
                           for b in ev.blocks},
            "usable_arc_mm": ev.usable_arc_mm,
            "remaining_arc_mm": ev.remaining_arc_mm,
        }
    return out


def check_chart(chart: Chart, threads: int = 4) -> ChartCheck:
    result = ChartCheck(chart.chart_id, chart.group)
    with NativeEngine(chart.obstacles) as eng:
        grid = _verdicts_to_dicts(eng.evaluate(chart.candidates, threads))
        naive = _verdicts_to_dicts(eng.evaluate_naive(chart.candidates))
    oracle = ReferenceEngine(chart.obstacles)

    for cand, truth in zip(chart.candidates, chart.ground_truth):
        lid = cand.label_id
        g = grid[lid]
        n = naive[lid]
        ref_verdicts = oracle.evaluate(cand)
        ref_blocks = {v.char_index: (v.kind, v.feature_no, v.edge_index)
                      for v in ref_verdicts if v.blocked}

        if g["all_blocks"] != ref_blocks:
            result.char_mismatches.append(
                f"{chart.chart_id} L{lid} grid blocks {g['all_blocks']} "
                f"!= oracle {ref_blocks}")
        if n["all_blocks"] != ref_blocks:
            result.char_mismatches.append(
                f"{chart.chart_id} L{lid} naive blocks {n['all_blocks']} "
                f"!= oracle {ref_blocks}")
        if g["all_blocks"] != n["all_blocks"]:
            result.char_mismatches.append(
                f"{chart.chart_id} L{lid} grid/naive divergence "
                f"{g['all_blocks']} vs {n['all_blocks']}")

        truth_blocks = {b["char"]: (b["kind"], b["feature_no"], b["edge"])
                        for b in truth["all_blocks"]}
        if g["all_blocks"] != truth_blocks:
            result.char_mismatches.append(
                f"{chart.chart_id} L{lid} verdict vs stored ground truth")

        for name, d in (("grid", g), ("naive", n)):
            err = abs(d["usable_arc_mm"] - truth["usable_arc_mm"])
            result.arc_errors_mm.append(err)
            if err > ARC_TOLERANCE_MM:
                result.char_mismatches.append(
                    f"{chart.chart_id} L{lid} {name} usable arc error "
                    f"{err:.4f}mm > {ARC_TOLERANCE_MM}mm")
            rem_err = abs(d["remaining_arc_mm"] - truth["remaining_arc_mm"])
            if rem_err > ARC_TOLERANCE_MM:
                result.char_mismatches.append(
                    f"{chart.chart_id} L{lid} {name} remaining arc error "
                    f"{rem_err:.4f}mm")

    result.ok = not result.char_mismatches
    return result


def _simulate_view_transform(cand, zoom: float, pan_x: float, pan_y: float,
                             font_h: float):
    """Round-trip paper mm -> screen px -> paper mm at an arbitrary zoom.

    The engine must still receive the snapped paper coordinates; this checks
    the pipeline restores them exactly enough to preserve every verdict.
    """
    screen = [Point((p.x + pan_x) * zoom, (p.y + pan_y) * zoom)
              for p in cand.polyline]
    back = [Point(snap_back(p.x / zoom - pan_x),
                  snap_back(p.y / zoom - pan_y)) for p in screen]
    return build_candidate(cand.label_id, cand.text, font_h, back)


def snap_back(value: float) -> float:
    from .geometry import SNAP_MM
    return round(value / SNAP_MM) * SNAP_MM


def check_zoom_invariance(chart: Chart,
                          zooms=(0.25, 0.7, 1.0, 1.8, 4.5, 12.0)
                          ) -> list[str]:
    """The same chart evaluated through several simulated view transforms
    must keep identical block tuples and arc lengths within the 0.3 mm
    publication tolerance.

    Block tuples (blocked character, blocker kind, reef number, edge) are
    compared bitwise: a zoom change can never change the go/no-go verdict.
    Arc lengths are compared against ARC_TOLERANCE_MM; simulated screen
    round-trips perturb resampled path geometry by at most a few 1e-4 mm.
    """
    errors = []
    with NativeEngine(chart.obstacles) as eng:
        baseline = _verdicts_to_dicts(eng.evaluate(chart.candidates, 4))
        for zoom in zooms:
            pan_x = 37.319
            pan_y = -12.077
            view_cands = [
                _simulate_view_transform(c, zoom, pan_x, pan_y,
                                         chart.font_height_mm)
                for c in chart.candidates
            ]
            zoomed = _verdicts_to_dicts(eng.evaluate(view_cands, 4))
            for lid, base in baseline.items():
                z = zoomed[lid]
                if z["all_blocks"] != base["all_blocks"]:
                    errors.append(
                        f"{chart.chart_id} L{lid} zoom={zoom} flips blocks: "
                        f"{z['all_blocks']} != {base['all_blocks']}")
                if abs(z["usable_arc_mm"] - base["usable_arc_mm"]) \
                        > ARC_TOLERANCE_MM:
                    errors.append(
                        f"{chart.chart_id} L{lid} zoom={zoom} usable arc "
                        f"drifts {z['usable_arc_mm']} vs "
                        f"{base['usable_arc_mm']}")
                if abs(z["remaining_arc_mm"] - base["remaining_arc_mm"]) \
                        > ARC_TOLERANCE_MM:
                    errors.append(
                        f"{chart.chart_id} L{lid} zoom={zoom} remaining arc "
                        f"drifts {z['remaining_arc_mm']} vs "
                        f"{base['remaining_arc_mm']}")
    return errors


def check_run_invariance(chart: Chart, runs: int = 5) -> list[str]:
    """Repeat evaluations across thread counts and runs; verdicts and
    micron-rounded arc lengths must never change."""
    errors = []
    canonical = None
    with NativeEngine(chart.obstacles) as eng:
        for r in range(runs):
            for threads in (1, 2, 4, 8):
                got = _verdicts_to_dicts(
                    eng.evaluate(chart.candidates, threads))
                key = tuple(sorted(
                    (lid, tuple(sorted(d["all_blocks"].items())),
                     round(d["usable_arc_mm"], 6),
                     round(d["remaining_arc_mm"], 6))
                    for lid, d in got.items()))
                if canonical is None:
                    canonical = key
                elif key != canonical:
                    errors.append(
                        f"{chart.chart_id} run={r} threads={threads} "
                        "nondeterministic evaluation")
    return errors


def run_full_check(charts: list[Chart]) -> dict:
    checks = [check_chart(c) for c in charts]
    zoom_errors: list[str] = []
    run_errors: list[str] = []
    # zoom transform on all 60 is cheap; check every chart
    for c in charts:
        zoom_errors.extend(check_zoom_invariance(c))
    for c in charts:
        run_errors.extend(check_run_invariance(c))
    max_err = max((c.max_arc_error_mm for c in checks), default=0.0)
    return {
        "charts": len(charts),
        "all_ok": (all(c.ok for c in checks) and not zoom_errors
                   and not run_errors),
        "max_arc_error_mm": max_err,
        "tolerance_mm": ARC_TOLERANCE_MM,
        "mismatches": [m for c in checks for m in c.char_mismatches],
        "zoom_errors": zoom_errors,
        "run_errors": run_errors,
        "per_group": {
            grp: {
                "charts": sum(1 for c in checks if c.group == grp),
                "max_arc_error_mm": max(
                    (c.max_arc_error_mm for c in checks if c.group == grp),
                    default=0.0),
                "ok": all(c.ok for c in checks if c.group == grp),
            }
            for grp in sorted({c.group for c in checks})
        },
    }
