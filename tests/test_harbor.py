import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from harbor import (
    LAND,
    REEF,
    ROUTE,
    NativeEngine,
    Point,
    ReferenceEngine,
    build_candidate,
)
from harbor.benchmark import (
    N_CANDIDATES,
    RATIO_LIMIT,
    TIME_LIMIT_S,
    run_benchmark,
)
from harbor.charts import build_suite
from harbor.geometry import (
    offset_polyline,
    polyline_length,
    resample_by_arc,
)
from harbor.reference import point_in_polygon, segments_cross
from harbor.verification import (
    ARC_TOLERANCE_MM,
    check_chart,
    check_run_invariance,
    check_zoom_invariance,
)


def _square(cx, cy, half, kind=REEF, feature_no=1):
    from harbor import Obstacle
    pts = tuple(Point(x, y) for x, y in
                [(cx - half, cy - half), (cx + half, cy - half),
                 (cx + half, cy + half), (cx - half, cy + half)])
    return Obstacle(kind, pts, feature_no=feature_no)


class PredicateTests(unittest.TestCase):
    def test_segment_cross_basic(self):
        self.assertTrue(segments_cross(0, 0, 10, 10, 0, 10, 10, 0))
        self.assertFalse(segments_cross(0, 0, 10, 0, 0, 5, 4, 5))
        self.assertTrue(segments_cross(0, 0, 10, 0, 5, 0, 5, 4))

    def test_point_in_polygon(self):
        from harbor import Obstacle
        sq = _square(5, 5, 2).points
        self.assertTrue(point_in_polygon(5, 5, sq))
        self.assertFalse(point_in_polygon(0, 5, sq))
        self.assertFalse(point_in_polygon(8, 8, sq))


class GeometryTests(unittest.TestCase):
    def test_resample_keeps_arc_length(self):
        pts = [Point(0.0, 0.0), Point(10.0, 0.0), Point(20.0, 3.0)]
        out = resample_by_arc(pts, 0.5)
        # chord approximation of each 0.5 mm step; error stays sub-percent
        self.assertLess(
            abs(polyline_length(out) - polyline_length(pts))
            / polyline_length(pts), 1e-3)
        self.assertGreater(len(out), len(pts))

    def test_offset_direction(self):
        pts = [Point(0, 0), Point(10, 0)]
        left = offset_polyline(pts, 2.0, "left")
        right = offset_polyline(pts, 2.0, "right")
        self.assertAlmostEqual(left[0].y, 2.0, places=6)
        self.assertAlmostEqual(right[0].y, -2.0, places=6)

    def test_glyph_advance_and_box(self):
        path = [Point(x, 0.0) for x in range(0, 81, 2)]
        cand = build_candidate(0, "一二三四五六", 4.0, path)
        self.assertEqual(len(cand.chars), 6)
        # full-width advance = 1 em; first glyph centre at 0.5 em = 2 mm
        q = cand.chars[0].quad
        cx = sum(p.x for p in q) / 4
        self.assertAlmostEqual(cx, 2.0, places=6)
        width = cand.chars[0].box[2] - cand.chars[0].box[0]
        self.assertAlmostEqual(width, 4.0 * 0.88, places=6)

    def test_glyph_height_matches_font_design(self):
        from harbor import GLYPH_BOX
        for font_h in (3.4, 3.8, 4.2):
            path = [Point(x, 0.0) for x in range(0, 81, 2)]
            cand = build_candidate(0, "北港长地名试排", font_h, path)
            for ch in cand.chars:
                h = ch.box[3] - ch.box[1]
                w = ch.box[2] - ch.box[0]
                self.assertAlmostEqual(h, font_h * GLYPH_BOX, places=6)
                self.assertAlmostEqual(w, font_h * GLYPH_BOX, places=6)
            centres = [
                (ch.box[0] + ch.box[2]) / 2 for ch in cand.chars]
            for a, b in zip(centres, centres[1:]):
                self.assertAlmostEqual(b - a, font_h, places=6)


class NativeVsReferenceTests(unittest.TestCase):
    def setUp(self):
        self.land = _square(12, 12, 4, kind=LAND, feature_no=-1)
        self.reef = _square(30, 5, 1.2, feature_no=7)
        self.obs = [self.land, self.reef]
        self.path = [Point(float(x), 5.0) for x in range(0, 41, 2)]
        self.cand = build_candidate(1, "一二三四五六七八九十", 4.0, self.path)

    def _blocks(self, ev):
        return {b.char_index: (b.kind, b.feature_no, b.edge_index)
                for b in ev.blocks}

    def test_grid_naive_python_agree(self):
        with NativeEngine(self.obs) as eng:
            grid = eng.evaluate([self.cand], threads=4)[0]
            naive = eng.evaluate_naive([self.cand])[0]
        ref = ReferenceEngine(self.obs).evaluate(self.cand)
        ref_blocks = {v.char_index: (v.kind, v.feature_no, v.edge_index)
                      for v in ref if v.blocked}
        self.assertEqual(self._blocks(grid), ref_blocks)
        self.assertEqual(self._blocks(naive), ref_blocks)

    def test_reef_number_and_remaining_arc(self):
        with NativeEngine(self.obs) as eng:
            ev = eng.evaluate([self.cand], threads=4)[0]
        first = ev.blocks[0]
        self.assertEqual(first.feature_no, 7)
        self.assertEqual(first.kind, REEF)
        self.assertGreater(ev.remaining_arc_mm, 0.0)
        self.assertLessEqual(ev.usable_arc_mm + ev.remaining_arc_mm,
                             ev.arc_length_mm + 1e-9)

    def test_enclosing_obstacle_phase_two(self):
        # A large polygon fully encloses the glyph box: none of its boundary
        # edges can meet the box, so only the phase-2 center containment can
        # detect the block (edge_index reported as -1).
        from harbor import Obstacle
        cand = build_candidate(0, "甲乙丙", 8.0,
                               [Point(float(x), 5.0) for x in range(0, 60, 2)])
        box0 = cand.chars[0].box
        pad = 6.0
        enclosing = Obstacle(LAND, tuple(Point(x, y) for x, y in [
            (box0[0] - pad, box0[1] - pad),
            (box0[2] + pad, box0[1] - pad),
            (box0[2] + pad, box0[3] + pad),
            (box0[0] - pad, box0[3] + pad)]), feature_no=-1)
        with NativeEngine([enclosing]) as eng:
            ev = eng.evaluate([cand], threads=4)[0]
            naive = eng.evaluate_naive([cand])[0]
            ref = ReferenceEngine([enclosing]).evaluate(cand)
        self.assertEqual(ev.blocks[0].char_index, 0)
        self.assertEqual(ev.blocks[0].edge_index, -1)
        self.assertEqual(naive.blocks[0].edge_index, -1)
        self.assertTrue(ref[0].blocked)
        self.assertEqual(ref[0].edge_index, -1)


class RouteConstraintTests(unittest.TestCase):
    def test_narrow_bay_route_forbids_print(self):
        # glyph sequence clears every reef visually but crosses the reserved
        # lane after "print enlargement": the same native verdict must shorten
        # the usable arc.
        from harbor import Obstacle
        route = Obstacle(ROUTE, tuple(Point(x, y) for x, y in [
            (0, 7.5), (60, 7.5), (60, 10.5), (0, 10.5)]), feature_no=-1)
        path = [Point(float(x), 9.0) for x in range(0, 61, 2)]
        cand = build_candidate(0, "青屿门限航水道八", 4.0, path)
        with NativeEngine([route]) as eng:
            ev = eng.evaluate([cand], threads=4)[0]
            naive = eng.evaluate_naive([cand])[0]
        self.assertFalse(ev.printable)
        self.assertEqual(ev.blocks[0].kind, ROUTE)
        self.assertEqual(
            [(b.char_index, b.kind) for b in ev.blocks],
            [(b.char_index, b.kind) for b in naive.blocks])
        self.assertLess(ev.usable_arc_mm, ev.arc_length_mm)

    def test_delivered_arc_bound_to_same_native_verdict(self):
        # The printable arc on the delivered chart must be computed from the
        # same native run that produced the block list, never from a separate
        # geometric pass: recomputing it solely from the returned blocks must
        # reproduce the reported usable/remaining arc exactly.
        from harbor import Obstacle
        route = Obstacle(ROUTE, tuple(Point(x, y) for x, y in [
            (0, 7.5), (60, 7.5), (60, 10.5), (0, 10.5)]), feature_no=-1)
        reef = _square(40, 9, 1.0, feature_no=3)
        path = [Point(float(x), 9.0) for x in range(0, 61, 2)]
        cand = build_candidate(0, "青屿门限航水道八字", 4.0, path)
        with NativeEngine([reef, route]) as eng:
            ev = eng.evaluate([cand], threads=4)[0]
        first = ev.blocks[0].char_index
        recomputed_usable = (first + 0.5) * cand.font_height_mm
        recomputed_remaining = max(0.0, cand.arc_length_mm
                                   - recomputed_usable)
        self.assertEqual(ev.usable_arc_mm, recomputed_usable)
        self.assertEqual(ev.remaining_arc_mm, recomputed_remaining)
        self.assertAlmostEqual(ev.usable_arc_mm + ev.remaining_arc_mm,
                               cand.arc_length_mm, places=9)


class SuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.charts = build_suite()

    def test_suite_shape(self):
        self.assertEqual(len(self.charts), 60)
        groups = {c.group for c in self.charts}
        self.assertEqual(groups,
                         {"A_contour", "B_low_batch", "C_dense"})
        for grp in groups:
            self.assertEqual(sum(1 for c in self.charts if c.group == grp), 20)

    def test_all_three_groups_pass_native_checks(self):
        for chart in self.charts:
            check = check_chart(chart)
            self.assertTrue(check.ok, msg="; ".join(check.char_mismatches[:3]))
            self.assertLessEqual(check.max_arc_error_mm, ARC_TOLERANCE_MM,
                                 msg=chart.chart_id)

    def test_arc_error_well_under_tolerance(self):
        worst = 0.0
        for chart in self.charts:
            worst = max(worst, check_chart(chart).max_arc_error_mm)
        # measured oracle agreement is sub-micron; keep a firm ceiling
        self.assertLess(worst, 0.01)
        self.assertLess(worst, ARC_TOLERANCE_MM)

    def test_zoom_never_flips_verdict(self):
        errors = []
        for chart in self.charts:
            errors.extend(check_zoom_invariance(chart))
        self.assertEqual(errors, [])

    def test_repeated_threaded_runs_are_stable(self):
        errors = []
        for chart in self.charts[:12]:
            errors.extend(check_run_invariance(chart))
        self.assertEqual(errors, [])

    def test_route_constraints_in_low_batch_group(self):
        route_blocks = 0
        for chart in self.charts:
            if chart.group != "B_low_batch":
                continue
            for g in chart.ground_truth:
                if g["blocker_kind"] == ROUTE:
                    route_blocks += 1
        self.assertGreater(route_blocks, 0)

    def test_dense_group_has_dense_reefs(self):
        dense = [c for c in self.charts if c.group == "C_dense"]
        reef_counts = [
            sum(1 for o in c.obstacles if o.kind == REEF) for c in dense]
        self.assertGreaterEqual(min(reef_counts), 40)
        reef_blocks = sum(
            1 for c in dense for g in c.ground_truth
            if g["blocker_kind"] == REEF)
        self.assertGreater(reef_blocks, 0)


class BenchmarkTests(unittest.TestCase):
    def test_performance_budget(self):
        res = run_benchmark(threads=4, repeats=1, verbose=False)
        self.assertEqual(res.n_candidates, N_CANDIDATES)
        self.assertLessEqual(res.grid_seconds, TIME_LIMIT_S,
                             msg=f"{res.grid_seconds:.3f}s > {TIME_LIMIT_S}s")
        self.assertLess(res.ratio, RATIO_LIMIT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
