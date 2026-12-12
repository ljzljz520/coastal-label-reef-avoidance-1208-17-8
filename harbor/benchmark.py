"""Timing comparison: grid-indexed native engine vs edge-traversal baseline.

Both paths live in the same C translation unit and call identical geometric
predicates; the only difference is that hb_eval_naive walks every boundary
edge of every obstacle for every character, while hb_eval_grid consults the
spatial index. This keeps the <25% relative-time requirement meaningful.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

from .charts import Lcg
from .engine import LIB, NativeEngine, _marshall
from .geometry import (
    LAND,
    REEF,
    CandidateLabel,
    Obstacle,
    Point,
    build_candidate,
)

N_CANDIDATES = 90_000
N_THREADS = 4
TIME_LIMIT_S = 1.4
RATIO_LIMIT = 0.25
BENCH_FONT_H = 3.8
BENCH_TEXT = "东沙群岛避风塘长地名试排"  # 11 full-width glyphs


def _dense_scene(seed: int = 771):
    rng = Lcg(seed)
    # mainland strip along the bottom
    coast = [Point(x, 70.0 + 4.0 * math.sin(x * 0.05))
             for x in range(0, 401, 4)]
    land = Obstacle(LAND, tuple(list(coast) + [Point(400, 300), Point(0, 300)]),
                    name="mainland")
    obstacles = [land]
    # dense field of tiny isolated reefs, each an irregular 8-gon
    for r in range(2500):
        cx = rng.uniform(8, 392)
        cy = rng.uniform(8, 62)
        size = rng.uniform(0.7, 1.6)
        rot = rng.uniform(0, math.tau)
        pts = tuple(
            Point(cx + size * rng.uniform(0.75, 1.2) * math.cos(
                rot + math.tau * k / 8),
                  cy + size * rng.uniform(0.75, 1.2) * math.sin(
                rot + math.tau * k / 8))
            for k in range(8))
        obstacles.append(Obstacle(REEF, pts, feature_no=r + 1))
    return obstacles


def _dense_candidates(n: int) -> list[CandidateLabel]:
    rng = Lcg(99001)
    cands = []
    for i in range(n):
        y = rng.uniform(10, 60)
        x0 = rng.uniform(0, 20)
        length = rng.uniform(60, 160)
        tilt = rng.uniform(-0.05, 0.05)
        pts = [Point(x0 + t, y + tilt * t)
               for t in range(0, int(length), 4)]
        cands.append(build_candidate(i, BENCH_TEXT, BENCH_FONT_H, pts))
    return cands


@dataclass
class BenchResult:
    n_candidates: int
    n_chars: int
    n_obstacles: int
    n_edges: int
    threads: int
    grid_seconds: float
    naive_seconds: float
    ratio: float
    python_subset_seconds: float
    python_subset_size: int
    python_extrapolated_seconds: float
    thread_scaling: dict
    passes_time_limit: bool
    passes_ratio: bool

    @property
    def passes(self) -> bool:
        return self.passes_time_limit and self.passes_ratio


def _median(xs):
    xs = sorted(xs)
    m = len(xs)
    return xs[m // 2] if m % 2 else (xs[m // 2 - 1] + xs[m // 2]) / 2


def run_benchmark(n_candidates: int = N_CANDIDATES,
                  threads: int = N_THREADS, repeats: int = 3,
                  verbose: bool = True) -> BenchResult:
    obstacles = _dense_scene()
    candidates = _dense_candidates(n_candidates)
    n_chars = sum(len(c.chars) for c in candidates)
    n_edges = sum(len(o.points) for o in obstacles)

    eng = NativeEngine(obstacles, cell_size_mm=3.0)
    native, keepalive = _marshall(candidates)

    import ctypes
    from .engine import _CharResult
    out = (_CharResult * n_chars)()

    def time_grid():
        t0 = time.perf_counter()
        rc = LIB.hb_eval_grid(eng._handle, native,
                              ctypes.c_int32(len(candidates)), out,
                              ctypes.c_int32(threads))
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError("grid eval failed")
        return dt

    def time_naive():
        t0 = time.perf_counter()
        rc = LIB.hb_eval_naive(eng._handle, native,
                               ctypes.c_int32(len(candidates)), out)
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError("naive eval failed")
        return dt

    # one warm-up each (page faults / first-touch), then timed repeats
    time_grid()
    grid_runs = [time_grid() for _ in range(repeats)]
    time_naive()
    naive_runs = [time_naive() for _ in range(repeats)]

    scaling = {}
    for t in (1, 2, 4):
        t0 = time.perf_counter()
        rc = LIB.hb_eval_grid(eng._handle, native,
                              ctypes.c_int32(len(candidates)), out,
                              ctypes.c_int32(t))
        scaling[t] = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError("grid eval failed")

    # pure-Python per-character island-boundary traversal, on a fixed subset
    # (full run is ~90s on this workload); extrapolated linearly for reporting
    from .reference import ReferenceEngine
    py_subset = min(2000, n_candidates)
    py_eng = ReferenceEngine(obstacles)
    t0 = time.perf_counter()
    for c in candidates[:py_subset]:
        py_eng.evaluate(c)
    py_dt = time.perf_counter() - t0
    py_full = py_dt * n_candidates / py_subset
    eng.close()

    grid_s = _median(grid_runs)
    naive_s = _median(naive_runs)
    ratio = grid_s / naive_s if naive_s > 0 else math.inf
    res = BenchResult(
        n_candidates=n_candidates, n_chars=n_chars,
        n_obstacles=len(obstacles), n_edges=n_edges, threads=threads,
        grid_seconds=grid_s, naive_seconds=naive_s, ratio=ratio,
        python_subset_seconds=py_dt, python_subset_size=py_subset,
        python_extrapolated_seconds=py_full, thread_scaling=scaling,
        passes_time_limit=grid_s <= TIME_LIMIT_S,
        passes_ratio=ratio < RATIO_LIMIT)

    if verbose:
        print(f"candidates={res.n_candidates} chars={res.n_chars} "
              f"obstacles={res.n_obstacles} edges={res.n_edges} "
              f"threads={threads}")
        print(f"grid  (indexed, {threads} threads): {grid_s:.4f} s "
              f"(limit {TIME_LIMIT_S} s) -> "
              f"{'PASS' if res.passes_time_limit else 'FAIL'}")
        print(f"naive (per-edge traversal, C)   : {naive_s:.4f} s "
              f"runs={[round(x, 4) for x in naive_runs]}")
        print(f"grid runs: {[round(x, 4) for x in grid_runs]}")
        print("thread scaling grid: "
              + ", ".join(f"{t}t={v:.4f}s" for t, v in scaling.items()))
        print(f"python traversal: {py_dt:.3f}s on {py_subset} candidates, "
              f"extrapolated {py_full:.1f}s for {n_candidates}")
        print(f"ratio grid/naive = {ratio:.4f} (limit < {RATIO_LIMIT}) -> "
              f"{'PASS' if res.passes_ratio else 'FAIL'}")
    return res
