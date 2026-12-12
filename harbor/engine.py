"""ctypes binding to the native shoreline intersection engine."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

from .geometry import (
    ADVANCE,
    CandidateLabel,
    Obstacle,
    REEF,
    ROUTE,
)

_LIB_NAME = "libcoastlabel.dylib" if os.uname().sysname == "Darwin" \
    else "libcoastlabel.so"
_LIB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                         "native", _LIB_NAME)


class _Box(ctypes.Structure):
    _fields_ = [("minx", ctypes.c_double), ("miny", ctypes.c_double),
                ("maxx", ctypes.c_double), ("maxy", ctypes.c_double)]


class _Hit(ctypes.Structure):
    _fields_ = [("obstacle_id", ctypes.c_int32),
                ("kind", ctypes.c_int32),
                ("feature_no", ctypes.c_int32),
                ("edge_index", ctypes.c_int32)]


class _CharResult(ctypes.Structure):
    _fields_ = [("char_index", ctypes.c_int32),
                ("blocked", ctypes.c_int32),
                ("hit", _Hit)]


class _Candidate(ctypes.Structure):
    _fields_ = [("coords", ctypes.POINTER(ctypes.c_double)),
                ("char_start", ctypes.POINTER(ctypes.c_int32)),
                ("char_boxes", ctypes.POINTER(_Box)),
                ("char_count", ctypes.c_int32),
                ("npoint", ctypes.c_int32)]


def _load():
    lib = ctypes.CDLL(_LIB_PATH)
    lib.hb_engine_build.restype = ctypes.c_void_p
    lib.hb_engine_build.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_double,
    ]
    lib.hb_engine_free.argtypes = [ctypes.c_void_p]
    lib.hb_eval_grid.restype = ctypes.c_int
    lib.hb_eval_grid.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_Candidate), ctypes.c_int32,
        ctypes.POINTER(_CharResult), ctypes.c_int32,
    ]
    lib.hb_eval_naive.restype = ctypes.c_int
    lib.hb_eval_naive.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_Candidate), ctypes.c_int32,
        ctypes.POINTER(_CharResult),
    ]
    return lib


LIB = _load()


@dataclass(frozen=True)
class CharBlock:
    char_index: int
    obstacle_id: int
    kind: int
    feature_no: int
    edge_index: int


@dataclass(frozen=True)
class LabelEvaluation:
    label_id: int
    blocks: tuple[CharBlock, ...]
    font_height_mm: float
    arc_length_mm: float

    @property
    def printable(self) -> bool:
        return not self.blocks

    @property
    def first_block_index(self) -> int:
        return self.blocks[0].char_index if self.blocks else -1

    @property
    def usable_arc_mm(self) -> float:
        """Arc before the first blocked glyph centre; mm of path on which
        the label prefix can actually be printed."""
        if not self.blocks:
            return self.arc_length_mm
        first = self.blocks[0].char_index
        return (first + 0.5) * self.font_height_mm * ADVANCE

    @property
    def remaining_arc_mm(self) -> float:
        """Free arc left after the first blocked glyph centre."""
        if not self.blocks:
            return 0.0
        first = self.blocks[0].char_index
        used = (first + 0.5) * self.font_height_mm * ADVANCE
        return max(0.0, self.arc_length_mm - used)


def _marshall(candidates: list[CandidateLabel]):
    native = (_Candidate * len(candidates))()
    keepalive = []
    for i, cand in enumerate(candidates):
        flat = []
        for p in cand.polyline:
            flat.extend((p.x, p.y))
        coords = (ctypes.c_double * len(flat))(*flat)
        # The native evaluator consumes the bbox table; char_start still has
        # to be a valid int32 array of char_count+1 entries per the ABI.
        starts = list(range(len(cand.chars) + 1))
        char_start = (ctypes.c_int32 * len(starts))(*starts)
        boxes = (_Box * len(cand.chars))()
        for j, ch in enumerate(cand.chars):
            boxes[j] = _Box(*ch.box)
        native[i].coords = coords
        native[i].char_start = char_start
        native[i].char_boxes = boxes
        native[i].char_count = len(cand.chars)
        native[i].npoint = len(cand.polyline)
        keepalive.append((coords, char_start, boxes))
    return native, keepalive


class NativeEngine:
    def __init__(self, obstacles: list[Obstacle], cell_size_mm: float = 5.0):
        self.obstacles = obstacles
        self.cell_size_mm = cell_size_mm
        flat: list[float] = []
        offsets = [0]
        kinds: list[int] = []
        feature_nos: list[int] = []
        for ob in obstacles:
            for p in ob.points:
                flat.extend((p.x, p.y))
            offsets.append(offsets[-1] + len(ob.points))
            kinds.append(ob.kind)
            feature_nos.append(ob.feature_no)
        coords_a = (ctypes.c_double * len(flat))(*flat)
        offsets_a = (ctypes.c_int32 * len(offsets))(*offsets)
        kinds_a = (ctypes.c_int32 * len(kinds))(*kinds)
        feat_a = (ctypes.c_int32 * len(feature_nos))(*feature_nos)
        self._handle = LIB.hb_engine_build(
            coords_a, offsets_a, kinds_a, feat_a,
            ctypes.c_int32(len(obstacles)), ctypes.c_double(cell_size_mm))
        if not self._handle:
            raise RuntimeError("native engine build failed")
        self._arrays = (coords_a, offsets_a, kinds_a, feat_a)

    def close(self):
        if self._handle:
            LIB.hb_engine_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _run(self, candidates, threads, naive):
        native, keepalive = _marshall(candidates)
        total = sum(len(c.chars) for c in candidates)
        out = (_CharResult * total)()
        if naive:
            rc = LIB.hb_eval_naive(self._handle, native,
                                   ctypes.c_int32(len(candidates)), out)
        else:
            rc = LIB.hb_eval_grid(self._handle, native,
                                  ctypes.c_int32(len(candidates)), out,
                                  ctypes.c_int32(threads))
        if rc != 0:
            raise RuntimeError("native evaluation failed")
        results: list[LabelEvaluation] = []
        cursor = 0
        for cand in candidates:
            blocks = []
            for k in range(len(cand.chars)):
                r = out[cursor + k]
                if r.blocked:
                    h = r.hit
                    blocks.append(CharBlock(k, h.obstacle_id, h.kind,
                                            h.feature_no, h.edge_index))
            results.append(LabelEvaluation(
                cand.label_id, tuple(blocks), cand.font_height_mm,
                cand.arc_length_mm))
            cursor += len(cand.chars)
        return results

    def evaluate(self, candidates: list[CandidateLabel],
                 threads: int = 4) -> list[LabelEvaluation]:
        return self._run(candidates, threads, naive=False)

    def evaluate_naive(self, candidates: list[CandidateLabel]
                       ) -> list[LabelEvaluation]:
        return self._run(candidates, 1, naive=True)


def describe_block(obstacles: list[Obstacle], block: CharBlock) -> str:
    ob = obstacles[block.obstacle_id]
    if ob.kind == REEF:
        return f"reef no.{ob.feature_no}"
    if ob.kind == ROUTE:
        return "reserved shipping route"
    return "land"
