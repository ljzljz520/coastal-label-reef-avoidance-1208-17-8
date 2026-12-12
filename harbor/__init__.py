"""Harbor cartography: curved coastline label placement engine."""

from .engine import (
    CharBlock,
    LabelEvaluation,
    NativeEngine,
    describe_block,
)
from .geometry import (
    ADVANCE,
    GLYPH_BOX,
    CandidateLabel,
    CharPlacement,
    Obstacle,
    Point,
    REEF,
    ROUTE,
    LAND,
    build_candidate,
    offset_polyline,
    resample_by_arc,
)
from .reference import ReferenceEngine

__all__ = [
    "CharBlock", "LabelEvaluation", "NativeEngine", "describe_block",
    "ADVANCE", "GLYPH_BOX", "CandidateLabel", "CharPlacement", "Obstacle",
    "Point", "REEF", "ROUTE", "LAND", "build_candidate",
    "offset_polyline", "resample_by_arc", "ReferenceEngine",
]
