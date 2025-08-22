from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
import datetime
from hashlib import sha256
from typing import Iterable, Sequence

from src.geometry import Point3, Vector3, BoundingBox

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ElementGeometrySnapshot:
    element_id: int
    ts: datetime
    origin: Point3
    xl: Vector3
    yl: Vector3
    zl: Vector3
    bbox: BoundingBox
    centroid: Point3
    vertices_hash: str
    vertices_count: int

    def __post_init__(self):
        logger.info(f"Time: {datetime.datetime.now(datetime.UTC)}")


@dataclass(frozen=True, slots=True)
class SnapshotDiff:
    element_id: int
    changed: bool
    changed_fields: list[str]
    previous: ElementGeometrySnapshot | None
    current: ElementGeometrySnapshot


def _round_floats(vals: Iterable[float], ndigits: int = 6) -> list[float]:
    return [round(float(v), ndigits) for v in vals]


def geometry_signature_hash(
    origin: Point3,
    xl: Vector3,
    yl: Vector3,
    zl: Vector3,
    vertices: Sequence[Point3],
    *,
    ndigits: int = 6,
) -> str:
    """
    stable content hash from origin, axes and vertices (rounded) to detect changes.
    """
    payload: list[float] = []
    payload.extend(_round_floats((origin.x, origin.y, origin.z), ndigits))
    payload.extend(_round_floats((xl.x, xl.y, xl.z), ndigits))
    payload.extend(_round_floats((yl.x, yl.y, yl.z), ndigits))
    payload.extend(_round_floats((zl.x, zl.y, zl.z), ndigits))
    for p in vertices:
        payload.extend(_round_floats((p.x, p.y, p.z), ndigits))

    b = ",".join(f"{v:.{ndigits}f}" for v in payload).encode("utf-8")
    return sha256(b).hexdigest()


def compute_bbox_and_centroid(vertices: Sequence[Point3]) -> tuple[BoundingBox, Point3]:
    if not vertices:
        # Degenerate case: zero bbox at origin and zero centroid
        zero = Point3(0.0, 0.0, 0.0)
        return BoundingBox(zero, zero), zero

    xs = [p.x for p in vertices]
    ys = [p.y for p in vertices]
    zs = [p.z for p in vertices]
    bb_min = Point3(min(xs), min(ys), min(zs))
    bb_max = Point3(max(xs), max(ys), max(zs))

    n = float(len(vertices))
    cx = sum(xs) / n
    cy = sum(ys) / n
    cz = sum(zs) / n
    centroid = Point3(cx, cy, cz)
    return BoundingBox(bb_min, bb_max), centroid
