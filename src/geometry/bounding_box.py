from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .point3 import Point3
from .vector3 import Vector3


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """
    Immutable axis-aligned bounding box (AABB) in 3D defined by min and max points.

    Invariants:
    - min.x <= max.x, min.y <= max.y, min.z <= max.z
    """
    min: Point3
    max: Point3

    def __post_init__(self) -> None:
        # Enforce ordering of min/max per component
        xmin = self.min.x if self.min.x <= self.max.x else self.max.x
        ymin = self.min.y if self.min.y <= self.max.y else self.max.y
        zmin = self.min.z if self.min.z <= self.max.z else self.max.z
        xmax = self.max.x if self.max.x >= self.min.x else self.min.x
        ymax = self.max.y if self.max.y >= self.min.y else self.min.y
        zmax = self.max.z if self.max.z >= self.min.z else self.min.z
        if (xmin, ymin, zmin) != (self.min.x, self.min.y, self.min.z) or (xmax, ymax, zmax) != (self.max.x, self.max.y, self.max.z):
            object.__setattr__(self, "min", Point3(xmin, ymin, zmin))
            object.__setattr__(self, "max", Point3(xmax, ymax, zmax))

    def __repr__(self) -> str:
        return f"BoundingBox(min={self.min}, max={self.max})"

    # Constructors
    @staticmethod
    def from_points(points: Iterable[Point3]) -> BoundingBox:
        """
        Create a bounding box that encloses all given points.
        If the iterable is empty, returns a degenerate box at origin.
        """
        it = list(points)
        if not it:
            zero = Point3(0.0, 0.0, 0.0)
            return BoundingBox(zero, zero)
        xs = [p.x for p in it]
        ys = [p.y for p in it]
        zs = [p.z for p in it]
        return BoundingBox(Point3(min(xs), min(ys), min(zs)), Point3(max(xs), max(ys), max(zs)))

    @staticmethod
    def from_center_size(center: Point3, size: Vector3 | Sequence[float]) -> BoundingBox:
        """
        Build a box from center and size (width, height, depth).
        Size components must be non-negative.
        """
        if isinstance(size, Vector3):
            sx, sy, sz = abs(size.x), abs(size.y), abs(size.z)
        else:
            sx, sy, sz = (float(size[0]), float(size[1]), float(size[2]))
            sx, sy, sz = abs(sx), abs(sy), abs(sz)
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        mn = Point3(center.x - hx, center.y - hy, center.z - hz)
        mx = Point3(center.x + hx, center.y + hy, center.z + hz)
        return BoundingBox(mn, mx)

    # Basic properties
    @property
    def width(self) -> float:
        return self.max.x - self.min.x

    @property
    def height(self) -> float:
        return self.max.y - self.min.y

    @property
    def depth(self) -> float:
        return self.max.z - self.min.z

    @property
    def size(self) -> Vector3:
        return Vector3(self.width, self.height, self.depth)

    @property
    def center(self) -> Point3:
        return Point3(
            0.5 * (self.min.x + self.max.x),
            0.5 * (self.min.y + self.max.y),
            0.5 * (self.min.z + self.max.z),
        )

    def volume(self) -> float:
        return self.width * self.height * self.depth

    def is_degenerate(self, *, tol: float = 0.0) -> bool:
        """True if any dimension is <= tol."""
        return self.width <= tol or self.height <= tol or self.depth <= tol

    # Queries
    def contains_point(self, p: Point3, *, tol: float = 0.0) -> bool:
        return (
            (self.min.x - tol) <= p.x <= (self.max.x + tol)
            and (self.min.y - tol) <= p.y <= (self.max.y + tol)
            and (self.min.z - tol) <= p.z <= (self.max.z + tol)
        )

    def contains_box(self, other: BoundingBox, *, tol: float = 0.0) -> bool:
        return (
            (self.min.x - tol) <= other.min.x
            and (self.min.y - tol) <= other.min.y
            and (self.min.z - tol) <= other.min.z
            and other.max.x <= (self.max.x + tol)
            and other.max.y <= (self.max.y + tol)
            and other.max.z <= (self.max.z + tol)
        )

    def intersects(self, other: BoundingBox, *, tol: float = 0.0) -> bool:
        """Axis-aligned interval overlap test on all three axes."""
        return not (
            other.max.x < self.min.x - tol or other.min.x > self.max.x + tol
            or other.max.y < self.min.y - tol or other.min.y > self.max.y + tol
            or other.max.z < self.min.z - tol or other.min.z > self.max.z + tol
        )

    # Operations producing new boxes
    def union_with_point(self, p: Point3) -> BoundingBox:
        return BoundingBox(
            Point3(min(self.min.x, p.x), min(self.min.y, p.y), min(self.min.z, p.z)),
            Point3(max(self.max.x, p.x), max(self.max.y, p.y), max(self.max.z, p.z)),
        )

    def union_with_box(self, other: BoundingBox) -> BoundingBox:
        return BoundingBox(
            Point3(min(self.min.x, other.min.x), min(self.min.y, other.min.y), min(self.min.z, other.min.z)),
            Point3(max(self.max.x, other.max.x), max(self.max.y, other.max.y), max(self.max.z, other.max.z)),
        )

    def expanded(self, dx: float, dy: float, dz: float) -> BoundingBox:
        """
        Expand the box by dx, dy, dz in all directions (negative values will shrink, but not invert).
        """
        hx, hy, hz = float(dx), float(dy), float(dz)
        return BoundingBox(
            Point3(self.min.x - hx, self.min.y - hy, self.min.z - hz),
            Point3(self.max.x + hx, self.max.y + hy, self.max.z + hz),
        )

    def to_tuple(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (self.min.x, self.min.y, self.min.z), (self.max.x, self.max.y, self.max.z)
