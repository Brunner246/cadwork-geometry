from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from .geometry_utils import _ensure_floats
from .vector3 import Vector3


@dataclass(frozen=True, slots=True)
class Point3:
    """
    Immutable 3D point.
    Only meaningful operations are:
    - point + vector -> point
    - point - vector -> point
    - point - point -> vector
    """
    x: float = field(metadata={"unit": "length", "description": "X coordinate"})
    y: float = field(metadata={"unit": "length", "description": "Y coordinate"})
    z: float = field(metadata={"unit": "length", "description": "Z coordinate"})

    def __init__(self, x: float, y: float, z: float) -> None:
        x, y, z = _ensure_floats((x, y, z))
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "z", z)

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.z

    def __repr__(self) -> str:
        return f"Point3(x={self.x:.6g}, y={self.y:.6g}, z={self.z:.6g})"

    def __add__(self, v: Vector3) -> Point3:
        if not isinstance(v, Vector3):
            return NotImplemented
        return Point3(self.x + v.x, self.y + v.y, self.z + v.z)

    def __sub__(self, other: Point3 | Vector3) -> Vector3 | Point3:
        if isinstance(other, Point3):
            return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
        if isinstance(other, Vector3):
            return Point3(self.x - other.x, self.y - other.y, self.z - other.z)
        return NotImplemented

    def distance(self, other: Point3) -> float:
        if not isinstance(other, Point3):
            raise TypeError("distance expects a Point3.")
        d = Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
        return d.norm()

    def translate(self, v: Vector3) -> Point3:
        return self + v

    def to_vector(self) -> Vector3:
        return Vector3(self.x, self.y, self.z)

    def to_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z