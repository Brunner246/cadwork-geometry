from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Tuple

from .geometry_utils import _EPS

@dataclass(frozen=True, slots=True)
class Vector3:
    x: float
    y: float
    z: float

    def __init__(self, x: float, y: float, z: float) -> None:
        object.__setattr__(self, "x", float(x))
        object.__setattr__(self, "y", float(y))
        object.__setattr__(self, "z", float(z))

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.z

    def __repr__(self) -> str:
        return f"Vector3(x={self.x:.6g}, y={self.y:.6g}, z={self.z:.6g})"

    def __add__(self, other: Vector3) -> Vector3:
        if not isinstance(other, Vector3):
            return NotImplemented
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vector3) -> Vector3:
        if not isinstance(other, Vector3):
            return NotImplemented
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> Vector3:
        return Vector3(-self.x, -self.y, -self.z)

    def __mul__(self, scalar: float) -> Vector3:
        if isinstance(scalar, (int, float)):
            return Vector3(self.x * float(scalar), self.y * float(scalar), self.z * float(scalar))
        return NotImplemented

    def __rmul__(self, scalar: float) -> Vector3:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> Vector3:
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        s = float(scalar)
        if abs(s) < _EPS:
            raise ZeroDivisionError("Division by zero in Vector3.__truediv__.")
        return Vector3(self.x / s, self.y / s, self.z / s)

    def dot(self, other: Vector3) -> float:
        if not isinstance(other, Vector3):
            raise TypeError("dot expects a Vector3.")
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vector3) -> Vector3:
        if not isinstance(other, Vector3):
            raise TypeError("cross expects a Vector3.")
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def norm(self) -> float:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self, *, tol: float = 1e-12) -> Vector3:
        n = self.norm()
        if n <= tol:
            raise ValueError("Cannot normalize a near-zero vector.")
        return self / n

    def is_close(self, other: Vector3, *, tol: float = 1e-9) -> bool:
        return (
            abs(self.x - other.x) <= tol
            and abs(self.y - other.y) <= tol
            and abs(self.z - other.z) <= tol
        )

    def to_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z

