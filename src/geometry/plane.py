from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .geometry_utils import _EPS
from .point3 import Point3
from .transform import Transform3D
from .vector3 import Vector3


@dataclass(frozen=True, slots=True)
class Plane:
    """
    Immutable plane represented by the normalized equation:

        n · x + d = 0

    where:
      - n is a unit-length normal vector (|n| = 1),
      - d is the scalar offset.


    - (a, b, c) are the components of a normal vector n to the plane
    - d is the signed distance from the origin to the plane along the normal direction

    This canonical form is convenient for distance, projection and intersections.
    """
    unit_normal: Vector3  # n
    d: float    # offset

    def __init__(self, normal: Vector3, d: float, *, normalize: bool = True, tol: float = 1e-12) -> None:
        if not isinstance(normal, Vector3):
            raise TypeError("normal must be a Vector3.")
        length = normal.norm()
        if normalize:
            if length <= tol:
                raise ValueError("Plane normal is near zero; cannot normalize.")
            n_unit = normal / length
            d_scaled = float(d) / length
        else:
            # Trust the input; optionally enforce unit length if desired by caller
            n_unit = Vector3(float(normal.x), float(normal.y), float(normal.z))
            d_scaled = float(d)
        object.__setattr__(self, "n", n_unit)
        object.__setattr__(self, "d", d_scaled)

    def __repr__(self) -> str:
        return f"Plane(n={self.unit_normal}, d={self.d:.6g})"

    # Constructors
    @staticmethod
    def from_point_normal(point: Point3, normal: Vector3, *, normalize: bool = True, tol: float = 1e-12) -> Plane:
        """
        Build plane through 'point' with given 'normal'.
        If normalize=True, normal is normalized and d adjusted accordingly.
        """
        if normalize:
            ln = normal.norm()
            if ln <= tol:
                raise ValueError("Plane normal is near zero; cannot normalize.")
            n_unit = normal / ln
            d = -n_unit.dot(point.to_vector())
            return Plane(n_unit, d, normalize=False)
        else:
            d = -normal.dot(point.to_vector())
            return Plane(normal, d, normalize=False)

    @staticmethod
    def from_points(p1: Point3, p2: Point3, p3: Point3, *, tol: float = 1e-12) -> Plane:
        """
        Build plane from three non-collinear points (p1, p2, p3).
        The points define (p2 - p1) × (p3 - p1) as normal direction.
        """
        v1 = p2 - p1
        v2 = p3 - p1
        if not isinstance(v1, Vector3) or not isinstance(v2, Vector3):
            raise TypeError("Subtraction of points must produce vectors.")
        n = v1.cross(v2)
        if n.norm() <= tol:
            raise ValueError("Points are collinear or degenerate; cannot define a unique plane.")
        return Plane.from_point_normal(p1, n, normalize=True, tol=tol)

    # Basic queries
    def coefficients(self) -> tuple[float, float, float, float]:
        """Return (a, b, c, d) so that a x + b y + c z + d = 0."""
        return self.unit_normal.x, self.unit_normal.y, self.unit_normal.z, self.d

    @property
    def point(self) -> Point3:
        """
        Return one specific point on the plane: the closest point to the origin,
        which is -d * n (since n is unit).
        """
        return Point3(-self.d * self.unit_normal.x, -self.d * self.unit_normal.y, -self.d * self.unit_normal.z)

    def signed_distance(self, p: Point3) -> float:
        """Signed distance from point to plane: n·p + d, positive on the normal side."""
        return self.unit_normal.dot(p.to_vector()) + self.d

    def distance(self, p: Point3) -> float:
        """Absolute distance from point to plane."""
        return abs(self.signed_distance(p))

    def contains_point(self, p: Point3, *, tol: float = 1e-9) -> bool:
        """Check if |n·p + d| <= tol."""
        return abs(self.signed_distance(p)) <= tol

    def project_point(self, p: Point3) -> Point3:
        """Orthogonally project point onto plane."""
        s = self.signed_distance(p)
        return p - s * self.unit_normal

    def reflect_point(self, p: Point3) -> Point3:
        """Mirror a point across the plane."""
        s = self.signed_distance(p)
        return p - 2.0 * s * self.unit_normal

    def flip(self) -> Plane:
        """Return the same geometric plane with inverted normal."""
        return Plane(-self.unit_normal, -self.d, normalize=False)

    # Relations
    def is_parallel(self, other: Plane, *, tol: float = 1e-9) -> bool:
        """
        Two planes are parallel if their normals are parallel (equal or opposite).
        For unit normals, |n·m| ≈ 1 indicates parallelism.
        """
        if not isinstance(other, Plane):
            raise TypeError("is_parallel expects a Plane.")
        return abs(abs(self.unit_normal.dot(other.unit_normal)) - 1.0) <= tol

    def is_coplanar(self, other: Plane, *, tol: float = 1e-9) -> bool:
        """
        Two planes are coplanar if they are parallel and their offset matches.
        """
        if not self.is_parallel(other, tol=tol):
            return False
        # If normals point in same direction, d must match; otherwise d must be opposite.
        if self.unit_normal.dot(other.unit_normal) >= 0.0:
            return abs(self.d - other.d) <= tol
        return abs(self.d + other.d) <= tol

    def is_close(self, other: Plane, *, tol: float = 1e-9) -> bool:
        """
        Stronger check: same orientation (normals close) and same offset.
        """
        if not isinstance(other, Plane):
            return False
        # Normals close (same direction)
        if abs(self.unit_normal.dot(other.unit_normal) - 1.0) > tol:
            return False
        return abs(self.d - other.d) <= tol

    # Intersections
    def intersect_line(self, p0: Point3, direction: Vector3, *, tol: float = 1e-12) -> Optional[tuple[Point3, float]]:
        """
        Intersect a parametric line L(t) = p0 + t * direction with the plane.
        Returns (point, t) or None if parallel (no unique intersection).
        """
        denom = self.unit_normal.dot(direction)
        if abs(denom) <= tol:
            return None  # Parallel or contained line; treat as no unique intersection
        t = -(self.unit_normal.dot(p0.to_vector()) + self.d) / denom
        pt = p0 + direction * t
        return pt, t

    def intersect_segment(self, a: Point3, b: Point3, *, include_endpoints: bool = True, tol: float = 1e-12) -> Optional[Point3]:
        """
        Intersect a segment [a, b] with the plane.
        Returns intersection point if it lies within the segment bounds.
        """
        dir_ab = b - a
        if not isinstance(dir_ab, Vector3):
            raise TypeError("Point subtraction must yield a Vector3.")
        result = self.intersect_line(a, dir_ab, tol=tol)
        if result is None:
            # If both endpoints lie on the plane and include_endpoints, return 'a' as representative.
            if include_endpoints and self.contains_point(a, tol=tol) and self.contains_point(b, tol=tol):
                return a
            return None
        pt, t = result
        if include_endpoints:
            if -tol <= t <= 1.0 + tol:
                return pt
        else:
            if tol < t < 1.0 - tol:
                return pt
        return None

    # Transformations
    def transformed(self, T: Transform3D) -> Plane:
        """
        Apply a rigid transform to the plane (mapping its points to world).
        For x_w = R x + t, the transformed plane satisfies:
            n_w = R n
            d_w = d - n_w · t
        """
        n_w = T.local_vector_to_world(self.unit_normal)
        d_w = self.d - n_w.dot(T.t)
        return Plane(n_w, d_w, normalize=True)
