from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .vector3 import Vector3
from .point3 import Point3

_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class Matrix3:
    """
    Simple immutable 3x3 matrix.
    Stored as row-major entries m_ij with i=row, j=column.

    For rotation matrices we follow the convention:
    - The columns are the basis (X, Y, Z) axes expressed in world coordinates.
    - For a local vector v_l, world v_w = R @ v_l.
    """
    m00: float; m01: float; m02: float
    m10: float; m11: float; m12: float
    m20: float; m21: float; m22: float

    def __iter__(self):
        # rows
        yield self.m00, self.m01, self.m02
        yield self.m10, self.m11, self.m12
        yield self.m20, self.m21, self.m22

    def __repr__(self) -> str:
        return (
            f"Matrix3([{self.m00:.6g}, {self.m01:.6g}, {self.m02:.6g}]; "
            f"[{self.m10:.6g}, {self.m11:.6g}, {self.m12:.6g}]; "
            f"[{self.m20:.6g}, {self.m21:.6g}, {self.m22:.6g}])"
        )

    # Construction helpers
    @staticmethod
    def from_columns(x_axis: Vector3, y_axis: Vector3, z_axis: Vector3) -> Matrix3:
        # Columns = axes; rows assemble accordingly
        return Matrix3(
            x_axis.x, y_axis.x, z_axis.x,
            x_axis.y, y_axis.y, z_axis.y,
            x_axis.z, y_axis.z, z_axis.z,
        )

    def columns(self) -> Tuple[Vector3, Vector3, Vector3]:
        """Return (x_axis, y_axis, z_axis) as column vectors."""
        x = Vector3(self.m00, self.m10, self.m20)
        y = Vector3(self.m01, self.m11, self.m21)
        z = Vector3(self.m02, self.m12, self.m22)
        return x, y, z

    # Linear algebra
    def __matmul__(self, other: Matrix3 | Vector3) -> Matrix3 | Vector3:
        if isinstance(other, Matrix3):
            # Matrix multiplication: self @ other
            a = self
            b = other
            # X axis is m00, m10, m20; Y axis is m01, m11, m21; Z axis is m02, m12, m22
            return Matrix3(
                a.m00 * b.m00 + a.m01 * b.m10 + a.m02 * b.m20,
                a.m00 * b.m01 + a.m01 * b.m11 + a.m02 * b.m21,
                a.m00 * b.m02 + a.m01 * b.m12 + a.m02 * b.m22,

                a.m10 * b.m00 + a.m11 * b.m10 + a.m12 * b.m20,
                a.m10 * b.m01 + a.m11 * b.m11 + a.m12 * b.m21,
                a.m10 * b.m02 + a.m11 * b.m12 + a.m12 * b.m22,

                a.m20 * b.m00 + a.m21 * b.m10 + a.m22 * b.m20,
                a.m20 * b.m01 + a.m21 * b.m11 + a.m22 * b.m21,
                a.m20 * b.m02 + a.m21 * b.m12 + a.m22 * b.m22,
            )
        if isinstance(other, Vector3):
            a = self
            return Vector3(
                a.m00 * other.x + a.m01 * other.y + a.m02 * other.z,  # Dot product with first row
                a.m10 * other.x + a.m11 * other.y + a.m12 * other.z,  # Dot product with second row
                a.m20 * other.x + a.m21 * other.y + a.m22 * other.z,  # Dot product with third row
            )
        return NotImplemented

    def transpose(self) -> Matrix3:
        return Matrix3(
            self.m00, self.m10, self.m20,
            self.m01, self.m11, self.m21,
            self.m02, self.m12, self.m22,
        )

    def determinant(self) -> float:
        """
        Return the scalar determinant of this 3x3 matrix.

        What it's used for:
        - Detects orientation/handedness of rotation matrices: ≈+1 for proper (right‑handed) rotations,
          ≈−1 for improper rotations with reflection.
        - Measures volume scaling of the linear map: |det| is the factor by which volumes are scaled.
        - Tests invertibility: det == 0 indicates a singular (non-invertible) matrix.

        In this library:
        - Rotation matrices representing axis systems are expected to have det ≈ +1.
          This helps validate orthonormal, right‑handed frames (see is_orthonormal).
        - Validation often compares the determinant to 1 within a tolerance to avoid accepting mirrored frames.

        Note:
        - Use a numerical tolerance when comparing against 0 or 1 due to floating‑point rounding.
        """

        return (
                self.m00 * (self.m11 * self.m22 - self.m12 * self.m21)
                - self.m01 * (self.m10 * self.m22 - self.m12 * self.m20)
                + self.m02 * (self.m10 * self.m21 - self.m11 * self.m20)
        )

    def is_orthonormal(self, *, tol: float = 1e-9) -> bool:
        """
        Check whether the matrix’s column vectors form an orthonormal basis.

        Orthonormal means:
        - Orthogonal: every pair of distinct vectors is perpendicular (dot product is zero).
        - Normalized: each vector has unit length (norm equals 1).

        Practical implications:
        - In 3D, an orthonormal set of columns describes a rotation basis (no scaling or shear).
        - A right‑handed, proper rotation has determinant ≈ +1; this method verifies that as well.
        - The tol parameter specifies the numerical tolerance for floating‑point checks.
        """

        x, y, z = self.columns()
        # Unit lengths
        if abs(x.norm() - 1.0) > tol:
            return False
        if abs(y.norm() - 1.0) > tol:
            return False
        if abs(z.norm() - 1.0) > tol:
            return False
        # Orthogonality
        if abs(x.dot(y)) > tol or abs(x.dot(z)) > tol or abs(y.dot(z)) > tol:
            return False
        # Right-handed (determinant +1)
        det = self.determinant()
        return abs(det - 1.0) <= tol


@dataclass(frozen=True, slots=True)
class Transform3D:
    """
    Rigid transform representing an Axis System (frame) in World coordinates.

    Convention:
    - R is a rotation matrix whose columns are the local X, Y, Z axes expressed in World.
    - t is the World position of the origin (translation).
    - For a local vector v_l, v_w = R @ v_l
    - For a local point  p_l, p_w = R @ p_l + t
    - Inverse:
        v_l = R^T @ v_w
        p_l = R^T @ (p_w - t)
    """
    R: Matrix3
    t: Vector3  # world translation of local origin

    # Construction
    @staticmethod
    def identity() -> Transform3D:
        return Transform3D(
            Matrix3(
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            ),
            Vector3(0.0, 0.0, 0.0),
        )

    @staticmethod
    def from_axes(origin: Point3,
                  x_axis: Vector3,
                  y_axis: Vector3,
                  z_axis: Vector3 | None = None,
                  *,
                  # marks the end of positional arguments and the start of keyword-only arguments. All parameters after * must be specified by name
                  normalize: bool = True,
                  validate: bool = True,
                  tol: float = 1e-9,
                  ) -> Transform3D:
        """
        Build a frame from origin and three (or two) axes following a right-handed rule.

        If normalize=True, axes are orthonormalized (Gram-Schmidt on X,Y; Z = X×Y).
        If z_axis is provided and validate=True, the handedness is checked: (X×Y)·Z > 0.
        """
        x = x_axis
        y = y_axis
        z = z_axis

        if validate and z is not None:
            if x.cross(y).dot(z) <= 0.0 + tol:
                raise ValueError("Provided axes do not follow a right-handed rule (X×Y)·Z must be > 0.")

        if normalize:
            x_n = x.normalized(tol=tol)
            y_orth = y - x_n * x_n.dot(y)
            y_n = y_orth.normalized(tol=tol)
            z_n = x_n.cross(y_n)
            # If a z_axis is provided and it's opposite in direction, flip Y and Z to match right-handedness.
            if z is not None and z_n.dot(z) < 0.0:
                y_n = -y_n
                z_n = -z_n
            R = Matrix3.from_columns(x_n, y_n, z_n)
        else:
            R = Matrix3.from_columns(x, y, z if z is not None else x.cross(y))

        if validate and not R.is_orthonormal(tol=tol):
            raise ValueError("Axes must be orthonormal and right-handed.")

        t = origin.to_vector()
        return Transform3D(R, t)

    # Accessors
    @property
    def origin(self) -> Point3:
        return Point3(self.t.x, self.t.y, self.t.z)

    @property
    def axes(self) -> tuple[Vector3, Vector3, Vector3]:
        return self.R.columns()

    # Transformations
    def local_point_to_world(self, p_local: Point3) -> Point3:
        v_local = p_local.to_vector()
        v_world = self.R @ v_local
        w = v_world + self.t
        return Point3(w.x, w.y, w.z)

    def world_point_to_local(self, p_world: Point3) -> Point3:
        v_world = p_world.to_vector()
        v_local = self.R.transpose() @ (v_world - self.t)
        return Point3(v_local.x, v_local.y, v_local.z)

    def local_vector_to_world(self, v_local: Vector3) -> Vector3:
        return self.R @ v_local

    def world_vector_to_local(self, v_world: Vector3) -> Vector3:
        return self.R.transpose() @ v_world

    # Inverse and composition
    def inverse(self) -> Transform3D:
        Rt = self.R.transpose()
        t_inv = Rt @ (-self.t)
        return Transform3D(Rt, t_inv)

    def __matmul__(self, other: Transform3D) -> Transform3D:
        """
        Compose transforms: self @ other means apply 'other' first, then 'self'.
        Result maps from other's local to self's world.
        """
        R = self.R @ other.R
        t = self.R @ other.t + self.t
        return Transform3D(R, t)

    # Relative transforms
    def relative_to(self, parent: Transform3D) -> Transform3D:
        """
        Express this frame in the coordinate system of 'parent'.
        Returns T_parent_from_self such that: p_parent = T_parent_from_self @ p_self.
        """
        return parent.inverse() @ self

    # Apply to primitives using function-call style (optional convenience)
    def apply_to_point_local(self, p_local: Point3) -> Point3:
        return self.local_point_to_world(p_local)

    def apply_to_vector_local(self, v_local: Vector3) -> Vector3:
        return self.local_vector_to_world(v_local)
