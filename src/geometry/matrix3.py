from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .vector3 import Vector3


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

