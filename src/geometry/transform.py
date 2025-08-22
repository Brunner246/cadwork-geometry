from __future__ import annotations

from dataclasses import dataclass

from .matrix3 import Matrix3
from .vector3 import Vector3
from .point3 import Point3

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

    def relative_to(self, parent: Transform3D) -> Transform3D:
        """
        Express this frame in the coordinate system of 'parent'.
        Returns T_parent_from_self such that: p_parent = T_parent_from_self @ p_self.
        """
        return parent.inverse() @ self

    def apply_to_point_local(self, p_local: Point3) -> Point3:
        return self.local_point_to_world(p_local)

    def apply_to_vector_local(self, v_local: Vector3) -> Vector3:
        return self.local_vector_to_world(v_local)
