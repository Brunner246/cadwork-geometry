import math
import pytest

from cadwork_geometry import Vector3, Point3, Matrix3


TOL = 1e-9


def test_vector_arithmetic_and_ops():
    v1 = Vector3(1, 2, 3)
    v2 = Vector3(-1, 0, 4)

    v_add = v1 + v2
    v_sub = v1 - v2
    v_neg = -v1

    assert v_add.is_close(Vector3(0, 2, 7), tol=TOL)
    assert v_sub.is_close(Vector3(2, 2, -1), tol=TOL)
    assert v_neg.is_close(Vector3(-1, -2, -3), tol=TOL)

    assert v1.dot(v2) == pytest.approx(11.0, abs=TOL)  # 1*-1 + 2*0 + 3*4 = 11
    cross = v1.cross(v2)  # (2*4 - 3*0, 3*-1 - 1*4, 1*0 - 2*-1) = (8, -7, 2)
    assert cross.is_close(Vector3(8, -7, 2), tol=TOL)

    n = v1.norm()
    assert n == pytest.approx(math.sqrt(14), abs=TOL)
    vn = v1.normalized()
    assert vn.norm() == pytest.approx(1.0, abs=TOL)
    assert vn.is_close(v1 / n, tol=TOL)

    # Scalar operations
    assert (2 * v1).is_close(Vector3(2, 4, 6), tol=TOL)
    assert (v1 / 2).is_close(Vector3(0.5, 1.0, 1.5), tol=TOL)


def test_point_and_vector_operations():
    p = Point3(1.0, 1.0, 1.0)
    v = Vector3(2.0, -1.0, 0.5)

    p_translated = p + v
    assert isinstance(p_translated, Point3)
    back_vec = p_translated - p
    assert isinstance(back_vec, Vector3)
    assert back_vec.is_close(v, tol=TOL)

    # point - vector
    p2 = p_translated - v
    assert p2.x == pytest.approx(p.x, abs=TOL)
    assert p2.y == pytest.approx(p.y, abs=TOL)
    assert p2.z == pytest.approx(p.z, abs=TOL)


def test_matrix_identity_and_from_columns():
    I = Matrix3(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    # Identity properties
    assert I.transpose() == I
    assert I.determinant() == pytest.approx(1.0, abs=TOL)
    assert I.is_orthonormal(tol=TOL)

    v = Vector3(3.0, -2.0, 5.0)
    assert (I @ v).is_close(v, tol=TOL)

    # From columns (right-handed standard basis)
    x = Vector3(1, 0, 0)
    y = Vector3(0, 1, 0)
    z = Vector3(0, 0, 1)
    R = Matrix3.from_columns(x, y, z)
    assert R.is_orthonormal(tol=TOL)
    # Check columns readback
    xr, yr, zr = R.columns()
    assert xr.is_close(x, tol=TOL)
    assert yr.is_close(y, tol=TOL)
    assert zr.is_close(z, tol=TOL)
