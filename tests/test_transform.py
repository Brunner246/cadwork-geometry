import pytest

from cadwork_geometry import Vector3, Point3, Transform3D

TOL = 1e-9


def assert_vec_close(a: Vector3, b: Vector3, tol: float = TOL):
    assert a.x == pytest.approx(b.x, abs=tol)
    assert a.y == pytest.approx(b.y, abs=tol)
    assert a.z == pytest.approx(b.z, abs=tol)


def assert_pt_close(a: Point3, b: Point3, tol: float = TOL):
    assert a.x == pytest.approx(b.x, abs=tol)
    assert a.y == pytest.approx(b.y, abs=tol)
    assert a.z == pytest.approx(b.z, abs=tol)


def test_identity_transform():
    T = Transform3D.identity()
    p = Point3(1.2, -3.4, 5.6)
    v = Vector3(-7.8, 9.1, -2.3)
    assert_pt_close(T.local_point_to_world(p), p)
    assert_pt_close(T.world_point_to_local(p), p)
    assert_vec_close(T.local_vector_to_world(v), v)
    assert_vec_close(T.world_vector_to_local(v), v)


def test_local_world_point_roundtrip():
    origin = Point3(1.0, 2.0, 3.0)
    # 90deg rotation about Z: x'=(0,1,0), y'=(-1,0,0), z'=(0,0,1)
    T = Transform3D.from_axes(
        origin=origin,
        x_axis=Vector3(0, 1, 0),
        y_axis=Vector3(-1, 0, 0),
        z_axis=Vector3(0, 0, 1),
    )
    p_local = Point3(0.5, -2.0, 1.0)
    p_world = T.local_point_to_world(p_local)
    p_back = T.world_point_to_local(p_world)
    assert_pt_close(p_back, p_local)


def test_vectors_translation_invariance_via_point_differences():
    origin = Point3(10.0, -5.0, 2.0)
    # Pure translation with identity axes
    T = Transform3D.from_axes(
        origin=origin,
        x_axis=Vector3(1, 0, 0),
        y_axis=Vector3(0, 1, 0),
        z_axis=Vector3(0, 0, 1)
    )
    p1_l = Point3(0.0, 0.0, 0.0)
    p2_l = Point3(1.0, 2.0, 3.0)
    # Difference in world equals rotated local difference
    v_diff_world = T.local_point_to_world(p2_l) - T.local_point_to_world(p1_l)
    v_rot_local = T.local_vector_to_world(p2_l - p1_l)
    assert_vec_close(v_diff_world, v_rot_local)


def test_inverse_transform():
    T = Transform3D.from_axes(
        origin=Point3(2.0, -1.0, 3.5),
        x_axis=Vector3(0, 1, 0),
        y_axis=Vector3(-1, 0, 0),
        z_axis=Vector3(0, 0, 1),
    )
    T_inv = T.inverse()

    # Composition should be identity
    I = T @ T_inv
    p = Point3(3.0, 4.0, 5.0)
    v = Vector3(6.0, -7.0, 8.0)
    assert_pt_close(I.local_point_to_world(p), p)
    assert_vec_close(I.local_vector_to_world(v), v)

    # Roundtrip conversions
    p_world = T.local_point_to_world(p)
    p_back = T.world_point_to_local(p_world)
    assert_pt_close(p_back, p)
    v_world = T.local_vector_to_world(v)
    v_back = T.world_vector_to_local(v_world)
    assert_vec_close(v_back, v)


def test_composition_semantics():
    # A: rotate 90° about Z at origin
    A = Transform3D.from_axes(
        origin=Point3(0, 0, 0),
        x_axis=Vector3(0, 1, 0),
        y_axis=Vector3(-1, 0, 0),
        z_axis=Vector3(0, 0, 1),
    )
    # B: translate by (1,2,3)
    B = Transform3D.from_axes(
        origin=Point3(1, 2, 3),
        x_axis=Vector3(1, 0, 0),
        y_axis=Vector3(0, 1, 0),
        z_axis=Vector3(0, 0, 1),
    )

    # Apply B then A == A @ B
    p = Point3(0.5, -1.0, 2.0)
    p_seq = A.local_point_to_world(B.local_point_to_world(p))
    p_comp = (A @ B).local_point_to_world(p)
    assert_pt_close(p_seq, p_comp)


def test_relative_to_parent_child():
    Parent = Transform3D.from_axes(
        origin=Point3(1.0, 2.0, 3.0),
        x_axis=Vector3(1, 0, 0),
        y_axis=Vector3(0, 1, 0),
        z_axis=Vector3(0, 0, 1),
    )
    Child = Transform3D.from_axes(
        origin=Point3(2.0, 4.0, 6.0),
        x_axis=Vector3(0, 1, 0),
        y_axis=Vector3(-1, 0, 0),
        z_axis=Vector3(0, 0, 1),
    )

    T_parent_from_child = Child.relative_to(Parent)

    p_child = Point3(0.3, -0.4, 0.5)
    # Transform to world then to parent-local
    direct = Parent.world_point_to_local(Child.local_point_to_world(p_child))
    # Using the relative transform (its "world" is parent-local)
    via_rel = T_parent_from_child.local_point_to_world(p_child)
    assert_pt_close(direct, via_rel)


def test_from_axes_right_handed_enforced():
    # x × y = +z. If we pass z as negative, validation should fail.
    with pytest.raises(ValueError):
        Transform3D.from_axes(
            origin=Point3(0, 0, 0),
            x_axis=Vector3(1, 0, 0),
            y_axis=Vector3(0, 1, 0),
            z_axis=Vector3(0, 0, -1),
            validate=True,
        )


def test_from_axes_orthonormalization_with_gram_schmidt():
    # Provide non-orthonormal but spanning axes: x=(1,0,0), y=(1,1,0)
    T = Transform3D.from_axes(
        origin=Point3(0, 0, 0),
        x_axis=Vector3(1, 0, 0),
        y_axis=Vector3(1, 1, 0),
        z_axis=None,
        normalize=True,
        validate=True,
    )
    x, y, z = T.axes
    # Expect standard basis after Gram-Schmidt
    assert_vec_close(x, Vector3(1, 0, 0))
    assert_vec_close(y, Vector3(0, 1, 0))
    assert_vec_close(z, Vector3(0, 0, 1))

    # Confirm orthonormality and right-handedness via Matrix3
    assert T.R.is_orthonormal(tol=TOL)
    assert T.R.determinant() == pytest.approx(1.0, abs=TOL)
