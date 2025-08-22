import pytest

from cadwork_geometry import Plane, Point3, Vector3, Transform3D

TOL = 1e-9


def test_plane_from_point_normal_and_distance_projection_reflect():
    p0 = Point3(0.0, 0.0, 0.0)
    n = Vector3(0.0, 0.0, 1.0)
    pl = Plane.from_point_normal(p0, n)

    p = Point3(1.0, 2.0, 3.0)
    assert pl.signed_distance(p) == pytest.approx(3.0, abs=TOL)
    assert pl.distance(Point3(1.0, 2.0, -3.0)) == pytest.approx(3.0, abs=TOL)

    proj = pl.project_point(p)
    assert proj.x == pytest.approx(1.0, abs=TOL)
    assert proj.y == pytest.approx(2.0, abs=TOL)
    assert proj.z == pytest.approx(0.0, abs=TOL)

    refl = pl.reflect_point(p)
    assert refl.x == pytest.approx(1.0, abs=TOL)
    assert refl.y == pytest.approx(2.0, abs=TOL)
    assert refl.z == pytest.approx(-3.0, abs=TOL)

    assert pl.contains_point(Point3(0.0, 0.0, 0.0), tol=TOL)
    assert not pl.contains_point(Point3(0.0, 0.0, 1.0), tol=TOL)


def test_plane_from_three_points():
    p1 = Point3(0.0, 0.0, 0.0)
    p2 = Point3(1.0, 0.0, 0.0)
    p3 = Point3(0.0, 1.0, 0.0)
    pl = Plane.from_points(p1, p2, p3)

    # Normal should be along +Z for (p2 - p1) x (p3 - p1)
    assert abs(pl.unit_normal.dot(Vector3(0.0, 0.0, 1.0)) - 1.0) <= TOL
    assert pl.contains_point(Point3(0.2, 0.3, 0.0), tol=TOL)


def test_plane_intersections():
    pl = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, 1))

    # Line crossing the plane
    p0 = Point3(0, 0, -1)
    d = Vector3(0, 0, 1)
    res = pl.intersect_line(p0, d)
    assert res is not None
    pt, t = res
    assert t == pytest.approx(1.0, abs=TOL)
    assert pt.x == pytest.approx(0.0, abs=TOL)
    assert pt.y == pytest.approx(0.0, abs=TOL)
    assert pt.z == pytest.approx(0.0, abs=TOL)

    # Segment crossing
    a = Point3(0, 0, -1)
    b = Point3(0, 0, 2)
    ps = pl.intersect_segment(a, b, include_endpoints=True)
    assert ps is not None
    assert ps.z == pytest.approx(0.0, abs=TOL)

    # Parallel line: no unique intersection
    p0_par = Point3(0, 0, 1)
    d_par = Vector3(1, 0, 0)
    assert pl.intersect_line(p0_par, d_par) is None

    # Segment entirely in plane: returns 'a' if include_endpoints=True, else None
    a2 = Point3(0.0, 0.0, 0.0)
    b2 = Point3(1.0, 1.0, 0.0)
    assert pl.intersect_segment(a2, b2, include_endpoints=True) == a2
    assert pl.intersect_segment(a2, b2, include_endpoints=False) is None


def test_parallel_coplanar_and_close():
    base = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, 1))
    same_dir = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, 1))
    opp_dir = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, -1))
    shifted = Plane.from_point_normal(Point3(0, 0, 1), Vector3(0, 0, 1))

    assert base.is_parallel(same_dir, tol=TOL)
    assert base.is_parallel(opp_dir, tol=TOL)
    assert base.is_parallel(shifted, tol=TOL)

    assert base.is_coplanar(same_dir, tol=TOL)
    assert base.is_coplanar(opp_dir, tol=TOL)
    assert not base.is_coplanar(shifted, tol=TOL)

    assert base.is_close(same_dir, tol=TOL)
    assert not base.is_close(opp_dir, tol=TOL)


def test_plane_flip_properties():
    pl = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, 1))
    pl_f = pl.flip()

    # Geometry unchanged for containment and distance
    p = Point3(1.0, 2.0, 0.0)
    assert pl.contains_point(p, tol=TOL)
    assert pl_f.contains_point(p, tol=TOL)
    q = Point3(0.0, 0.0, 5.0)
    assert pl.distance(q) == pytest.approx(pl_f.distance(q), abs=TOL)

    # Orientation inverted
    assert pl_f.unit_normal.is_close(-pl.unit_normal, tol=TOL)
    assert pl_f.d == pytest.approx(-pl.d, abs=TOL)


def test_plane_transformed_translation_and_rotation():
    # Start with z=0
    pl = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, 1))

    # Translate world by +5 along z
    T = Transform3D.from_axes(
        origin=Point3(0, 0, 5),
        x_axis=Vector3(1, 0, 0),
        y_axis=Vector3(0, 1, 0),
        z_axis=Vector3(0, 0, 1),
    )
    pl_w = pl.transformed(T)

    # Expect z = 5 -> coefficients (0,0,1,-5)
    a, b, c, d = pl_w.coefficients()
    assert a == pytest.approx(0.0, abs=TOL)
    assert b == pytest.approx(0.0, abs=TOL)
    assert c == pytest.approx(1.0, abs=TOL)
    assert d == pytest.approx(-5.0, abs=TOL)
    # Check some distances
    assert pl_w.contains_point(Point3(0, 0, 5), tol=TOL)
    assert pl_w.distance(Point3(0, 0, 7)) == pytest.approx(2.0, abs=TOL)

    # Rotate normal x->y with 90° about Z
    plx = Plane.from_point_normal(Point3(0, 0, 0), Vector3(1, 0, 0))
    Rz90 = Transform3D.from_axes(
        origin=Point3(0, 0, 0),
        x_axis=Vector3(0, 1, 0),
        y_axis=Vector3(-1, 0, 0),
        z_axis=Vector3(0, 0, 1),
    )
    plx_r = plx.transformed(Rz90)
    assert abs(plx_r.unit_normal.dot(Vector3(0, 1, 0)) - 1.0) <= TOL


def test_plane_coefficients_and_reference_point():
    # z = 5 plane
    base = Plane.from_point_normal(Point3(0, 0, 0), Vector3(0, 0, 1))
    T = Transform3D.from_axes(
        origin=Point3(0, 0, 5),
        x_axis=Vector3(1, 0, 0),
        y_axis=Vector3(0, 1, 0),
        z_axis=Vector3(0, 0, 1),
    )
    pl = base.transformed(T)
    a, b, c, d = pl.coefficients()
    assert a == pytest.approx(0.0, abs=TOL)
    assert b == pytest.approx(0.0, abs=TOL)
    assert c == pytest.approx(1.0, abs=TOL)
    assert d == pytest.approx(-5.0, abs=TOL)

    # Closest point to origin should be along normal at distance |d|
    ref = pl.point
    assert ref.x == pytest.approx(0.0, abs=TOL)
    assert ref.y == pytest.approx(0.0, abs=TOL)
    assert ref.z == pytest.approx(5.0, abs=TOL)
