from __future__ import annotations

import cadwork
import geometry_controller as gc

from src.geometry import Point3, Vector3
from src.ports.geometry_api import GeometryAPI


class Cwapi3DGeometryFramework(GeometryAPI):
    """
    Adapter for the cwapi3d framework that conforms to the GeometryAPI.
    This is the only place that imports `cadwork`, `element_controller`, and `geometry_controller`.
    """

    @staticmethod
    def _to_point3(p: "cadwork.point_3d | Vector3 | Point3") -> Point3:
        if isinstance(p, Point3):
            return p
        return Point3(float(p.x), float(p.y), float(p.z))

    @staticmethod
    def _to_vector3(v: "cadwork.point_3d | Vector3 | Point3") -> Vector3:
        if isinstance(v, Vector3):
            return v
        return Vector3(float(v.x), float(v.y), float(v.z))

    def get_p1(self, element_id: int) -> Point3:
        return self._to_point3(gc.get_p1(element_id))

    def get_p2(self, element_id: int) -> Point3:
        return self._to_point3(gc.get_p2(element_id))

    def get_p3(self, element_id: int) -> Point3:
        return self._to_point3(gc.get_p3(element_id))

    def get_xl(self, element_id: int) -> Vector3:
        return self._to_vector3(gc.get_xl(element_id))

    def get_yl(self, element_id: int) -> Vector3:
        return self._to_vector3(gc.get_yl(element_id))

    def get_zl(self, element_id: int) -> Vector3:
        return self._to_vector3(gc.get_zl(element_id))

    def get_element_vertices(self, element_id: int) -> list[Point3]:
        vertices = gc.get_element_vertices(element_id)
        return [self._to_point3(v) for v in vertices]

    def get_length(self, element_id: int) -> float:
        return float(gc.get_length(element_id))

    def get_width(self, element_id: int) -> float:
        return float(gc.get_width(element_id))

    def get_height(self, element_id: int) -> float:
        return float(gc.get_height(element_id))
