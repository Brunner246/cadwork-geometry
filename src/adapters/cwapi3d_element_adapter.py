from __future__ import annotations

import cadwork
import element_controller as ec

from geometry import Point3
from ports.element_api import ElementAPI, ElementID


class Cwapi3DElementFramework(ElementAPI):
    """
    Adapter for the cwapi3d framework that conforms to the GeometryAPI.
    This is the only place that imports `cadwork`, `element_controller`, and `geometry_controller`.
    """

    def get_user_element_ids(self) -> list[ElementID]:
        ids = ec.get_user_element_ids()
        return [int(i) for i in ids] if ids else []

    def create_node(self, pos: Point3) -> ElementID:
        element_id = ec.create_node(cadwork.point_3d(pos.x, pos.y, pos.z))
        return ElementID(element_id)
