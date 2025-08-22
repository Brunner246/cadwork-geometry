from __future__ import annotations

from ports import ElementAPI
from src.geometry import Point3, Vector3, Transform3D, BoundingBox
from src.ports.geometry_api import GeometryAPI


class GeometryService:
    """
    Bridge (abstraction) that uses a GeometryAPI (implementor) to provide
    higher-level operations independent of any specific framework.
    """

    def __init__(self, geometry_api: GeometryAPI, element_api: ElementAPI) -> None:
        self._geometry_api = geometry_api
        self._element_api = element_api

    def get_user_element_ids(self) -> list[int]:
        return self._element_api.get_user_element_ids()

    def get_element_origin(self, element_id: int) -> Point3:
        return self._geometry_api.get_p1(element_id)

    def get_element_vertices(self, element_id: int) -> list[Point3]:
        return self._geometry_api.get_element_vertices(element_id)

    def build_transform_for_element(self, element_id: int) -> Transform3D:
        origin = self._geometry_api.get_p1(element_id)
        x_n = self._geometry_api.get_xl(element_id)
        y_n = self._geometry_api.get_yl(element_id)
        z_n = self._geometry_api.get_zl(element_id)

        return Transform3D.from_axes(
            origin=origin,
            x_axis=x_n,
            y_axis=y_n,
            z_axis=z_n,
            normalize=True,
            validate=True,
        )

    def compute_obb_aligned_to_xl(self, element_id: int) -> tuple[Transform3D, BoundingBox]:
        """
        Compute an oriented bounding box (OBB) aligned to the element's local axes,
        where the local X axis is the element's xl vector.

        Returns:
            (T_element_local_frame_in_world, bbox_local)
            - T_element_local_frame_in_world: Transform3D describing the element's local frame in world coordinates
                    (origin at p1, axes = (xl, yl, zl)).
            - bbox_local: Axis-aligned bounding box in that local frame (min/max are in local coords).

        The world-space oriented box corners are obtained by transforming the 8 local AABB corners
        back to world with T_element_local_frame_in_world.
        """

        T_element_local_frame_in_world = self.build_transform_for_element(element_id)

        element_vertices_vertices_world = self.get_element_vertices(element_id)

        # Transform to local coordinates (aligned with xl/yl/zl)
        vertices_local = [T_element_local_frame_in_world.world_point_to_local(p) for p in element_vertices_vertices_world]

        # Compute an AABB in local space -> this represents the OBB in world
        bbox_local = BoundingBox.from_points(vertices_local)

        return T_element_local_frame_in_world, bbox_local

    def get_obb_corners_world(self, element_id: int) -> list[Point3]:
        """
        Convenience: return the 8 world-space corners of the OBB aligned to xl for the element.
        """
        T_el, bbox_local = self.compute_obb_aligned_to_xl(element_id)
        mn, mx = bbox_local.min, bbox_local.max

        # 8 corners of the local AABB
        local_corners = [
            Point3(mn.x, mn.y, mn.z),
            Point3(mx.x, mn.y, mn.z),
            Point3(mn.x, mx.y, mn.z),
            Point3(mx.x, mx.y, mn.z),
            Point3(mn.x, mn.y, mx.z),
            Point3(mx.x, mn.y, mx.z),
            Point3(mn.x, mx.y, mx.z),
            Point3(mx.x, mx.y, mx.z),
        ]

        # Map to world using the element's frame
        return [T_el.apply_to_point_local(p) for p in local_corners]

    # def get_outermost_points_aligned_to_reference(
    #     self,
    #     element_ids: list[int],
    #     reference_element_id: int,
    # ) -> list[Point3]:
    #     """
    #     Resolve the outermost points for a set of elements, aligned with the reference element's local axis system.
    #
    #     Args:
    #         element_ids: List of element IDs to evaluate.
    #         reference_element_id: Element ID whose local axes define the reference coordinate system.
    #
    #     Returns:
    #         List of 8 world-space points corresponding to the extreme corners that bound all provided
    #         elements when expressed in the reference element's local frame. Returns [] if no vertices found.
    #     """
    #     if not element_ids:
    #         return []
    #
    #     # Build reference element transform (local frame in world coordinates)
    #     T_ref = self.build_transform_for_element(reference_element_id)
    #
    #     # Gather all vertices from given elements (in world), then map to reference's local space
    #     all_vertices_world: list[Point3] = []
    #     for eid in element_ids:
    #         verts = self.get_element_vertices(eid)
    #         if verts:
    #             all_vertices_world.extend(verts)
    #
    #     if not all_vertices_world:
    #         return []
    #
    #     vertices_local = [T_ref.world_point_to_local(p) for p in all_vertices_world]
    #
    #     # Compute local AABB enclosing all points -> its 8 corners are the extremities
    #     bbox_local = BoundingBox.from_points(vertices_local)
    #     mn, mx = bbox_local.min, bbox_local.max
    #
    #     local_corners = [
    #         Point3(mn.x, mn.y, mn.z),
    #         Point3(mx.x, mn.y, mn.z),
    #         Point3(mn.x, mx.y, mn.z),
    #         Point3(mx.x, mx.y, mn.z),
    #         Point3(mn.x, mn.y, mx.z),
    #         Point3(mx.x, mn.y, mx.z),
    #         Point3(mn.x, mx.y, mx.z),
    #         Point3(mx.x, mx.y, mx.z),
    #     ]
    #
    #     # Transform back to world coordinates using the reference element's frame
    #     return [T_ref.apply_to_point_local(p) for p in local_corners]
