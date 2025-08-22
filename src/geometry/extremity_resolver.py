from __future__ import annotations

from typing import Iterable, Sequence

from src.geometry import Point3, BoundingBox
from src.services.geometry_service import GeometryService


class ExtremityResolver:
    """
    Resolves the outermost points of a set of elements aligned with a reference element's axis system.
    """

    def __init__(self, geometry_service: GeometryService) -> None:
        self._geom = geometry_service

    def get_outermost_points_aligned_to_reference(
        self,
        element_ids: Sequence[int],
        reference_element_id: int,
    ) -> list[Point3]:
        """
        Compute the 8 world-space corner points that bound all provided elements when
        expressed in the reference element's local coordinate system.

        Args:
            element_ids: Collection of element IDs to include in the computation.
            reference_element_id: Element ID whose local axes define the reference coordinate system.

        Returns:
            A list of 8 points in world coordinates. Returns an empty list if no vertices are found.
        """
        if not element_ids:
            return []

        # Reference local frame in world
        T_ref = self._geom.build_transform_for_element(reference_element_id)

        # Gather all vertices (world space)
        all_vertices_world = self._collect_vertices_world(element_ids)
        if not all_vertices_world:
            return []

        # Transform to reference local space
        vertices_local = [T_ref.world_point_to_local(p) for p in all_vertices_world]

        # Compute local AABB and get its corners
        bbox_local = BoundingBox.from_points(vertices_local)
        local_corners = self._aabb_corners(bbox_local.min, bbox_local.max)

        # Return corners in world space
        return [T_ref.apply_to_point_local(p) for p in local_corners]

    def _collect_vertices_world(self, element_ids: Iterable[int]) -> list[Point3]:
        points: list[Point3] = []
        for eid in element_ids:
            verts = self._geom.get_element_vertices(eid)
            if verts:
                points.extend(verts)
        return points

    @staticmethod
    def _aabb_corners(mn: Point3, mx: Point3) -> list[Point3]:
        return [
            Point3(mn.x, mn.y, mn.z),
            Point3(mx.x, mn.y, mn.z),
            Point3(mn.x, mx.y, mn.z),
            Point3(mx.x, mx.y, mn.z),
            Point3(mn.x, mn.y, mx.z),
            Point3(mx.x, mn.y, mx.z),
            Point3(mn.x, mx.y, mx.z),
            Point3(mx.x, mx.y, mx.z),
        ]