from __future__ import annotations

# Example: Compute a bounding box aligned to a CAD element's xl vector.
# This demonstrates how to:
#  1) Build the element's local frame (xl, yl, zl with origin at p1).
#  2) Transform element vertices into that local frame.
#  3) Compute an AABB in local space (which is the OBB in world).
#  4) Optionally, get the 8 world-space corners of that OBB.

from src.adapters.cwapi3d_geometry_adapter import Cwapi3DGeometryFramework
from src.adapters.cwapi3d_element_adapter import Cwapi3DElementFramework
from src.services.geometry_service import GeometryService


# def main() -> None:
#     geometry_api = Cwapi3DGeometryFramework()
#     element_api = Cwapi3DElementFramework()
#     svc = GeometryService(geometry_api, element_api)
#
#     element_ids = svc.get_user_element_ids()
#     if not element_ids:
#         print("No user elements selected.")
#         return
#
#     for eid in element_ids:
#         T_el, bbox_local = svc.compute_obb_aligned_to_xl(eid)
#         corners_world = svc.get_obb_corners_world(eid)
#
#         x_axis, y_axis, z_axis = T_el.axes
#         print(f"Element {eid}:")
#         print(f"  Local frame origin: {T_el.origin}")
#         print(f"  Axes: X={x_axis}  Y={y_axis}  Z={z_axis}")
#         print(f"  Local OBB min: {bbox_local.min}  max: {bbox_local.max}  size: {bbox_local.size}")
#         print("  World OBB corners:")
#         for i, c in enumerate(corners_world):
#             print(f"    {i}: {c}")
#
#
# if __name__ == "__main__":
#     main()
