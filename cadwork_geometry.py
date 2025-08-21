import logging
import math
import os
import sys
from pathlib import Path

import cadwork
import element_controller as ec
import geometry_controller as gc

logging.basicConfig(level=logging.DEBUG)

logger = logging.getLogger(__name__)

base_dir = Path(os.path.dirname(os.path.abspath(__file__)))
src_dir = base_dir / "src"

paths_to_add = [str(base_dir), str(src_dir)]

poetry_venv_name = "cadwork-geometry-mHQW3tR_-py3.12"

if poetry_venv_name:
    poetry_base = Path(os.environ.get("LOCALAPPDATA", "")) / "pypoetry" / "Cache" / "virtualenvs"
    site_packages = Path("Lib") / "site-packages"

    venv_path = poetry_base / poetry_venv_name / site_packages

    if venv_path and venv_path.exists():
        paths_to_add.insert(0, str(venv_path))

for path in paths_to_add:
    if path not in sys.path and os.path.exists(path):
        sys.path.insert(0, path)

existing_pythonpath = os.environ.get('PYTHONPATH', '')
os.environ['PYTHONPATH'] = os.pathsep.join([*paths_to_add, existing_pythonpath])

from src.cadwork_geometry import Point3
from src.cadwork_geometry import Vector3
from src.cadwork_geometry import Transform3D

# Collect two distinct user-selected element IDs
selected_ids = ec.get_user_element_ids()
if not selected_ids or len(selected_ids) < 2:
    print("Please select at least two elements.")
    sys.exit(0)

first_element = selected_ids[0]
second_element = selected_ids[1]


def _to_point3(p) -> Point3:
    return Point3(p.x, p.y, p.z)


def _to_vector3(v) -> Vector3:
    return Vector3(v.x, v.y, v.z)


def _build_transform_for_element(element_id) -> Transform3D:
    """
    Construct a Transform3D for the given element using:
    - p1 as origin
    - p2 to define the local X direction
    - p3 as a hint to define the local Y direction (to set the plane)
    Falls back to sensible defaults if p2/p3 are unavailable or degenerate.
    """
    p1 = gc.get_p1(element_id)
    origin = _to_point3(p1)

    x_dir = gc.get_xl(element_id)
    x_n = _to_vector3(x_dir)
    y_dir = gc.get_yl(element_id)
    y_n = _to_vector3(y_dir)
    z_dir = gc.get_zl(element_id)
    z_n = _to_vector3(z_dir)

    logger.info(f"Origin: {origin}")
    logger.info(f"X: {x_n}, Y: {y_n}, Z: {z_n}")

    # Normalize/validate inside builder for robustness
    T = Transform3D.from_axes(origin=origin, x_axis=x_n, y_axis=y_n, z_axis=z_n, normalize=True, validate=True)
    return T


# Build transform for the first element (from world to first's local CS)
T_first = _build_transform_for_element(first_element)
logger.info(f"Transform for first element:\n{T_first}")

# Get the second element origin in world
second_origin_world = _to_point3(gc.get_p1(second_element))
second_vertices = gc.get_element_vertices(second_element)
logger.info(f"Transform for second element:\n{second_origin_world}")

# Convert second's world origin into first's local coordinates
second_origin_in_first_local = T_first.world_point_to_local(second_origin_world)
second_origin_back_to_world = T_first.local_point_to_world(second_origin_in_first_local)
transformed_shell_vertices_gen = (
    T_first.world_point_to_local(_to_point3(v)) for v in second_vertices)
[logger.info(f"Transformed vertex: {v}") for v in transformed_shell_vertices_gen]

snd_element_origin = _to_point3(gc.get_p1(second_element))


logger.info(f"First element ID: {first_element}")
logger.info(f"Second element ID: {second_element}")
logger.info(f"Second element origin in first's local CS: {second_origin_in_first_local}")
logger.info(f"Second element origin back to world: {second_origin_back_to_world}")
logger.info(f"Second element origin in second world CS: {snd_element_origin}")

logger.info(f"Distance check between second origin in first's local CS and p1 from snd element: \
{second_origin_back_to_world.distance(snd_element_origin):.6f}")

logger.info(f"First abs X {abs(second_origin_back_to_world.x)} vs. second abs X {abs(snd_element_origin.x)}")
distance_x = abs(abs(second_origin_back_to_world.x) - abs(snd_element_origin.x))
distance_y = abs(abs(second_origin_back_to_world.y) - abs(snd_element_origin.y))
distance_z = abs(abs(second_origin_back_to_world.z) - abs(snd_element_origin.z))

logger.info(f"Distance X: {distance_x}, Y: {distance_y}, Z: {distance_z}")

assert second_origin_back_to_world.distance(snd_element_origin) < 1e-5, \
    "Transform back to world did not match original point."

# Resolve X axis from p1->p2 or default to world X
# p2 = gc.get_p2(element_id) if hasattr(gc, "get_p2") else None
# if p2 is not None:
#     x_vec = Vector3(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z)
#     try:
#         x_n = x_vec.normalized()
#     except ValueError:
#         x_n = Vector3(1.0, 0.0, 0.0)
# else:
#     x_n = Vector3(1.0, 0.0, 0.0)
#
# # Use p3 as a Z-axis hint; otherwise use a world-axis not parallel to X
# p3 = gc.get_p3(element_id) if hasattr(gc, "get_p3") else None
# if p3 is not None:
#     z_hint = Vector3(p3.x - p1.x, p3.y - p1.y, p3.z - p1.z)
# else:
#     # Choose a hint not parallel to x_n
#     z_hint = Vector3(0.0, 0.0, 1.0)
#     if abs(x_n.dot(z_hint)) > 0.99:
#         z_hint = Vector3(0.0, 1.0, 0.0)
#
# # Gram-Schmidt: make y orthogonal to x, then normalize
# y_orth = z_hint - x_n * x_n.dot(z_hint)
# try:
#     y_n = y_orth.normalized()
# except Exception:
#     # Fallback if the hint was colinear: pick an alternate axis
#     alt = Vector3(0.0, 1.0, 0.0)
#     if abs(x_n.dot(alt)) > 0.99:
#         alt = Vector3(0.0, 0.0, 1.0)
#     y_orth = alt - x_n * x_n.dot(alt)
#     y_n = y_orth.normalized()
#
# # Right-handed Z
# z_n = x_n.cross(y_n)
