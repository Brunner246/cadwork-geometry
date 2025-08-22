import logging
import math
import os
import sys
from dataclasses import fields
from pathlib import Path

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

from src.geometry import Point3
from src.geometry import Vector3
from src.geometry import Transform3D


from src.services.geometry_service import GeometryService
from src.services.geometry_history_service import GeometryHistoryService
from src.adapters.cwapi3d_geometry_adapter import Cwapi3DGeometryFramework
from src.adapters.sqlite_snapshot_repository import SqliteSnapshotRepository
from src.adapters.cwapi3d_element_adapter import Cwapi3DElementFramework


geometry_api = Cwapi3DGeometryFramework()
element_api = Cwapi3DElementFramework()
api_adapter = GeometryService(geometry_api, element_api)

# Collect two distinct user-selected element IDs via abstraction
selected_ids = api_adapter.get_user_element_ids()
if not selected_ids or len(selected_ids) < 2:
    print("Please select at least two elements.")
    sys.exit(0)

first_element = selected_ids[0]
second_element = selected_ids[1]

print(f"Metadata Point3: {fields(Point3)}")

def _build_transform_for_element(element_id) -> Transform3D:
    """
    Construct a Transform3D for the given element using:
    - p1 as origin
    - xl as local X direction
    - yl as local Y direction
    - zl as local Z direction
    """
    T = api_adapter.build_transform_for_element(element_id)
    origin = T.origin
    x_n, y_n, z_n = T.axes

    logger.info(f"Origin: {origin}")
    logger.info(f"X: {x_n}, Y: {y_n}, Z: {z_n}")
    return T


# Build transform for the first element (from world to first's local CS)
T_first = _build_transform_for_element(first_element)
logger.info(f"Transform for first element:\n{T_first}")

# Get the second element origin in world via abstraction
second_origin_world = api_adapter.get_element_origin(second_element)
second_vertices = api_adapter.get_element_vertices(second_element)
logger.info(f"Transform for second element:\n{second_origin_world}")

# Convert second's world origin into first's local coordinates
second_origin_in_first_local = T_first.world_point_to_local(second_origin_world)
second_origin_back_to_world = T_first.local_point_to_world(second_origin_in_first_local)
transformed_shell_vertices_gen = (
    T_first.world_point_to_local(v) for v in second_vertices
)
[logger.info(f"Transformed vertex: {v}") for v in transformed_shell_vertices_gen]

snd_element_origin = api_adapter.get_element_origin(second_element)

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

# -----------------------------------------------------------------------------
# Geometry history and change detection example
# -----------------------------------------------------------------------------
db_path = base_dir / "geometry_history.sqlite3"
repo = SqliteSnapshotRepository(db_path)

history_service = GeometryHistoryService(
    geometry_api=geometry_api,
    element_api=element_api,
    repository=repo,
)

logger.info(f"Storing geometry snapshots in: {db_path}")
diffs = history_service.snapshot_user_selection()

if not diffs:
    logger.info("No elements in selection to snapshot.")
else:
    for d in diffs:
        if d.changed:
            logger.info(
                f"[CHANGED] Element {d.element_id}: fields={d.changed_fields}, "
                f"hash={d.current.vertices_hash}, count={d.current.vertices_count}, ts={d.current.ts}"
            )
        else:
            logger.info(
                f"[UNCHANGED] Element {d.element_id}: hash={d.current.vertices_hash}, "
                f"count={d.current.vertices_count}, ts={d.current.ts}"
            )


element_ids = element_api.get_user_element_ids()

for eid in element_ids:
    T_el, bbox_local = api_adapter.compute_obb_aligned_to_xl(eid)
    corners_world = api_adapter.get_obb_corners_world(eid)

    x_axis, y_axis, z_axis = T_el.axes
    print(f"Element {eid}:")
    print(f"  Local frame origin: {T_el.origin}")
    print(f"  Axes: X={x_axis}  Y={y_axis}  Z={z_axis}")
    print(f"  Local OBB min: {bbox_local.min}  max: {bbox_local.max}  size: {bbox_local.size}")
    print("  World OBB corners:")
    for i, c in enumerate(corners_world):
        print(f"    {i}: {c}")
        element_api.create_node(c)