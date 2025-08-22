from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from src.domain import (
    ElementGeometrySnapshot,
    SnapshotDiff,
    compute_bbox_and_centroid,
    geometry_signature_hash,
)
from src.geometry import Point3, Vector3
from src.ports import ElementAPI, GeometryAPI
from src.ports.snapshot_repository import SnapshotRepository


def _points_close(a: Point3, b: Point3, *, tol: float = 1e-6) -> bool:
    return abs(a.x - b.x) <= tol and abs(a.y - b.y) <= tol and abs(a.z - b.z) <= tol


class GeometryHistoryService:
    """
    Use case service: capture element geometry snapshots and detect changes.
    """

    def __init__(
        self,
        geometry_api: GeometryAPI,
        element_api: ElementAPI,
        repository: SnapshotRepository,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._geometry_api = geometry_api
        self._element_api = element_api
        self._repo = repository
        self._now = now or (lambda: datetime.utcnow())

    def compute_snapshot(self, element_id: int) -> ElementGeometrySnapshot:
        p1 = self._geometry_api.get_p1(element_id)
        xl = self._geometry_api.get_xl(element_id)
        yl = self._geometry_api.get_yl(element_id)
        zl = self._geometry_api.get_zl(element_id)
        vertices = self._geometry_api.get_element_vertices(element_id)

        bbox, centroid = compute_bbox_and_centroid(vertices)
        v_hash = geometry_signature_hash(p1, xl, yl, zl, vertices)

        return ElementGeometrySnapshot(
            element_id=element_id,
            ts=self._now(),
            origin=p1,
            xl=xl,
            yl=yl,
            zl=zl,
            bbox=bbox,
            centroid=centroid,
            vertices_hash=v_hash,
            vertices_count=len(vertices),
        )

    def snapshot_element(self, element_id: int, *, tol: float = 1e-6) -> SnapshotDiff:
        current = self.compute_snapshot(element_id)
        previous = self._repo.get_last_snapshot(element_id)

        changed_fields: list[str] = []
        if previous is None:
            changed_fields.append("new")
        else:
            if not _points_close(previous.origin, current.origin, tol=tol):
                changed_fields.append("origin")
            if not previous.xl.is_close(current.xl, tol=tol):
                changed_fields.append("xl")
            if not previous.yl.is_close(current.yl, tol=tol):
                changed_fields.append("yl")
            if not previous.zl.is_close(current.zl, tol=tol):
                changed_fields.append("zl")
            if not _points_close(previous.bbox.min, current.bbox.min, tol=tol) or not _points_close(previous.bbox.max, current.bbox.max, tol=tol):
                changed_fields.append("bbox")
            if not _points_close(previous.centroid, current.centroid, tol=tol):
                changed_fields.append("centroid")
            if previous.vertices_hash != current.vertices_hash or previous.vertices_count != current.vertices_count:
                changed_fields.append("vertices")

        changed = len(changed_fields) > 0
        if changed:
            # Persist with normalized vertices plus a JSON representation
            vertices = self._geometry_api.get_element_vertices(element_id)
            vertices_json = json.dumps([[p.x, p.y, p.z] for p in vertices])
            self._repo.add_snapshot(current, vertices, vertices_json)

        return SnapshotDiff(
            element_id=element_id,
            changed=changed,
            changed_fields=changed_fields,
            previous=previous,
            current=current,
        )

    def snapshot_user_selection(self) -> list[SnapshotDiff]:
        diffs: list[SnapshotDiff] = []
        for eid in self._element_api.get_user_element_ids():
            diffs.append(self.snapshot_element(int(eid)))
        return diffs
