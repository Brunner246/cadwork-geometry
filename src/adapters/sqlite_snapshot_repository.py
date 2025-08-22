from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from src.domain import ElementGeometrySnapshot, BoundingBox
from src.geometry import Point3, Vector3
from src.ports.snapshot_repository import SnapshotRepository


class SqliteSnapshotRepository(SnapshotRepository):
    """
    SQLite-backed repository for geometry snapshots.
    Creates schema on first use. Stores timestamps as ISO-8601 strings (UTC, naive).

    Normalized schema (1NF–3NF):
    - elements(id)
    - element_snapshots(id, element_id, ts, geometric attributes..., vertices_hash, vertices_count, vertices_json)
    - element_vertices(snapshot_id, idx, x, y, z) with PK(snapshot_id, idx)
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_schema(self) -> None:
        with closing(self._connect()) as conn:
            # Elements table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS elements
                (
                    id INTEGER PRIMARY KEY
                );
                """
            )
            # Snapshots table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS element_snapshots
                (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    element_id     INTEGER NOT NULL,
                    ts             TEXT    NOT NULL,
                    p1_x           REAL    NOT NULL,
                    p1_y           REAL    NOT NULL,
                    p1_z           REAL    NOT NULL,
                    xl_x           REAL    NOT NULL,
                    xl_y           REAL    NOT NULL,
                    xl_z           REAL    NOT NULL,
                    yl_x           REAL    NOT NULL,
                    yl_y           REAL    NOT NULL,
                    yl_z           REAL    NOT NULL,
                    zl_x           REAL    NOT NULL,
                    zl_y           REAL    NOT NULL,
                    zl_z           REAL    NOT NULL,
                    bbox_min_x     REAL    NOT NULL,
                    bbox_min_y     REAL    NOT NULL,
                    bbox_min_z     REAL    NOT NULL,
                    bbox_max_x     REAL    NOT NULL,
                    bbox_max_y     REAL    NOT NULL,
                    bbox_max_z     REAL    NOT NULL,
                    centroid_x     REAL    NOT NULL,
                    centroid_y     REAL    NOT NULL,
                    centroid_z     REAL    NOT NULL,
                    vertices_hash  TEXT    NOT NULL,
                    vertices_count INTEGER NOT NULL,
                    vertices_json  TEXT,
                    FOREIGN KEY (element_id) REFERENCES elements (id) ON DELETE CASCADE
                );
                """
            )
            # Vertices table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS element_vertices
                (
                    snapshot_id INTEGER NOT NULL,
                    idx         INTEGER NOT NULL,
                    x           REAL    NOT NULL,
                    y           REAL    NOT NULL,
                    z           REAL    NOT NULL,
                    PRIMARY KEY (snapshot_id, idx),
                    FOREIGN KEY (snapshot_id) REFERENCES element_snapshots (id) ON DELETE CASCADE
                );
                """
            )
            # Indexes
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_snapshots_element_ts ON element_snapshots(element_id, ts DESC);"
            )
            conn.commit()

    def add_snapshot(self,
                     snapshot: ElementGeometrySnapshot,
                     vertices: Sequence[Point3],
                     vertices_json: str | None = None,
                     ) -> None:
        with closing(self._connect()) as conn:
            # Ensure element exists
            conn.execute(
                "INSERT OR IGNORE INTO elements (id) VALUES (?);",
                (snapshot.element_id,),
            )

            vertices_json_str = (
                vertices_json
                if vertices_json is not None
                else json.dumps([[p.x, p.y, p.z] for p in vertices])
            )

            # Insert snapshot row
            cur = conn.execute(
                """
                INSERT INTO element_snapshots (element_id, ts,
                                               p1_x, p1_y, p1_z,
                                               xl_x, xl_y, xl_z,
                                               yl_x, yl_y, yl_z,
                                               zl_x, zl_y, zl_z,
                                               bbox_min_x, bbox_min_y, bbox_min_z,
                                               bbox_max_x, bbox_max_y, bbox_max_z,
                                               centroid_x, centroid_y, centroid_z,
                                               vertices_hash, vertices_count, vertices_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    snapshot.element_id,
                    snapshot.ts.isoformat(timespec="seconds"),
                    snapshot.origin.x, snapshot.origin.y, snapshot.origin.z,
                    snapshot.xl.x, snapshot.xl.y, snapshot.xl.z,
                    snapshot.yl.x, snapshot.yl.y, snapshot.yl.z,
                    snapshot.zl.x, snapshot.zl.y, snapshot.zl.z,
                    snapshot.bbox.min.x, snapshot.bbox.min.y, snapshot.bbox.min.z,
                    snapshot.bbox.max.x, snapshot.bbox.max.y, snapshot.bbox.max.z,
                    snapshot.centroid.x, snapshot.centroid.y, snapshot.centroid.z,
                    snapshot.vertices_hash, snapshot.vertices_count, vertices_json_str,
                ),
            )
            snapshot_id = cur.lastrowid

            # Insert normalized vertices
            if vertices:
                conn.executemany(
                    "INSERT INTO element_vertices (snapshot_id, idx, x, y, z) VALUES (?, ?, ?, ?, ?);",
                    [(snapshot_id, i, p.x, p.y, p.z) for i, p in enumerate(vertices)],
                )

            conn.commit()

    def get_last_snapshot(self, element_id: int) -> ElementGeometrySnapshot | None:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                SELECT element_id,
                       ts,
                       p1_x,
                       p1_y,
                       p1_z,
                       xl_x,
                       xl_y,
                       xl_z,
                       yl_x,
                       yl_y,
                       yl_z,
                       zl_x,
                       zl_y,
                       zl_z,
                       bbox_min_x,
                       bbox_min_y,
                       bbox_min_z,
                       bbox_max_x,
                       bbox_max_y,
                       bbox_max_z,
                       centroid_x,
                       centroid_y,
                       centroid_z,
                       vertices_hash,
                       vertices_count
                FROM element_snapshots
                WHERE element_id = ?
                ORDER BY ts DESC, rowid DESC
                LIMIT 1
                """,
                (element_id,),
            )
            row = cur.fetchone()
            return self._row_to_snapshot(row) if row else None

    def list_changes_since(self, since: datetime) -> list[ElementGeometrySnapshot]:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                SELECT element_id,
                       ts,
                       p1_x,
                       p1_y,
                       p1_z,
                       xl_x,
                       xl_y,
                       xl_z,
                       yl_x,
                       yl_y,
                       yl_z,
                       zl_x,
                       zl_y,
                       zl_z,
                       bbox_min_x,
                       bbox_min_y,
                       bbox_min_z,
                       bbox_max_x,
                       bbox_max_y,
                       bbox_max_z,
                       centroid_x,
                       centroid_y,
                       centroid_z,
                       vertices_hash,
                       vertices_count
                FROM element_snapshots
                WHERE ts > ?
                ORDER BY ts ASC, rowid ASC
                """,
                (since.isoformat(timespec="seconds"),),
            )
            rows = cur.fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    @staticmethod
    def _row_to_snapshot(row: tuple[Any, ...]) -> ElementGeometrySnapshot:
        (
            element_id, ts_str,
            p1_x, p1_y, p1_z,
            xl_x, xl_y, xl_z,
            yl_x, yl_y, yl_z,
            zl_x, zl_y, zl_z,
            bb_min_x, bb_min_y, bb_min_z,
            bb_max_x, bb_max_y, bb_max_z,
            c_x, c_y, c_z,
            v_hash, v_count,
        ) = row
        return ElementGeometrySnapshot(
            element_id=int(element_id),
            ts=datetime.fromisoformat(ts_str),
            origin=Point3(p1_x, p1_y, p1_z),
            xl=Vector3(xl_x, xl_y, xl_z),
            yl=Vector3(yl_x, yl_y, yl_z),
            zl=Vector3(zl_x, zl_y, zl_z),
            bbox=BoundingBox(
                min=Point3(bb_min_x, bb_min_y, bb_min_z),
                max=Point3(bb_max_x, bb_max_y, bb_max_z),
            ),
            centroid=Point3(c_x, c_y, c_z),
            vertices_hash=str(v_hash),
            vertices_count=int(v_count),
        )
