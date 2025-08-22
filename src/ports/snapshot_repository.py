from __future__ import annotations

from abc import abstractmethod
from typing import Protocol, Sequence
from datetime import datetime

from src.domain import ElementGeometrySnapshot
from src.geometry import Point3


class SnapshotRepository(Protocol):
    """
    Persistence port for element geometry snapshots.
    Implementations should be infrastructure-specific (e.g., SQLite, Postgres).
    """

    @abstractmethod
    def add_snapshot(
        self,
        snapshot: ElementGeometrySnapshot,
        vertices: Sequence[Point3],
        vertices_json: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def get_last_snapshot(self, element_id: int) -> ElementGeometrySnapshot | None:
        ...

    @abstractmethod
    def list_changes_since(self, since: datetime) -> list[ElementGeometrySnapshot]:
        ...
