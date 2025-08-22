from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.geometry import Point3, Vector3


@runtime_checkable
class GeometryAPI(Protocol):
    """
    Port interface describing geometry operations the app needs.
    Implementations can adapt any concrete framework (e.g., cwapi3d).
    """
    def get_p1(self, element_id: int) -> Point3:
        ...

    def get_p2(self, element_id: int) -> Point3:
        ...

    def get_p3(self, element_id: int) -> Point3:
        ...

    def get_xl(self, element_id: int) -> Vector3:
        ...

    def get_yl(self, element_id: int) -> Vector3:
        ...

    def get_zl(self, element_id: int) -> Vector3:
        ...

    def get_element_vertices(self, element_id: int) -> list[Point3]:
        ...

    def get_length(self, element_id: int) -> float:
        ...

    def get_width(self, element_id: int) -> float:
        ...

    def get_height(self, element_id: int) -> float:
        ...
