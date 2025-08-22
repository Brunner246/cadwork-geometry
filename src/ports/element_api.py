from __future__ import annotations

from typing import Protocol, runtime_checkable

from geometry import Point3
from ports.types import ElementID


@runtime_checkable
class ElementAPI(Protocol):
    """
    Port interface describing element operations the app needs.
    Implementations can adapt any concrete framework (e.g., cwapi3d).
    """

    def get_user_element_ids(self) -> list[ElementID]:
        ...

    def create_node(self, pos: Point3) -> ElementID:
        ...
