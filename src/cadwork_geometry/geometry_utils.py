from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Iterable

_EPS = 1e-12

def _ensure_floats(values: Iterable[float]) -> tuple[float, float, float]:
    x, y, z = values
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        raise ValueError("Coordinates must be finite floats.")
    return float(x), float(y), float(z)




