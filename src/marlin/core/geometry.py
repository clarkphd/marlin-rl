"""Geometry in the local frame.

Positions are ``[x, y, z]`` in metres: x east, y north, z depth, positive
down. A point above the sea surface has negative z. Headings are measured
from the x axis towards the y axis, in radians.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


def as_vector(position: ArrayLike) -> Vector:
    out = np.asarray(position, dtype=np.float64)
    if out.shape != (3,):
        raise ValueError(f"a position is [x, y, z]; got shape {out.shape}")
    return out.copy()


def horizontal_range(a: ArrayLike, b: ArrayLike) -> float:
    a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.hypot(a_[0] - b_[0], a_[1] - b_[1]))


def slant_range(a: ArrayLike, b: ArrayLike) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def bearing_rad(origin: ArrayLike, target: ArrayLike) -> float:
    """Direction from ``origin`` to ``target`` in the horizontal plane."""
    o, t = np.asarray(origin, dtype=float), np.asarray(target, dtype=float)
    return float(np.arctan2(t[1] - o[1], t[0] - o[0]))


def wrap_angle(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    wrapped = (angle + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.pi if wrapped == -np.pi else wrapped)
