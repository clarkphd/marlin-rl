"""True vehicle state and the command a controller gives it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


@dataclass
class VehicleState:
    """Where a platform really is and how it is moving.

    ``heading_rad`` is measured from x (east) towards y (north).
    ``pitch_rad`` is positive nose-down, so positive pitch increases depth.
    ``speed_m_s`` is speed through the surrounding water or air.
    ``velocity`` is velocity over the ground, including drift.
    """

    position: Vector
    heading_rad: float = 0.0
    pitch_rad: float = 0.0
    speed_m_s: float = 0.0
    velocity: Vector = field(default_factory=lambda: np.zeros(3))

    def direction(self) -> Vector:
        """Unit vector the platform points along."""
        cp = np.cos(self.pitch_rad)
        return np.array(
            [np.cos(self.heading_rad) * cp, np.sin(self.heading_rad) * cp, np.sin(self.pitch_rad)]
        )

    def copy(self) -> VehicleState:
        return VehicleState(
            self.position.copy(),
            self.heading_rad,
            self.pitch_rad,
            self.speed_m_s,
            self.velocity.copy(),
        )


@dataclass(frozen=True)
class Command:
    """Set-points for one decision step. ``None`` keeps the current value.

    Give ``depth_m`` or ``pitch_rad``, not both: with ``depth_m`` the
    dynamics pitch towards that depth and level off there.
    """

    heading_rad: float | None = None
    pitch_rad: float | None = None
    depth_m: float | None = None
    speed_m_s: float | None = None
