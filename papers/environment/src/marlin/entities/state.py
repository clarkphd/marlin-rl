"""Entity state data structures.

These are lightweight value objects holding position, orientation, and velocity.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray


@dataclasses.dataclass
class EntityState:
    """Immutable snapshot of an entity's kinematic state.

    Attributes
    ----------
    position : NDArray
        [x, y, z] in metres.
    orientation : NDArray
        Normalised direction vector [dx, dy] or [dx, dy, dz].
    velocity : float
        Speed in m/s.
    """

    position: NDArray[np.float64]
    orientation: NDArray[np.float64]
    velocity: float

    def copy(self) -> EntityState:
        return EntityState(
            position=self.position.copy(),
            orientation=self.orientation.copy(),
            velocity=self.velocity,
        )


@dataclasses.dataclass
class MobileState(EntityState):
    """Entity state with battery and history tracking.

    Attributes
    ----------
    battery_hours : float
        Remaining battery life (hours).
    info_history : list
        Recorded states from previous steps (for observation system).
    """

    battery_hours: float = 8.0
    info_history: list[dict] = dataclasses.field(default_factory=list)

    def copy(self) -> MobileState:
        return MobileState(
            position=self.position.copy(),
            orientation=self.orientation.copy(),
            velocity=self.velocity,
            battery_hours=self.battery_hours,
            info_history=[h.copy() for h in self.info_history],
        )
