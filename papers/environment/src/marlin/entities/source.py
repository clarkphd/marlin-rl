"""Acoustic source entity.

The source emits sound at a fixed frequency and level.  It is stationary, or
moves at constant speed along a horizontal heading drawn at each reset and
reflected at the domain boundary (``source.type: "random_walk"``).

All stochastic behaviour uses a seeded :class:`numpy.random.Generator` for
reproducibility.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from marlin.entities.state import EntityState


class Source:
    """Acoustic source with optional movement.

    Parameters
    ----------
    position : list[float]
        [x, y, z] in metres.
    frequency_hz : float
        Emission frequency.
    source_level_db : float
        Source level (dB re 1 µPa @ 1 m).
    velocity_ms : float or None
        Speed for moving sources.  None = stationary.
    rng : numpy.random.Generator or None
        Seeded RNG.  Falls back to default if *None*.
    """

    def __init__(
        self,
        position: list[float],
        frequency_hz: float = 15.0,
        source_level_db: float = 190.0,
        velocity_ms: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.initial_position = np.array(position, dtype=np.float64)
        self.position = self.initial_position.copy()
        self.frequency = frequency_hz
        self.source_level = source_level_db
        self.velocity = velocity_ms or 0.0
        self._rng = rng or np.random.default_rng()

        # Movement direction, drawn at construction and at each reset
        self._direction = np.zeros(len(position), dtype=np.float64)
        if self.velocity > 0:
            self._randomise_direction()

    def _randomise_direction(self) -> None:
        """Pick a random horizontal direction using the seeded RNG."""
        d = self._rng.standard_normal(len(self.position))
        d[-1] = 0.0  # don't move vertically by default
        norm = np.linalg.norm(d)
        self._direction = d / (norm + 1e-12)

    # ── interface ─────────────────────────────────────────────────────

    def step(self, dt: float, bounds: tuple[float, ...] | None = None) -> None:
        """Advance source position by one time step.

        Implements elastic boundary reflection if *bounds* is provided
        as ``(x_max, y_max)`` or ``(x_max, y_max, z_max)``.
        """
        if self.velocity <= 0:
            return

        self.position += self._direction * self.velocity * dt

        if bounds is not None:
            for i in range(min(len(bounds), len(self.position))):
                if self.position[i] < 0:
                    self.position[i] = -self.position[i]
                    self._direction[i] = -self._direction[i]
                elif self.position[i] > bounds[i]:
                    self.position[i] = 2 * bounds[i] - self.position[i]
                    self._direction[i] = -self._direction[i]

    def reset(self, position: NDArray | None = None) -> None:
        """Reset to initial or given position."""
        if position is not None:
            self.position = np.array(position, dtype=np.float64)
        else:
            self.position = self.initial_position.copy()
        if self.velocity > 0:
            self._randomise_direction()

    @property
    def xy(self) -> tuple[float, float]:
        """Surface projection (x, y)."""
        return float(self.position[0]), float(self.position[1])

    @property
    def depth(self) -> float:
        return float(self.position[2]) if len(self.position) > 2 else 0.0

    @property
    def state(self) -> EntityState:
        return EntityState(
            position=self.position.copy(),
            orientation=self._direction.copy(),
            velocity=self.velocity,
        )
