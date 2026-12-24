"""Environment state snapshot.

A lightweight container that bundles all information the observation and
reward systems need, without coupling to the :class:`MarlinEnv` class.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclasses.dataclass
class EnvState:
    """Snapshot of the environment at one time step.

    This object is passed to observation builders and reward functions
    so that they don't need a reference to the full ``MarlinEnv``.
    """

    # ── platform ──────────────────────────────────────────────────────
    platform_position: NDArray[np.float64]
    platform_orientation: NDArray[np.float64]
    platform_velocity: float
    battery_hours: float
    info_history: list[dict[str, Any]]

    # ── source ────────────────────────────────────────────────────────
    source_position: NDArray[np.float64] | None = None
    source_level: float = 190.0
    frequency: float = 15.0

    # ── domain ────────────────────────────────────────────────────────
    x_size: float = 10_000.0
    y_size: float = 10_000.0
    z_size: float = 4_000.0
    #: Water depth D(x, y) beneath the platform (m); ``None`` when the
    #: seabed-contact ending is not in force and the depth was not looked up.
    seabed_depth: float | None = None

    # ── acoustic ──────────────────────────────────────────────────────
    snr: float = 0.0
    detected: bool = False
    transmission_loss: float = 120.0

    # ── spatial grids (optional, for image obs) ───────────────────────
    bathymetry_grid: NDArray[np.float64] | None = None
    ssp_grid: NDArray[np.float64] | None = None

    # ── environmental observation features (vector obs) ───────────────
    #: Water depth beneath the platform, then along its heading (1-D).
    seabed_section: NDArray[np.float64] | None = None
    #: The profile the policy is conditioned on (ensemble median of a
    #: mismatch ocean), never the true profile of the episode (1-D).
    conditioning_profile: NDArray[np.float64] | None = None
    #: Depth coordinates of ``conditioning_profile`` (1-D, same length).
    conditioning_depths: NDArray[np.float64] | None = None

    # ── derived ───────────────────────────────────────────────────────
    range_to_source: float = 0.0
    step_count: int = 0

    def update_range(self) -> None:
        """Recompute range to source from positions (full 3-D Euclidean)."""
        if self.source_position is not None:
            diff = self.platform_position[: len(self.source_position)] - self.source_position
            self.range_to_source = float(np.linalg.norm(diff))
