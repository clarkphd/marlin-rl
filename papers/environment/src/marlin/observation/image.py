"""Image (multi-channel 2-D) observation builder.

Produces a ``(C, H, W)`` array suitable for CNN policies. The channels are
maps of the same state the vector observations are built from: bathymetry,
the platform position, and the received SNR at the positions the platform has
visited. The true source position is never observed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.config.schema import ObservationConfig
from marlin.observation.components import normalise, resolve_norm_ranges
from marlin.observation.vector_obs import ObservationBuilder

if TYPE_CHECKING:
    from marlin.env.state import EnvState


class ImageObservation(ObservationBuilder):
    """Multi-channel 2-D image observation for CNN policies.

    Default channels:
      0. Bathymetry (normalised depth)
      1. Platform position indicator (1 at platform grid cell, 0 elsewhere)
      2. Received SNR history (normalised SNR at each visited grid cell
         still in the platform's history, 0 elsewhere)
    """

    def __init__(
        self,
        config: ObservationConfig,
        grid_h: int = 64,
        grid_w: int = 64,
        n_channels: int = 3,
    ) -> None:
        self.config = config
        self.H = grid_h
        self.W = grid_w
        self.C = n_channels
        self._ranges = resolve_norm_ranges(config.norm_ranges)

    def build_space(self) -> gym.spaces.Box:
        return gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.C, self.H, self.W),
            dtype=np.float32,
        )

    def observe(self, state: EnvState) -> NDArray:
        img = np.zeros((self.C, self.H, self.W), dtype=np.float32)

        # Channel 0: bathymetry
        if state.bathymetry_grid is not None:
            from scipy.ndimage import zoom

            bathy = state.bathymetry_grid
            # Normalise to [0, 1]
            bmin, bmax = bathy.min(), bathy.max()
            bathy_norm = (bathy - bmin) / (bmax - bmin) if bmax > bmin else np.zeros_like(bathy)
            # The grid is indexed (x, y); the image is (row = y, column = x).
            rows = bathy_norm.T
            zoom_factors = (self.H / rows.shape[0], self.W / rows.shape[1])
            img[0] = zoom(rows, zoom_factors, order=1).astype(np.float32)

        # Channel 1: platform position
        px, py = self._cell(state.platform_position, state)
        img[1, py, px] = 1.0

        # Channel 2: received SNR at the visited positions. A cell visited
        # more than once keeps its highest reading.
        for entry in state.info_history:
            hx, hy = self._cell(entry["position"], state)
            snr = float(normalise(np.float64(entry.get("snr", 0.0)), "snr", self._ranges))
            img[2, hy, hx] = max(img[2, hy, hx], snr)

        return img

    def _cell(self, position: NDArray, state: EnvState) -> tuple[int, int]:
        """Grid cell (column, row) of a horizontal position."""
        col = int(np.clip(position[0] / state.x_size * self.W, 0, self.W - 1))
        row = int(np.clip(position[1] / state.y_size * self.H, 0, self.H - 1))
        return col, row
