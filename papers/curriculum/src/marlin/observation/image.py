"""Image (multi-channel 2-D) observation builder.

Produces a ``(C, H, W)`` array suitable for CNN policies.  Channels include:
bathymetry, platform position indicator, and optionally sound-speed layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.config.schema import ObservationConfig
from marlin.observation.vector_obs import ObservationBuilder

if TYPE_CHECKING:
    from marlin.env.state import EnvState


class ImageObservation(ObservationBuilder):
    """Multi-channel 2-D image observation for CNN policies.

    Default channels:
      0. Bathymetry (normalised depth)
      1. Platform position indicator (1 at platform grid cell, 0 elsewhere)
      2. Source position indicator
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
            # Resize to (H, W)
            zoom_factors = (self.H / bathy_norm.shape[0], self.W / bathy_norm.shape[1])
            img[0] = zoom(bathy_norm, zoom_factors, order=1).astype(np.float32)

        # Channel 1: platform position
        px = int(
            np.clip(state.platform_position[0] / state.x_size * self.W, 0, self.W - 1)
        )
        py = int(
            np.clip(state.platform_position[1] / state.y_size * self.H, 0, self.H - 1)
        )
        img[1, py, px] = 1.0

        # Channel 2: source position
        if state.source_position is not None:
            sx = int(
                np.clip(state.source_position[0] / state.x_size * self.W, 0, self.W - 1)
            )
            sy = int(
                np.clip(state.source_position[1] / state.y_size * self.H, 0, self.H - 1)
            )
            img[2, sy, sx] = 1.0

        return img
