"""Idealised ocean — analytic sound-speed profiles with parametric bathymetry.

Supports constant, Munk, or custom callable SSP profiles, and flat / slope /
seamount bathymetry.  All grids are built in memory — no external data needed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from marlin.config.enums import SedimentType, SSPType
from marlin.ocean.base import BaseOcean
from marlin.ocean.bathymetry import create_bathymetry
from marlin.ocean.sediment import DEFAULT_SEDIMENT
from marlin.ocean.sound_speed import constant_ssp, munk_ssp

if TYPE_CHECKING:
    from marlin.config.schema import OceanConfig

logger = logging.getLogger(__name__)


class IdealisedOcean(BaseOcean):
    """Fully-analytic ocean with parametric SSP and bathymetry.

    Populates the data arrays required by :class:`BaseOcean` and then
    calls :meth:`_build_interpolators`.  No external data downloads.
    """

    def __init__(self, config: OceanConfig) -> None:
        super().__init__(config)

        dom = config.domain
        res = config.resolution

        # 1. Build grid axes
        self.x_vals = np.arange(
            0, dom.x_km * 1000 + 1, res.horizontal_m, dtype=np.float64
        )
        self.y_vals = np.arange(
            0, dom.y_km * 1000 + 1, res.horizontal_m, dtype=np.float64
        )
        self.z_vals = np.arange(0, dom.z_m + 1, res.vertical_m, dtype=np.float64)

        # 2. Bathymetry (Nx, Ny)
        self._bathy_2d = create_bathymetry(config.bathymetry, self.x_vals, self.y_vals)

        # 3. Sound-speed field (Nx, Ny, Nz)
        self._build_ssp()

        # 4. Seabed mask — below seafloor: overwrite with seabed SS
        self._apply_seabed_mask()

        # 5. Sediment grids (Nx, Ny) — uses shared helper from BaseOcean
        self._build_sediment_uniform(config.sediment)

        # 6. Build interpolators (inherited from BaseOcean)
        self._build_interpolators()

        logger.info(
            "IdealisedOcean ready: %.0fkm × %.0fkm × %.0fm, ssp=%s",
            dom.x_km,
            dom.y_km,
            dom.z_m,
            config.sound_speed.type,
        )

    # ── SSP construction ──────────────────────────────────────────────

    def _build_ssp(self) -> None:
        """Build 3-D sound-speed field from analytic profile."""
        ssp_cfg = self.config.sound_speed
        z = self.z_vals
        Nx, Ny, Nz = len(self.x_vals), len(self.y_vals), len(z)

        if ssp_cfg.type == SSPType.CONSTANT:
            profile = constant_ssp(z, ssp_cfg.value)
        elif ssp_cfg.type == SSPType.MUNK:
            profile = munk_ssp(z)
        else:
            # CUSTOM or unrecognised — fall back to constant
            profile = constant_ssp(z, ssp_cfg.value)

        # Broadcast 1-D profile to 3-D field
        self.sound_speeds = np.broadcast_to(
            profile[np.newaxis, np.newaxis, :],
            (Nx, Ny, Nz),
        ).copy()

    def _apply_seabed_mask(self) -> None:
        """Replace sound speed below the seafloor with seabed value."""
        xx, yy = np.meshgrid(self.x_vals, self.y_vals, indexing="ij")

        bathy_interp = RegularGridInterpolator(
            (self.x_vals, self.y_vals),
            self._bathy_2d,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        # The seabed does not depend on depth, so it is interpolated once for each
        # column. Interpolating it at every depth gave the same mask but took 1.5 GB
        # for a moment, in every parallel environment.
        bathy = bathy_interp(np.stack([xx.ravel(), yy.ravel()], axis=-1)).reshape(xx.shape)
        mask = self.z_vals[np.newaxis, np.newaxis, :] > bathy[:, :, np.newaxis]

        # Seabed sound speed ≈ deepest water SS × SSR
        # Use config SSR for uniform sediment, otherwise fall back to default
        sed_cfg = self.config.sediment
        ssr = sed_cfg.uniform.ssr if sed_cfg.type == SedimentType.UNIFORM else DEFAULT_SEDIMENT.ssr
        seafloor_ss = self.sound_speeds[:, :, -1:] * ssr
        self.sound_speeds = np.where(mask, seafloor_ss, self.sound_speeds)
        # A horizontally uniform field (uniform profile over a flat seabed)
        # is served as one profile by BaseOcean.get_slice, which skips the
        # trilinear interpolation and lets PyRAM see a single column.
        first = self.sound_speeds[0, 0, :]
        if np.all(self.sound_speeds == first[np.newaxis, np.newaxis, :]):
            self._uniform_profile = np.array(first, dtype=np.float64)
        else:
            self._uniform_profile = None
