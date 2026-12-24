"""Spherical spreading — analytic transmission loss.

The simplest propagation model.  PL is purely geometric
(Urick 1983, Ch. 5):

.. math::

    \\text{PL}(r, z) = 20\\,\\log_{10}\\!\\Bigl(
        \\sqrt{r^2 + (z - z_s)^2}\\,/\\,r_\\text{ref}\\Bigr)

The slant range is clamped at the 1 m source-level reference distance
(:data:`marlin.constants.SOURCE_LEVEL_REFERENCE_DISTANCE`): source level
is defined at 1 m, so inside that radius the far-field expression is
undefined and PL is floored at 0 dB.
"""

from __future__ import annotations

import time as _time

import numpy as np

from marlin.acoustics.base import PropagationBase
from marlin.acoustics.result import PLResult
from marlin.constants import (
    SOURCE_LEVEL_REFERENCE_DISTANCE,
    SPHERICAL_SPREADING_COEFF,
)
from marlin.ocean.base import OceanSlice

_R_REF = float(SOURCE_LEVEL_REFERENCE_DISTANCE)
_K_SPH = float(SPHERICAL_SPREADING_COEFF)


class SphericalSpreading(PropagationBase):
    """Analytic spherical-spreading propagation model."""

    name = "spherical"

    def run(
        self,
        ocean_slice: OceanSlice,
        frequency: float,
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        t0 = _time.perf_counter()

        ranges = ocean_slice.ranges
        depths = ocean_slice.depths
        rr = ocean_slice.rr_mesh  # (Nr, Nz)
        zz = ocean_slice.zz_mesh  # (Nr, Nz)

        # Slant range from source at (r=0, z=source_depth), clamped at the
        # 1 m source-level reference distance (PL = 0 dB at r_ref).
        slant = np.sqrt(rr**2 + (zz - source_depth) ** 2)
        slant = np.maximum(slant, _R_REF)

        pl_grid = _K_SPH * np.log10(slant / _R_REF)

        # PL at receiver: at max range, receiver depth
        r_max = ranges[-1]
        slant_rx = max(
            np.sqrt(r_max**2 + (receiver_depth - source_depth) ** 2), _R_REF
        )
        pl_rx = _K_SPH * np.log10(slant_rx / _R_REF)

        return PLResult(
            pl_grid=pl_grid,
            pl_at_receiver=float(pl_rx),
            ranges=ranges,
            depths=depths,
            frequency=frequency,
            source_depth=source_depth,
            receiver_depth=receiver_depth,
            runtime_s=_time.perf_counter() - t0,
            model_name=self.name,
            bathymetry_section=ocean_slice.bathymetry.copy(),
        )

    # ── fast scalar PL (no grid) ──────────────────────────────────────

    @staticmethod
    def pl_at_range(
        range_m: float,
        source_depth: float,
        receiver_depth: float,
    ) -> float:
        """Fast analytic PL at a single point.

        Returns
        -------
        float
            Transmission loss in dB.
        """
        slant = max(
            np.sqrt(range_m**2 + (receiver_depth - source_depth) ** 2), _R_REF
        )
        return float(_K_SPH * np.log10(slant / _R_REF))
