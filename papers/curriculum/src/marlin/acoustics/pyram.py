"""PyRAM propagation model — parabolic-equation solver.

Wraps the ``pyram`` Python package to solve the range-dependent PE equation
on the vertical slice extracted from an :class:`~marlin.ocean.base.OceanSlice`.
"""

from __future__ import annotations

import logging
import time as _time

import numpy as np

from marlin.acoustics.base import PropagationBase
from marlin.acoustics.result import PLResult
from marlin.acoustics.spherical import SphericalSpreading
from marlin.constants import REFERENCE_SOUND_SPEED
from marlin.ocean.base import OceanSlice

logger = logging.getLogger(__name__)


class PyRAMModel(PropagationBase):
    """PyRAM parabolic-equation propagation model.

    Parameters
    ----------
    dr_coeff : float
        Range-step coefficient (wavelengths).
    dz_coeff : float
        Depth-step coefficient (wavelengths).
    ndr : int
        Range decimation factor.
    ndz : int
        Depth decimation factor.
    np_ : int
        Number of Padé terms.
    max_range_m : float
        Maximum propagation range (m).  If *None*, use slice range.
    max_depth_m : float
        Maximum propagation depth (m).  If *None*, use slice max depth.
    grid_reference_speed_ms : float
        Nominal sound speed c0 (m/s) used to convert frequency to
        wavelength for grid sizing (λ = c0/f). Defaults to
        :data:`marlin.constants.REFERENCE_SOUND_SPEED`.
    lyrw : int | None
        Width of PyRAM's artificial absorbing layer below the seabed
        parameter profile, in wavelengths. *None* (default) keeps PyRAM's
        own default (20), i.e. behaviour is unchanged unless set. Deep
        low-frequency studies may need a much wider layer: with a thick
        low-loss sediment column the default termination leaves a
        measurable reflection signature in the deep field at 10–20 Hz
        (ATL3 corrected-rerun validation, 2026-06-12).
    """

    name = "pyram"

    def __init__(
        self,
        dr_coeff: float = 2.0,
        dz_coeff: float = 0.125,
        ndr: int = 1,
        ndz: int = 1,
        np_: int = 8,
        max_range_m: float | None = None,
        max_depth_m: float | None = None,
        grid_reference_speed_ms: float = float(REFERENCE_SOUND_SPEED),
        lyrw: int | None = None,
        shallow_water_depth_m: float | None = None,
        shallow_dr_coeff: float | None = None,
        shallow_dz_coeff: float | None = None,
    ) -> None:
        self.dr_coeff = dr_coeff
        self.dz_coeff = dz_coeff
        self.shallow_water_depth_m = shallow_water_depth_m
        self.shallow_dr_coeff = shallow_dr_coeff
        self.shallow_dz_coeff = shallow_dz_coeff
        self.ndr = ndr
        self.ndz = ndz
        self.np_ = np_
        self.max_range_m = max_range_m
        self.max_depth_m = max_depth_m
        self.grid_reference_speed_ms = grid_reference_speed_ms
        self.lyrw = lyrw
        self._fallback = SphericalSpreading()

    def run(
        self,
        ocean_slice: OceanSlice,
        frequency: float,
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        t0 = _time.perf_counter()

        try:
            from pyram.PyRAM import PyRAM
        except ImportError:
            logger.warning("pyram not installed, falling back to spherical spreading.")
            result = self._fallback.run(
                ocean_slice, frequency, source_depth, receiver_depth
            )
            result.runtime_s = _time.perf_counter() - t0
            result.model_name = "pyram→spherical_fallback"
            return result

        pyram_args = ocean_slice.prepare_for_pyram()

        freq = frequency
        zs = source_depth
        zr = receiver_depth

        # Wavelength-based grid sizing: λ = c0/f with the configured
        # nominal sound speed (marlin.constants.REFERENCE_SOUND_SPEED).
        wavelength = self.grid_reference_speed_ms / freq
        dr = self.dr_coeff * wavelength
        dz = self.dz_coeff * wavelength
        # Shallow water: the default steps (200 m and 12.5 m at 15 Hz) are a large fraction of a
        # 40 to 600 m column, so a slice that is shallow along its whole length takes finer ones.
        if (
            self.shallow_water_depth_m is not None
            and float(np.max(ocean_slice.bathymetry)) <= self.shallow_water_depth_m
        ):
            dr = (self.shallow_dr_coeff or self.dr_coeff) * wavelength
            dz = (self.shallow_dz_coeff or self.dz_coeff) * wavelength

        rmax = self.max_range_m or float(ocean_slice.total_range)

        try:
            extra = {} if self.lyrw is None else {"lyrw": int(self.lyrw)}
            model = PyRAM(
                freq=freq,
                zs=zs,
                zr=zr,
                z_ss=pyram_args["z_ss"],
                rp_ss=pyram_args["rp_ss"],
                cw=pyram_args["cw"],
                z_sb=pyram_args["z_sb"],
                rp_sb=pyram_args["rp_sb"],
                cb=pyram_args["cb"],
                rhob=pyram_args["rhob"],
                attn=pyram_args["attn"],
                rbzb=pyram_args["rbzb"],
                dr=dr,
                dz=dz,
                ndr=self.ndr,
                ndz=self.ndz,
                np=self.np_,
                rmax=rmax,
                **extra,
            )
            results = model.run()

            pl_grid = results["TL Grid"]  # (Nz, Nr)
            r_out = results["Ranges"]  # (Nr,)
            z_out = results["Depths"]  # (Nz,)
            pl_line = results["TL Line"]  # (Nr,) — PL at receiver depth
            c0 = float(results.get("c0", 1500.0))

            # Transpose to (Nr, Nz) for consistency with our convention
            pl_grid = pl_grid.T

            # PL at receiver = last point on the PL line
            pl_rx = float(pl_line[-1]) if len(pl_line) > 0 else 120.0

            return PLResult(
                pl_grid=pl_grid,
                pl_at_receiver=pl_rx,
                ranges=r_out,
                depths=z_out,
                frequency=frequency,
                source_depth=source_depth,
                receiver_depth=receiver_depth,
                runtime_s=_time.perf_counter() - t0,
                model_name=self.name,
                reference_speed=c0,
                bathymetry_section=ocean_slice.bathymetry.copy(),
            )

        except Exception as exc:
            logger.warning("PyRAM failed (%s), falling back to spherical.", exc)
            result = self._fallback.run(
                ocean_slice, frequency, source_depth, receiver_depth
            )
            result.runtime_s = _time.perf_counter() - t0
            result.model_name = "pyram→spherical_fallback"
            return result
