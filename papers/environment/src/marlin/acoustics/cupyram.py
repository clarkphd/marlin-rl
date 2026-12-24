"""CuPyRAM — GPU-accelerated parabolic-equation solver (optional).

Drop-in replacement for :class:`~marlin.acoustics.pyram.PyRAMModel` that
uses the ``cupyram`` CUDA backend.  If CuPy is not available, falls back
to CPU PyRAM transparently.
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


class CuPyRAMModel(PropagationBase):
    """GPU-accelerated PyRAM model via CuPyRAM.

    Falls back to CPU PyRAM if CuPy is not installed.
    """

    name = "cupyram"

    def __init__(
        self,
        dr_coeff: float = 2.0,
        dz_coeff: float = 0.125,
        ndr: int = 1,
        ndz: int = 1,
        np_: int = 8,
        grid_reference_speed_ms: float = float(REFERENCE_SOUND_SPEED),
        lyrw: int | None = None,
    ) -> None:
        self.dr_coeff = dr_coeff
        self.dz_coeff = dz_coeff
        self.ndr = ndr
        self.ndz = ndz
        self.lyrw = lyrw
        self.np_ = np_
        self.grid_reference_speed_ms = grid_reference_speed_ms

    def run(
        self,
        ocean_slice: OceanSlice,
        frequency: float,
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        t0 = _time.perf_counter()

        # Try CuPyRAM first; without it, use the CPU PyRAM wrapper (which
        # knows PyRAM's own argument names and result layout). Until
        # 2026-09-16 the fallback imported the ``pyram.PyRAM`` module in
        # place of the class and called it with CuPyRAM's arguments, so it
        # always failed through to spherical spreading.
        try:
            from cupyram import CuPyRAM as ModelClass

            model_name = "cupyram"
        except ImportError:
            logger.info("CuPyRAM not available, falling back to CPU PyRAM.")
            from marlin.acoustics.pyram import PyRAMModel

            result = PyRAMModel(
                dr_coeff=self.dr_coeff,
                dz_coeff=self.dz_coeff,
                ndr=self.ndr,
                ndz=self.ndz,
                np_=self.np_,
                grid_reference_speed_ms=self.grid_reference_speed_ms,
                lyrw=self.lyrw,
            ).run(ocean_slice, frequency, source_depth, receiver_depth)
            result.model_name = (
                "pyram_cpu_fallback" if result.model_name == "pyram" else result.model_name
            )
            result.runtime_s = _time.perf_counter() - t0
            return result

        pyram_args = ocean_slice.prepare_for_pyram()
        # Wavelength-based grid sizing: λ = c0/f with the configured
        # nominal sound speed (marlin.constants.REFERENCE_SOUND_SPEED).
        wavelength = self.grid_reference_speed_ms / frequency
        dr = self.dr_coeff * wavelength
        dz = self.dz_coeff * wavelength

        try:
            model = ModelClass(
                freq=frequency,
                zs=source_depth,
                zr=receiver_depth,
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
                np_=self.np_,
                rmax=float(ocean_slice.total_range),
                zmax=float(ocean_slice.depths[-1]),
            )
            model.run()

            pl_grid = np.asarray(model.pl_grid).T  # (Nr, Nz)
            pl_line = np.asarray(model.pl_line)
            pl_rx = float(pl_line[-1]) if len(pl_line) > 0 else 120.0
            c0 = float(model.c0) if hasattr(model, "c0") else 1500.0

            return PLResult(
                pl_grid=pl_grid,
                pl_at_receiver=pl_rx,
                ranges=np.asarray(model.r_out),
                depths=np.asarray(model.z_out),
                frequency=frequency,
                source_depth=source_depth,
                receiver_depth=receiver_depth,
                runtime_s=_time.perf_counter() - t0,
                model_name=model_name,
                reference_speed=c0,
            )
        except Exception as exc:
            logger.warning("GPU propagation failed (%s), falling back to spherical.", exc)
            fb = SphericalSpreading()
            result = fb.run(ocean_slice, frequency, source_depth, receiver_depth)
            result.runtime_s = _time.perf_counter() - t0
            result.model_name = "cupyram→spherical_fallback"
            return result
