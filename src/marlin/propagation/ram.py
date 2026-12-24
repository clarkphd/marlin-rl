"""Parabolic equation propagation with RAM, through the PyRAM package.

RAM is M. D. Collins' split-step Padé solver (J. Acoust. Soc. Am. 93,
1993). PyRAM is its Python port. Install with ``pip install marlin-open[pe]``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.base import Section
from marlin.propagation.base import MODELS, Field, PropagationModel

Array = NDArray[np.float64]

#: Sound speeds closer than this (m/s) are one profile. Interpolation
#: rounding is about 1e-13 m/s; no physical difference is this small.
SAME_PROFILE_M_S = 1e-6
#: Seabed property values closer than this belong to one sediment class.
SAME_SEDIMENT = 1e-9
#: With a sediment gradient, a new seabed profile is issued each time the
#: water depth changes by this much (m).
SEABED_DEPTH_STEP_M = 20.0


def ram_inputs(section: Section) -> dict[str, Array]:
    """Pack a section into PyRAM's arguments.

    PyRAM rebuilds its matrices every time the range march passes a new
    profile, so consecutive identical profiles are dropped: a
    range-independent section becomes a single profile, and the field is
    unchanged.
    """
    z_ss = section.depths.copy()
    changed = np.ones(section.ranges.size, dtype=bool)
    changed[1:] = np.any(np.abs(np.diff(section.sound_speed, axis=0)) > SAME_PROFILE_M_S, axis=1)
    rbzb = np.column_stack([section.ranges, section.water_depth])
    # Interpolated bathymetry can sit a rounding error below the deepest
    # sound speed level, which PyRAM rejects. Snap overshoots under 1 mm.
    overshoot = rbzb[:, 1] - z_ss[-1]
    rbzb[(overshoot > 0.0) & (overshoot <= 1e-3), 1] = z_ss[-1]
    z_sb, rp_sb, cb, rhob, attn = _seabed_profiles(section)
    return {
        "z_ss": z_ss,
        "rp_ss": section.ranges[changed].copy(),
        "cw": section.sound_speed[changed].T.copy(),
        "z_sb": z_sb,
        "rp_sb": rp_sb,
        "cb": cb,
        "rhob": rhob,
        "attn": attn,
        "rbzb": rbzb,
    }


def _seabed_profiles(section: Section) -> tuple[Array, Array, Array, Array, Array]:
    """Seabed sound speed, density and attenuation profiles along the section.

    PyRAM measures seabed profile depths from the deepest water level. A
    profile is issued at range 0, wherever the sediment class changes and,
    with a sediment gradient, wherever the water depth enters a new
    ``SEABED_DEPTH_STEP_M`` band. The sediment sound speed at the interface
    is ``speed_ratio`` times the water sound speed just above it and rises
    by ``gradient_per_s`` per metre of burial through ``gradient_layer_m``.
    """
    z_ss = section.depths
    n = section.ranges.size
    z_bottom = float(z_ss[-1])
    depth = np.clip(section.water_depth, float(z_ss[0]), z_bottom)
    hi = np.clip(np.searchsorted(z_ss, depth, side="right"), 1, z_ss.size - 1)
    lo = hi - 1
    weight = np.clip((depth - z_ss[lo]) / np.maximum(z_ss[hi] - z_ss[lo], 1e-12), 0.0, 1.0)
    rows = np.arange(n)
    water_speed = (
        section.sound_speed[rows, lo] * (1 - weight) + section.sound_speed[rows, hi] * weight
    )
    interface_speed = water_speed * section.speed_ratio
    gradient = max(section.gradient_per_s, 0.0)
    layer = section.gradient_layer_m

    issue = np.zeros(n, dtype=bool)
    issue[0] = True
    for values in (section.density, section.speed_ratio, section.attenuation):
        issue[1:] |= np.abs(np.diff(values)) > SAME_SEDIMENT
    if gradient > 0.0:
        bands = np.floor(depth / SEABED_DEPTH_STEP_M)
        issue[1:] |= bands[1:] != bands[:-1]
    idx = np.flatnonzero(issue)

    knots = [0.0, z_bottom]
    if gradient > 0.0:
        knots += list(depth[idx] - z_bottom) + list(depth[idx] + layer - z_bottom)
    z_sb = np.unique(np.asarray(knots, dtype=float))
    z_sb = z_sb[(z_sb >= float(np.min(depth)) - z_bottom - 1e-9) & (z_sb <= z_bottom + 1e-9)]
    burial = np.clip((z_sb[:, None] + z_bottom) - depth[idx][None, :], 0.0, layer)
    cb = interface_speed[idx][None, :] + gradient * burial
    rhob = np.repeat(section.density[idx][None, :], z_sb.size, axis=0)
    attn = np.repeat(section.attenuation[idx][None, :], z_sb.size, axis=0)
    return z_sb, section.ranges[idx].copy(), cb, rhob, attn


@MODELS.register("ram")
class RAM(PropagationModel):
    """RAM parabolic equation model.

    Grid steps are given in wavelengths at ``reference_speed_m_s``: the
    defaults are a range step of two wavelengths and a depth step of an
    eighth of a wavelength, with eight Padé terms. ``absorbing_layer_wavelengths``
    sets the thickness of the absorbing layer under the seabed (PyRAM's own
    default when ``None``).
    """

    name = "ram"

    def __init__(
        self,
        range_step_wavelengths: float = 2.0,
        depth_step_wavelengths: float = 0.125,
        range_decimation: int = 1,
        depth_decimation: int = 1,
        pade_terms: int = 8,
        reference_speed_m_s: float = 1500.0,
        absorbing_layer_wavelengths: int | None = None,
    ) -> None:
        self.range_step_wavelengths = range_step_wavelengths
        self.depth_step_wavelengths = depth_step_wavelengths
        self.range_decimation = range_decimation
        self.depth_decimation = depth_decimation
        self.pade_terms = pade_terms
        self.reference_speed_m_s = reference_speed_m_s
        self.absorbing_layer_wavelengths = absorbing_layer_wavelengths

    def solve(
        self,
        section: Section,
        frequency_hz: float,
        source_depth_m: float,
        receiver_depth_m: float | None = None,
    ) -> Field:
        try:
            from pyram.PyRAM import PyRAM
        except ImportError as exc:
            raise ImportError(
                "the 'ram' propagation model needs PyRAM: pip install marlin-open[pe]"
            ) from exc
        start = time.perf_counter()
        wavelength = self.reference_speed_m_s / frequency_hz
        line_depth = source_depth_m if receiver_depth_m is None else receiver_depth_m
        extra: dict[str, Any] = {}
        if self.absorbing_layer_wavelengths is not None:
            extra["lyrw"] = int(self.absorbing_layer_wavelengths)
        solver = PyRAM(
            freq=frequency_hz,
            zs=source_depth_m,
            zr=line_depth,
            dr=self.range_step_wavelengths * wavelength,
            dz=self.depth_step_wavelengths * wavelength,
            ndr=self.range_decimation,
            ndz=self.depth_decimation,
            np=self.pade_terms,
            rmax=section.length,
            **ram_inputs(section),
            **extra,
        )
        out = solver.run()
        return Field(
            ranges=np.asarray(out["Ranges"], dtype=float),
            depths=np.asarray(out["Depths"], dtype=float),
            loss_db=np.asarray(out["TL Grid"], dtype=float).T,
            frequency_hz=frequency_hz,
            source_depth_m=source_depth_m,
            model=self.name,
            runtime_s=time.perf_counter() - start,
            line_depth_m=float(line_depth),
            line_loss_db=np.asarray(out["TL Line"], dtype=float),
        )
