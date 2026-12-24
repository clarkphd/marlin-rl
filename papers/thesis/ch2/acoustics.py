"""Propagation loss along a flat, range-independent section, solved with PyRAM.

The grid is that of the thesis figures: 600 range steps and 400 depth steps
whatever the frequency. It is chosen for the picture, not for accuracy; use
:mod:`marlin.propagation` for loss values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pyram.PyRAM import PyRAM

DEFAULT_SPEED_RATIO = 0.9  # seabed over water sound speed, when no seabed speed is given
DEFAULT_ATTENUATION = 1.3  # dB per wavelength
DEFAULT_DENSITY = 1.5  # g/cm3
SLICE_M = 75.0
DOMAIN_M = 120_000.0


@dataclass
class Loss:
    ranges_m: np.ndarray
    depths_m: np.ndarray
    tl_grid: np.ndarray
    tl_line: np.ndarray


def solve(
    profile: Callable[[float], float],
    *,
    seabed_level: float,
    z_size: float,
    source_depth: float,
    receiver_depth: float,
    frequency: float,
    range_km: float | None = None,
    seabed_density: float = DEFAULT_DENSITY,
    seabed_attenuation: float = DEFAULT_ATTENUATION,
    seabed_sound_speed: float | None = None,
) -> Loss:
    z_size = max(z_size, seabed_level + 200.0)
    start = 0.05 * DOMAIN_M
    end = min(start + (range_km * 1e3 if range_km else 0.8 * DOMAIN_M), DOMAIN_M - 10.0)
    distance = end - start
    ranges = np.linspace(0.0, distance, int(distance / SLICE_M))
    depths = np.arange(0.0, z_size, SLICE_M)
    speed = np.array([profile(z) for z in depths], dtype=float)
    if seabed_sound_speed is None:
        seabed_sound_speed = DEFAULT_SPEED_RATIO * speed[np.argmin(np.abs(depths - seabed_level))]
    one = np.ones((1, ranges.size))
    result = PyRAM(
        frequency,
        source_depth,
        receiver_depth,
        depths,
        ranges,
        np.repeat(speed[:, None], ranges.size, axis=1),
        np.array([0.0]),
        ranges,
        seabed_sound_speed * one,
        seabed_density * one,
        seabed_attenuation * one,
        np.column_stack([ranges, np.full(ranges.size, seabed_level)]),
        np=8,
        dr=distance / 600.0,
        dz=max(z_size / 400.0, 1.0),
        ndr=1,
        ndz=1,
        zmplt=z_size,
    ).run()
    return Loss(
        *(np.asarray(result[k], dtype=float) for k in ("Ranges", "Depths", "TL Grid", "TL Line"))
    )
