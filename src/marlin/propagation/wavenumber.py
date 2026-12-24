"""Wavenumber integration: the exact field of a range-independent ocean.

For each horizontal wavenumber the depth-separated Helmholtz equation is
solved by finite differences through the water and the seabed, and the
field is the sum over wavenumber (F. B. Jensen, W. A. Kuperman, M. B.
Porter and H. Schmidt, Computational Ocean Acoustics, 2nd ed., 2011,
ch. 4). It makes neither the one-way nor the small-angle approximation of
a parabolic equation and shares no code with it, so each checks the other.

One pass over depth gives the field between every pair of a list of
depths, which makes tables of loss against both depths affordable.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.base import Section
from marlin.propagation.base import MODELS, Field, PropagationModel

Array = NDArray[np.float64]

#: Nepers per metre to decibels per metre.
_DB = 20.0 / np.log(10.0)
_KERNEL: Any = None


def _kernel() -> Any:
    """The compiled depth solver (compiled on first use)."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    try:
        from numba import njit, prange
    except ImportError as exc:
        raise ImportError(
            "wavenumber integration needs numba: pip install marlin-open[pe]"
        ) from exc

    @njit(parallel=True, fastmath=True)
    def pairs(kr: Any, offset: float, k2: Any, rho: Any, h: float, at: Any) -> Any:
        """Depth function between every pair of grid indices ``at`` (ascending)."""
        n, count = k2.size, at.size
        out = np.empty((kr.size, count * (count + 1) // 2), dtype=np.complex128)
        link = np.empty(n + 1)
        link[0] = 1.0 / rho[0]
        for j in range(1, n):
            link[j] = 2.0 / (rho[j] + rho[j - 1])
        link[n] = 1.0 / rho[n - 1]
        for m in prange(kr.size):
            k = complex(kr[m], -offset)
            down = np.empty(n, dtype=np.complex128)
            diagonal = np.empty(n, dtype=np.complex128)
            c = 0j
            for j in range(n):
                diagonal[j] = -(link[j] + link[j + 1]) + h * h * (k2[j] - k * k) / rho[j]
                c = link[j + 1] / (diagonal[j] - link[j] * c)
                down[j] = c
            own = np.empty(count, dtype=np.complex128)
            b, q = 0j, count - 1
            for j in range(n - 1, -1, -1):
                if q >= 0 and at[q] == j:
                    before = down[j - 1] if j > 0 else 0j
                    own[q] = (-2.0 * h / rho[j]) / (
                        diagonal[j] - link[j] * before - link[j + 1] * b
                    )
                    q -= 1
                    if q < 0:
                        break
                b = link[j] / (diagonal[j] - link[j + 1] * b)
            carry = np.ones(count, dtype=np.complex128)  # from each depth to the next one down
            for q in range(count - 1):
                x = 1.0 + 0j
                for j in range(at[q], at[q + 1]):
                    x *= -down[j]
                carry[q] = x
            p = 0
            for upper in range(count):
                x = 1.0 + 0j
                for lower in range(upper, count):
                    out[m, p] = own[lower] * x
                    x *= carry[lower]
                    p += 1
        return out

    _KERNEL = pairs
    return pairs


def pair_intensity(
    section: Section,
    frequency_hz: float,
    depths: Array,
    ranges: Array,
    points_per_wavelength: float = 20.0,
    seabed_wavelengths: float = 40.0,
    period: float = 2.5,
) -> Array:
    """Intensity ``|p|^2`` re 1 m, shape (pairs, ranges), between all pairs of ``depths``.

    Pairs run over the upper triangle row by row. ``period`` is the range,
    in multiples of the largest, at which the sum over wavenumber repeats.
    """
    if not section.range_independent():
        raise ValueError("wavenumber integration needs a range-independent section")
    solve = _kernel()
    water = float(section.water_depth[0])
    speeds = section.sound_speed[0]
    slowest = float(speeds.min())
    wavelength = slowest / frequency_hz
    n_water = int(np.ceil(water / (wavelength / points_per_wavelength)))
    h = water / n_water
    layer = seabed_wavelengths * wavelength
    z = h * np.arange(1, n_water + int(layer / h) + 1)
    wet = z <= water + 1e-9
    below = float(np.interp(water, section.depths, speeds)) * float(section.speed_ratio[0])
    c = np.where(wet, np.interp(z, section.depths, speeds), below)
    rho = np.where(wet, 1.0, float(section.density[0]))
    # Attenuation in dB per wavelength. It rises through the lower half of the
    # seabed layer, so nothing returns from the bottom of the grid.
    sink = np.clip((z - water - layer / 2.0) / (layer / 2.0), 0.0, 1.0)
    loss = np.where(wet, 0.0, float(section.attenuation[0]) + 10.0 * sink**2)
    omega = 2.0 * np.pi * frequency_hz
    k = omega / c
    k2 = (k + 1j * loss * k / (2.0 * np.pi * _DB)) ** 2
    at = np.clip(np.round(np.asarray(depths) / h).astype(np.int64) - 1, 0, n_water - 1)
    if np.any(np.diff(at) <= 0):
        raise ValueError("depths must ascend and differ by more than one grid step")
    r = np.asarray(ranges, dtype=float)
    dk = 2.0 * np.pi / (period * float(r.max()))
    top = omega / float(min(slowest, below)) * 1.002
    kr = np.arange(0.02 * top, top, dk)
    taper = np.ones(kr.size)
    edge = max(int(0.05 * kr.size), 1)
    taper[:edge] = 0.5 - 0.5 * np.cos(np.pi * np.arange(edge) / edge)
    total = np.zeros((r.size, at.size * (at.size + 1) // 2), dtype=complex)
    for part in np.array_split(np.arange(kr.size), max(kr.size // 2000, 1)):
        g = solve(kr[part], dk, k2, rho, h, at)
        g *= (np.sqrt(kr[part] - 1j * dk) * taper[part] * dk)[:, None]
        total += np.exp(1j * np.outer(r, kr[part])) @ g
    amplitude = np.exp(dk * r) / np.sqrt(2.0 * np.pi * r)
    return np.asarray((np.abs(total) * amplitude[:, None]).T ** 2)


@MODELS.register("wavenumber")
class WavenumberIntegration(PropagationModel):
    """Wavenumber integration on a regular grid of receiver depths and ranges."""

    name = "wavenumber"

    def __init__(
        self,
        range_step_m: float = 50.0,
        depth_step_m: float = 25.0,
        points_per_wavelength: float = 20.0,
    ) -> None:
        self.range_step_m = float(range_step_m)
        self.depth_step_m = float(depth_step_m)
        self.points_per_wavelength = float(points_per_wavelength)

    def solve(
        self,
        section: Section,
        frequency_hz: float,
        source_depth_m: float,
        receiver_depth_m: float | None = None,
    ) -> Field:
        start = time.perf_counter()
        water = float(section.water_depth[0])
        grid = np.arange(self.depth_step_m, water, self.depth_step_m)
        near = self.depth_step_m / 4.0  # a grid row this close to the source gives way to it
        grid = np.sort(np.append(grid[np.abs(grid - source_depth_m) > near], source_depth_m))
        ranges = np.arange(self.range_step_m, section.length + 1.0, self.range_step_m)
        own = int(np.flatnonzero(grid == source_depth_m)[0])
        # Only the pairs that hold the source are wanted: one upper triangle, read along a cross.
        row, column = np.triu_indices(grid.size)
        wanted = np.flatnonzero((row == own) | (column == own))
        power = pair_intensity(section, frequency_hz, grid, ranges, self.points_per_wavelength)
        other = np.where(row[wanted] == own, column[wanted], row[wanted])
        loss = np.empty((ranges.size, grid.size))
        loss[:, other] = -10.0 * np.log10(power[wanted].T + 1e-30)
        return Field(
            ranges=ranges,
            depths=grid,
            loss_db=loss,
            frequency_hz=frequency_hz,
            source_depth_m=source_depth_m,
            model=self.name,
            runtime_s=time.perf_counter() - start,
        )
