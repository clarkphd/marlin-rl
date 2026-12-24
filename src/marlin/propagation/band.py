"""Band-averaged loss between any two depths, for acoustic links.

A modem spreads its signal over a band, so its mean received level follows
the intensity averaged over that band, not the interference pattern of one
tone. :class:`BandField` averages the exact field of a range-independent
ocean (:mod:`marlin.propagation.wavenumber`) over frequencies across the
band, for every pair of a list of depths, and reads links from that table.
It holds what closed-form spreading leaves out: shadow zones, convergence
zones, bottom loss, and the fall to zero pressure at the sea surface.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.base import Ocean, Section
from marlin.propagation.base import MODELS, Field, PropagationModel
from marlin.propagation.wavenumber import pair_intensity

Array = NDArray[np.float64]


#: Tables with more work than this (frequencies x depths x hertz x metres of water) are announced.
SLOW_TABLE = 1e8


class SlowTableWarning(UserWarning):
    """A loss table that takes minutes is being worked out."""


def _cache_directory() -> Path:
    return Path(os.environ.get("MARLIN_CACHE", Path.home() / ".cache" / "marlin"))


def default_depths(deepest_m: float) -> Array:
    """Close rows near the surface, where the field changes fastest, then wider ones."""
    rows = [1.0, 2.0, 5.0, 10.0, 20.0, 35.0, *np.arange(50.0, 1000.0, 25.0)]
    rows += list(np.arange(1000.0, deepest_m + 1.0, 50.0))
    return np.array([z for z in rows if z <= deepest_m])


@MODELS.register("band_field")
class BandField(PropagationModel):
    """Loss averaged over ``bandwidth_hz`` about the frequency asked for.

    ``bind`` gives it the ocean; the network does this. The table is worked
    out once (some minutes for deep water at a kilohertz) and kept in the
    cache directory (``MARLIN_CACHE``, or ``~/.cache/marlin``) under a name
    drawn from everything it depends on. ``deepest_m`` limits the rows where
    no platform goes deep; depths below it read the last row.
    """

    name = "band_field"

    def __init__(
        self,
        bandwidth_hz: float = 100.0,
        frequencies: int = 9,
        range_step_m: float = 100.0,
        deepest_m: float = 11000.0,
        points_per_wavelength: float = 20.0,
    ) -> None:
        self.bandwidth_hz = float(bandwidth_hz)
        self.frequencies = int(frequencies)
        self.range_step_m = float(range_step_m)
        self.deepest_m = float(deepest_m)
        self.points_per_wavelength = float(points_per_wavelength)
        self._section: Section | None = None
        self._tables: dict[float, tuple[Array, NDArray[np.float32]]] = {}

    def bind(self, ocean: Ocean) -> None:
        """Take the ocean the links run through."""
        if self._section is None:
            self._section = ocean.range_independent_section(
                float(np.hypot(ocean.x_size, ocean.y_size)), self.range_step_m
            )

    def solve(
        self,
        section: Section,
        frequency_hz: float,
        source_depth_m: float,
        receiver_depth_m: float | None = None,
    ) -> Field:
        raise NotImplementedError("'band_field' serves links; use 'wavenumber' or 'ram' for fields")

    def table(self, frequency_hz: float) -> tuple[Array, NDArray[np.float32]]:
        """Depth rows and the loss table (depth, depth, range) at a centre frequency."""
        if frequency_hz in self._tables:
            return self._tables[frequency_hz]
        section = self._section
        if section is None:
            raise ValueError("'band_field' has no ocean yet: call bind first")
        rows = default_depths(min(self.deepest_m, float(section.water_depth[0]) - 1.0))
        count = int(section.length // self.range_step_m) + 1
        ranges: Array = np.asarray(self.range_step_m * np.arange(1, count + 1), dtype=np.float64)
        key = hashlib.sha256()
        for part in (
            section.depths,
            section.sound_speed[0],
            [section.water_depth[0], section.density[0]],
            [section.speed_ratio[0], section.attenuation[0]],
            rows,
            ranges,
            [frequency_hz, self.bandwidth_hz, self.frequencies, self.points_per_wavelength],
        ):
            key.update(np.asarray(part, dtype=float).tobytes())
        path = _cache_directory() / f"band_{key.hexdigest()[:20]}.npy"
        if path.exists():
            loss = np.load(path)
        else:
            solves = self.frequencies * rows.size * frequency_hz * float(section.water_depth[0])
            if solves > SLOW_TABLE:
                warnings.warn(
                    f"building the modem loss table at {frequency_hz:g} Hz: "
                    f"{rows.size} depths, {ranges.size} ranges, {self.frequencies} frequencies. "
                    "In deep water this takes about 10 minutes on ten cores and longer on fewer. "
                    f"It is done once and kept in {path}",
                    SlowTableWarning,
                    stacklevel=2,
                )
            # Band centres of equal slices, so each frequency stands for the same width.
            offsets = (np.arange(self.frequencies) + 0.5) / self.frequencies - 0.5
            power: Any = 0.0
            for offset in offsets:
                power = power + pair_intensity(
                    section,
                    frequency_hz + offset * self.bandwidth_hz,
                    rows,
                    ranges,
                    self.points_per_wavelength,
                )
            upper = (-10.0 * np.log10(power / self.frequencies + 1e-30)).astype(np.float32)
            loss = np.empty((rows.size, rows.size, ranges.size), dtype=np.float32)
            i, j = np.triu_indices(rows.size)
            loss[i, j] = upper
            loss[j, i] = upper
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(partial, loss)
            partial.replace(path)
        self._tables[frequency_hz] = (rows, loss)
        return self._tables[frequency_hz]

    def point_loss(
        self,
        horizontal_range_m: float,
        source_depth_m: float,
        receiver_depth_m: float,
        frequency_hz: float,
    ) -> float:
        return float(
            self.point_loss_many(
                np.array([horizontal_range_m]),
                np.array([source_depth_m]),
                np.array([receiver_depth_m]),
                frequency_hz,
            )[0]
        )

    def point_loss_many(
        self,
        horizontal_range_m: Any,
        source_depth_m: Any,
        receiver_depth_m: Any,
        frequency_hz: float,
    ) -> Array:
        rows, loss = self.table(frequency_hz)
        r, zs, zr = (
            np.asarray(a, dtype=float)
            for a in np.broadcast_arrays(horizontal_range_m, source_depth_m, receiver_depth_m)
        )
        extra = np.zeros(r.shape)
        where = []
        for z in (zs, zr):
            # Above the first row the amplitude falls linearly to zero at the surface.
            extra = extra + 20.0 * np.log10(rows[0] / np.clip(z, 1e-3, rows[0]))
            inside = np.clip(z, rows[0], rows[-1])
            j = np.clip(np.searchsorted(rows, inside) - 1, 0, rows.size - 2)
            where.append((j, (inside - rows[j]) / (rows[j + 1] - rows[j])))
        at = np.clip(r / self.range_step_m - 1.0, 0.0, loss.shape[2] - 1.0)
        n = np.minimum(at.astype(np.int64), loss.shape[2] - 2)
        t = at - n
        (a, u), (b, v) = where
        total = np.zeros(r.shape)
        for da, wa in ((0, 1.0 - u), (1, u)):
            for db, wb in ((0, 1.0 - v), (1, v)):
                line = loss[a + da, b + db, n] * (1.0 - t) + loss[a + da, b + db, n + 1] * t
                total = total + wa * wb * line
        # Inside the first range cell the direct path rules: spherical spreading from there.
        close = r < self.range_step_m
        if close.any():
            slant = np.maximum(np.hypot(r, zs - zr), 1.0)
            total = np.where(close, 20.0 * np.log10(slant), total)
        return np.asarray(total + extra)
