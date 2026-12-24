"""The propagation model interface.

A model turns a vertical :class:`~marlin.ocean.Section` into a
:class:`Field` of propagation loss. To add a model, subclass
:class:`PropagationModel`, implement :meth:`~PropagationModel.solve` and
register it::

    @MODELS.register("my_model")
    class MyModel(PropagationModel):
        def solve(self, section, frequency_hz, source_depth_m, receiver_depth_m=None):
            ...
            return Field(ranges, depths, loss_db, frequency_hz, source_depth_m, "my_model")
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.core.registry import Registry
from marlin.ocean.base import Section

Array = NDArray[np.float64]


@dataclass
class Field:
    """Propagation loss (dB re 1 m) on a range-depth grid, shape ``(Nr, Nz)``.

    ``line_loss_db`` is optional: the loss along range at ``line_depth_m``
    as the model itself computed it, which is more exact than interpolating
    the grid.
    """

    ranges: Array
    depths: Array
    loss_db: Array
    frequency_hz: float
    source_depth_m: float
    model: str
    runtime_s: float = 0.0
    line_depth_m: float | None = None
    line_loss_db: Array | None = None

    def loss_at(self, range_m: float, depth_m: float) -> float:
        """Loss at a point, by bilinear interpolation of the grid.

        Grids from parabolic equation solvers start one depth step below
        the surface and stop one step above the deepest seabed point, so a
        receiver can be in the water but outside the grid rows:

        * above the first row the pressure amplitude falls linearly to zero
          at the pressure-release surface, which adds
          ``20 log10(z_first / z)`` to the first row's loss;
        * within one depth step below the last row, the last row is used;
        * anywhere else outside the grid the largest loss in the grid is
          returned.
        """
        rg, zg, grid = self.ranges, self.depths, self.loss_db
        r, z = float(range_m), float(depth_m)
        extra = 0.0
        if 0.0 < z < zg[0]:
            extra = 20.0 * float(np.log10(zg[0] / z))
            z = float(zg[0])
        elif len(zg) > 1 and zg[-1] < z <= zg[-1] + (zg[-1] - zg[-2]):
            z = float(zg[-1])
        if r < rg[0] or r > rg[-1] or z < zg[0] or z > zg[-1]:
            return float(np.max(grid))
        i = min(max(int(np.searchsorted(rg, r)), 1), len(rg) - 1)
        j = min(max(int(np.searchsorted(zg, z)), 1), len(zg) - 1) if len(zg) > 1 else 0
        tr = (r - rg[i - 1]) / (rg[i] - rg[i - 1]) if rg[i] > rg[i - 1] else 0.0
        if len(zg) == 1:
            return float((1 - tr) * grid[i - 1, 0] + tr * grid[i, 0]) + extra
        tz = (z - zg[j - 1]) / (zg[j] - zg[j - 1]) if zg[j] > zg[j - 1] else 0.0
        value = (
            (1 - tr) * (1 - tz) * grid[i - 1, j - 1]
            + tr * (1 - tz) * grid[i, j - 1]
            + (1 - tr) * tz * grid[i - 1, j]
            + tr * tz * grid[i, j]
        )
        return float(value) + extra

    def loss_many(self, range_m: Any, depth_m: Any) -> Any:
        """:meth:`loss_at` for arrays of points (the two arguments broadcast).

        Single-precision input gives single-precision output. Grids with
        even spacing, which is what the solvers write, are indexed directly.
        """
        single = np.asarray(range_m).dtype == np.float32
        kind: Any = np.float32 if single else np.float64
        rg, zg, grid = self._grids(kind)
        if np.size(depth_m) == 1 and np.size(range_m) > 64:
            # One receiver depth: interpolate along range on that depth's row only.
            lines: dict[Any, Any] = self.__dict__.setdefault("_lines", {})
            key = (kind, float(np.asarray(depth_m).reshape(-1)[0]))
            if key not in lines:
                if len(lines) > 64:
                    lines.clear()
                lines[key] = (
                    self.loss_many(rg[:64], key[1])
                    if len(rg) <= 64
                    else np.concatenate(
                        [self.loss_many(part, key[1]) for part in np.array_split(rg, len(rg) // 32)]
                    )
                )
            line = lines[key]
            r = np.asarray(range_m, dtype=kind)
            i, tr = self._cell(rg, r, self._even[0])
            value = line[i] + tr * (line[i + 1] - line[i])
            beyond = (r < rg[0]) | (r > rg[-1])
            return np.where(beyond, kind(np.max(grid)), value) if beyond.any() else value
        r, z = np.broadcast_arrays(np.asarray(range_m, dtype=kind), np.asarray(depth_m, dtype=kind))
        z = z.copy()
        above = (z > 0.0) & (z < zg[0])
        extra = None
        if above.any():
            extra = np.zeros(r.shape, dtype=kind)
            extra[above] = 20.0 * np.log10(zg[0] / z[above])
            z[above] = zg[0]
        if len(zg) > 1:
            below = (z > zg[-1]) & (z <= zg[-1] + (zg[-1] - zg[-2]))
            z[below] = zg[-1]
        outside = (r < rg[0]) | (r > rg[-1]) | (z < zg[0]) | (z > zg[-1])
        i, tr = self._cell(rg, r, self._even[0])
        if len(zg) == 1:
            value = (1 - tr) * grid[i, 0] + tr * grid[i + 1, 0]
        else:
            j, tz = self._cell(zg, z, self._even[1])
            low = grid[i, j] + tr * (grid[i + 1, j] - grid[i, j])
            high = grid[i, j + 1] + tr * (grid[i + 1, j + 1] - grid[i, j + 1])
            value = low + tz * (high - low)
        if extra is not None:
            value = value + extra
        if outside.any():
            value = np.where(outside, kind(np.max(grid)), value)
        return value

    @staticmethod
    def _cell(axis: Any, x: Any, even: bool) -> tuple[Any, Any]:
        """Index of the grid cell holding ``x`` and the fraction of the way across it."""
        last = len(axis) - 2
        if even:
            step = (axis[-1] - axis[0]) / (len(axis) - 1)
            at = (x - axis[0]) / step
            index = np.clip(at.astype(np.int64), 0, last)
            return index, np.clip(at - index, 0.0, 1.0).astype(x.dtype)
        index = np.clip(np.searchsorted(axis, x) - 1, 0, last)
        width = axis[index + 1] - axis[index]
        return index, np.clip((x - axis[index]) / np.where(width > 0, width, 1), 0.0, 1.0)

    def _grids(self, kind: Any) -> tuple[Any, Any, Any]:
        cache: dict[Any, Any] = self.__dict__.setdefault("_cache", {})
        if kind not in cache:
            cache[kind] = tuple(
                np.asarray(a, dtype=kind) for a in (self.ranges, self.depths, self.loss_db)
            )
        if "_even" not in self.__dict__:

            def even(axis: Array) -> bool:
                steps = np.diff(axis)
                return bool(len(axis) > 1 and np.allclose(steps, steps[0], rtol=1e-6))

            self.__dict__["_even"] = (even(self.ranges), even(self.depths))
        return cache[kind]

    @property
    def _even(self) -> tuple[bool, bool]:
        return self.__dict__["_even"]


class PropagationModel(ABC):
    """Computes a loss field over a vertical section."""

    name: str = "model"

    @abstractmethod
    def solve(
        self,
        section: Section,
        frequency_hz: float,
        source_depth_m: float,
        receiver_depth_m: float | None = None,
    ) -> Field:
        """Solve for a source at range 0 and ``source_depth_m``."""

    def point_loss(
        self,
        horizontal_range_m: float,
        source_depth_m: float,
        receiver_depth_m: float,
        frequency_hz: float,
    ) -> float | None:
        """Closed-form loss between two points, for models that have one.

        Returns ``None`` (the default) when the model needs a section.
        """
        return None

    def point_loss_many(
        self,
        horizontal_range_m: Array,
        source_depth_m: Array,
        receiver_depth_m: float | Array,
        frequency_hz: float,
    ) -> Array:
        """:meth:`point_loss` for many paths at once (override to vectorise).

        The three geometry arguments broadcast against each other.
        """
        r, zs, zr = np.broadcast_arrays(horizontal_range_m, source_depth_m, receiver_depth_m)
        flat = [
            self.point_loss(float(a), float(b), float(c), frequency_hz)
            for a, b, c in zip(r.ravel(), zs.ravel(), zr.ravel(), strict=True)
        ]
        return np.array(flat, dtype=float).reshape(r.shape)


MODELS: Registry[PropagationModel] = Registry("propagation model")
