"""Data layers.

A layer is a named quantity that can be sampled anywhere in the world:
``world.layers["chlorophyll"].sample(position, time_s)``. Layers are how
any dataset enters MARLIN, whatever it describes (current components,
temperature, chlorophyll, animal density, shipping density, ice cover).
Physics models can be driven by layers, observation and reward terms can
read them, and none of those need to know where the numbers came from.

Three kinds cover most data:

* :class:`GridLayer` for values on a regular grid in x, y and optionally
  depth and time (model output, satellite products, reanalyses);
* :class:`PointLayer` for scattered observations (sightings, casts,
  station data);
* :class:`ConstantLayer` for a single value.

``marlin.data.io`` builds them from NetCDF, Zarr and CSV files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from marlin.core.registry import Registry

Array = NDArray[np.float64]


class Layer(ABC):
    #: Unit of the sampled values, for labels and checks.
    units: str = ""
    #: Where the data came from (product id, DOI, file) for provenance.
    source: str = ""

    @abstractmethod
    def sample(self, position: ArrayLike, time_s: float = 0.0) -> float:
        """Value at ``[x, y, z]`` (m, local frame) and ``time_s`` from the episode start."""

    def sample_many(self, positions: ArrayLike, time_s: float = 0.0) -> Array:
        """Values at N positions, shape ``(N,)``."""
        return np.array([self.sample(p, time_s) for p in np.atleast_2d(positions)])


LAYERS: Registry[Layer] = Registry("layer")


@LAYERS.register("constant")
class ConstantLayer(Layer):
    """The same value everywhere."""

    def __init__(self, value: float, units: str = "", source: str = "") -> None:
        self._value = float(value)
        self.units, self.source = units, source

    def sample(self, position: ArrayLike, time_s: float = 0.0) -> float:
        return self._value


@LAYERS.register("grid")
class GridLayer(Layer):
    """Values on a regular grid, interpolated linearly.

    ``values`` has one axis per coordinate given, in the order x, y, depth,
    time: ``(Nx, Ny)``, ``(Nx, Ny, Nz)``, ``(Nx, Ny, Nt)`` (pass
    ``depths_m=None``) or ``(Nx, Ny, Nz, Nt)``. Outside the grid the
    nearest edge value is used. Missing values (NaN, as on land) are
    filled from the nearest valid cell in the horizontal.
    """

    def __init__(
        self,
        x_m: ArrayLike,
        y_m: ArrayLike,
        values: ArrayLike,
        depths_m: ArrayLike | None = None,
        times_s: ArrayLike | None = None,
        units: str = "",
        source: str = "",
    ) -> None:
        axes = [np.asarray(x_m, dtype=float), np.asarray(y_m, dtype=float)]
        self._has_depth = depths_m is not None
        self._has_time = times_s is not None
        if depths_m is not None:
            axes.append(np.asarray(depths_m, dtype=float))
        if times_s is not None:
            axes.append(np.asarray(times_s, dtype=float))
        data = np.asarray(values, dtype=float)
        if data.shape != tuple(a.size for a in axes):
            raise ValueError(
                f"values has shape {data.shape}; the coordinates need {tuple(a.size for a in axes)}"
            )
        # A coordinate of length one cannot be interpolated along: drop it.
        keep = [a.size > 1 for a in axes]
        self._use = keep
        self._axes = [a for a, k in zip(axes, keep, strict=True) if k]
        data = _fill_missing(data).reshape([a.size for a in self._axes])
        self._low = np.array([a[0] for a in self._axes])
        self._high = np.array([a[-1] for a in self._axes])
        self._interp = RegularGridInterpolator(self._axes, data, method="linear")
        self.units, self.source = units, source

    def _points(self, positions: Array, time_s: float) -> Array:
        columns = [positions[:, 0], positions[:, 1]]
        if self._has_depth:
            columns.append(positions[:, 2])
        if self._has_time:
            columns.append(np.full(positions.shape[0], time_s))
        chosen = [c for c, k in zip(columns, self._use, strict=True) if k]
        return np.clip(np.column_stack(chosen), self._low, self._high)

    def sample(self, position: ArrayLike, time_s: float = 0.0) -> float:
        return float(self.sample_many(np.asarray(position, dtype=float)[None, :], time_s)[0])

    def sample_many(self, positions: ArrayLike, time_s: float = 0.0) -> Array:
        return np.asarray(self._interp(self._points(np.atleast_2d(positions), time_s)))


def _fill_missing(data: Array) -> Array:
    """Replace NaNs by the nearest valid value in the same horizontal slab."""
    if not np.isnan(data).any():
        return data
    out = data.copy()
    flat = out.reshape(out.shape[0], out.shape[1], -1)
    ix, iy = np.meshgrid(np.arange(out.shape[0]), np.arange(out.shape[1]), indexing="ij")
    cells = np.column_stack([ix.ravel(), iy.ravel()])
    for k in range(flat.shape[2]):
        slab = flat[:, :, k].ravel()
        valid = ~np.isnan(slab)
        if valid.all():
            continue
        if not valid.any():
            raise ValueError("a grid layer has a level with no valid data")
        _, nearest = cKDTree(cells[valid]).query(cells[~valid])
        slab[~valid] = slab[valid][nearest]
        flat[:, :, k] = slab.reshape(out.shape[0], out.shape[1])
    return out


@LAYERS.register("points")
class PointLayer(Layer):
    """Scattered observations, interpolated by inverse-distance weighting.

    ``positions_m`` is ``(N, 2)`` or ``(N, 3)``. The value at a point is
    the weighted mean of the ``neighbours`` nearest observations with
    weights ``1 / distance^power``; beyond ``max_distance_m`` from every
    observation the layer returns ``fill``.
    """

    def __init__(
        self,
        positions_m: ArrayLike,
        values: ArrayLike,
        neighbours: int = 4,
        power: float = 2.0,
        max_distance_m: float | None = None,
        fill: float = 0.0,
        units: str = "",
        source: str = "",
    ) -> None:
        points = np.atleast_2d(np.asarray(positions_m, dtype=float))
        self._values = np.asarray(values, dtype=float)
        if points.shape[0] != self._values.size:
            raise ValueError("positions_m and values need the same number of rows")
        self._dims = points.shape[1]
        self._tree = cKDTree(points)
        self._k = min(int(neighbours), self._values.size)
        self._power = float(power)
        self._max = np.inf if max_distance_m is None else float(max_distance_m)
        self._fill = float(fill)
        self.units, self.source = units, source

    def sample(self, position: ArrayLike, time_s: float = 0.0) -> float:
        query = np.asarray(position, dtype=float)[: self._dims]
        distance, index = self._tree.query(query, k=self._k)
        distance, index = np.atleast_1d(distance), np.atleast_1d(index)
        if distance[0] > self._max:
            return self._fill
        if distance[0] == 0.0:
            return float(self._values[index[0]])
        weights = 1.0 / distance**self._power
        return float(np.sum(weights * self._values[index]) / np.sum(weights))


def layer_current(east: Layer, north: Layer) -> Sequence[Layer]:
    """The pair of layers a layer-driven current field reads (east, north)."""
    return (east, north)
