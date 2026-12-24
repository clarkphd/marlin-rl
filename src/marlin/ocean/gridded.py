"""An ocean read from data: gridded bathymetry and measured sound speed profiles."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.core.frame import Frame
from marlin.ocean.base import OCEANS, Ocean, Seabed
from marlin.ocean.currents import CURRENTS, CurrentField

Array = NDArray[np.float64]


@OCEANS.register("gridded")
class GriddedOcean(Ocean):
    """A real site: a bathymetry grid and a set of sound speed profiles.

    ``bathymetry`` names a NetCDF file of seabed elevation on longitude and
    latitude (GEBCO's layout: variable ``elevation``, metres, positive up).
    The domain is the scenario's ``frame``; without one it is the extent of
    the file.

    ``sound_speed`` names an ``.npz`` file with ``depths`` (Nz) and
    ``profiles`` (Np, Nz), for example one profile per date from a
    reanalysis. ``profile`` chooses what an episode sees: ``"random"``
    draws one of them at every reset, ``"median"`` uses their point-wise
    median, and an integer picks one. The profile is the same across the
    domain; below the last valid level it is held constant.
    """

    def __init__(
        self,
        bathymetry: str,
        sound_speed: str,
        profile: str | int = "random",
        vertical_spacing_m: float = 5.0,
        max_depth_m: float | None = None,
        elevation_variable: str = "elevation",
        seabed: Mapping[str, float] | None = None,
        current: Mapping[str, Any] | CurrentField | None = None,
        frame: Frame | None = None,
    ) -> None:
        import xarray as xr

        with xr.open_dataset(Path(bathymetry)) as data:
            lon = np.asarray(data["lon"], dtype=float)
            lat = np.asarray(data["lat"], dtype=float)
            depth = -np.asarray(data[elevation_variable].transpose("lat", "lon"), dtype=float)
        depth = np.clip(depth, 0.0, None)
        if frame is None:
            frame = Frame(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()))
        self.frame = frame
        gx, _ = frame.to_local(lon, np.full_like(lon, lat.mean()))
        _, gy = frame.to_local(np.full_like(lat, lon.mean()), lat)
        self._gx, self._gy, self._grid = gx, gy, np.ascontiguousarray(depth.T)
        self._gx_list, self._gy_list = gx.tolist(), gy.tolist()
        self._x0, self._x1 = float(gx[0]), float(gx[-1])
        self._y0, self._y1 = float(gy[0]), float(gy[-1])
        inside = depth[np.ix_((gy >= 0) & (gy <= frame.y_size), (gx >= 0) & (gx <= frame.x_size))]
        deepest = float(inside.max()) if max_depth_m is None else float(max_depth_m)
        depths = np.arange(0.0, deepest + 1.5 * vertical_spacing_m, vertical_spacing_m)
        if isinstance(current, Mapping):
            current = CURRENTS.create(current)
        super().__init__(frame.x_size, frame.y_size, depths, current)

        with np.load(Path(sound_speed)) as stored:
            source_depths = np.asarray(stored["depths"], dtype=float)
            profiles = np.asarray(stored["profiles"], dtype=float)
        self._profiles = np.array([self._to_grid(source_depths, p) for p in profiles])
        if profile not in ("random", "median") and not isinstance(profile, int):
            raise ValueError("profile is 'random', 'median' or an index")
        self._choice = profile
        self._profile = np.median(self._profiles, axis=0)
        if isinstance(profile, int):
            self._profile = self._profiles[profile]
        self._seabed = Seabed(**(seabed or {}))
        self.seabed_gradient_per_s = self._seabed.gradient_per_s
        self.seabed_gradient_layer_m = self._seabed.gradient_layer_m

    def _to_grid(self, source_depths: Array, profile: Array) -> Array:
        valid = np.isfinite(profile)
        return np.asarray(np.interp(self.depths, source_depths[valid], profile[valid]))

    @property
    def n_profiles(self) -> int:
        return len(self._profiles)

    def reset(self, rng: np.random.Generator) -> None:
        if self._choice == "random":
            # The version is the profile's index, so propagation fields solved
            # for a profile are reused whenever it is drawn again.
            self.version = int(rng.integers(len(self._profiles)))
            self._profile = self._profiles[self.version]

    def sound_speed(self, x: Array, y: Array, time_s: float = 0.0) -> Array:
        return np.broadcast_to(self._profile, (np.size(x), self._profile.size)).copy()

    def water_depth_at(self, x: float, y: float) -> float:
        # The scalar form of ``water_depth``; vehicle dynamics call it every sub-step.
        gx, gy, grid = self._gx, self._gy, self._grid
        px = min(max(float(x), self._x0), self._x1)
        py = min(max(float(y), self._y0), self._y1)
        i = min(max(bisect_left(self._gx_list, px) - 1, 0), gx.size - 2)
        j = min(max(bisect_left(self._gy_list, py) - 1, 0), gy.size - 2)
        u = (px - self._gx_list[i]) / (self._gx_list[i + 1] - self._gx_list[i])
        v = (py - self._gy_list[j]) / (self._gy_list[j + 1] - self._gy_list[j])
        depth = (
            grid[i, j] * (1 - u) * (1 - v)
            + grid[i + 1, j] * u * (1 - v)
            + grid[i, j + 1] * (1 - u) * v
            + grid[i + 1, j + 1] * u * v
        )
        return float(min(max(depth, 0.0), self.z_size))

    def water_depth(self, x: Array, y: Array) -> Array:
        # Bilinear interpolation, holding the edge value outside the grid.
        gx, gy, grid = self._gx, self._gy, self._grid
        px = np.clip(np.asarray(x, dtype=float), gx[0], gx[-1])
        py = np.clip(np.asarray(y, dtype=float), gy[0], gy[-1])
        i = np.clip(np.searchsorted(gx, px) - 1, 0, gx.size - 2)
        j = np.clip(np.searchsorted(gy, py) - 1, 0, gy.size - 2)
        u = (px - gx[i]) / (gx[i + 1] - gx[i])
        v = (py - gy[j]) / (gy[j + 1] - gy[j])
        depth = (
            grid[i, j] * (1 - u) * (1 - v)
            + grid[i + 1, j] * u * (1 - v)
            + grid[i, j + 1] * (1 - u) * v
            + grid[i + 1, j + 1] * u * v
        )
        return np.asarray(np.clip(depth, 0.0, self.z_size))

    def seabed(self, x: Array, y: Array) -> tuple[Array, Array, Array]:
        shape = np.shape(x)
        s = self._seabed
        return (
            np.full(shape, s.density_g_cm3),
            np.full(shape, s.speed_ratio),
            np.full(shape, s.attenuation_db_per_wavelength),
        )
