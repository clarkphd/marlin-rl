"""The local frame: metres east and north of a geographic origin."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

#: Mean Earth radius (m), IUGG.
EARTH_RADIUS_M = 6_371_008.8


@dataclass(frozen=True)
class Frame:
    """Maps longitude and latitude to local x (east) and y (north) in metres.

    The origin is the south-west corner of the domain. The mapping is an
    equirectangular projection about the domain's central latitude, which
    is accurate to better than 0.1 % over boxes a few hundred kilometres
    across away from the poles.
    """

    lon_min: float
    lat_min: float
    lon_max: float
    lat_max: float

    @property
    def _cos(self) -> float:
        return float(np.cos(np.deg2rad(0.5 * (self.lat_min + self.lat_max))))

    @property
    def x_size(self) -> float:
        return float(np.deg2rad(self.lon_max - self.lon_min) * EARTH_RADIUS_M * self._cos)

    @property
    def y_size(self) -> float:
        return float(np.deg2rad(self.lat_max - self.lat_min) * EARTH_RADIUS_M)

    def to_local(self, lon: ArrayLike, lat: ArrayLike) -> tuple[Array, Array]:
        x = np.deg2rad(np.asarray(lon, dtype=float) - self.lon_min) * EARTH_RADIUS_M * self._cos
        y = np.deg2rad(np.asarray(lat, dtype=float) - self.lat_min) * EARTH_RADIUS_M
        return x, y

    def to_geographic(self, x: ArrayLike, y: ArrayLike) -> tuple[Array, Array]:
        lon = self.lon_min + np.rad2deg(np.asarray(x, dtype=float) / (EARTH_RADIUS_M * self._cos))
        lat = self.lat_min + np.rad2deg(np.asarray(y, dtype=float) / EARTH_RADIUS_M)
        return lon, lat
