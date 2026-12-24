"""Idealised oceans: an analytic profile over a simple seabed."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.ocean.base import OCEANS, Ocean, Seabed
from marlin.ocean.currents import CURRENTS, CurrentField

Array = NDArray[np.float64]


def munk_profile(
    depths: ArrayLike, axis_depth_m: float = 1300.0, axis_speed_m_s: float = 1500.0
) -> Array:
    """Munk's canonical deep-water profile (W. H. Munk, J. Acoust. Soc. Am. 55, 1974)."""
    epsilon = 7.37e-3
    eta = 2.0 * (np.asarray(depths, dtype=np.float64) - axis_depth_m) / axis_depth_m
    return axis_speed_m_s * (1.0 + epsilon * (eta - 1.0 + np.exp(-eta)))


def _profile(spec: Mapping[str, Any] | str, depths: Array) -> Array:
    if isinstance(spec, str):
        spec = {"type": spec}
    params = dict(spec)
    kind = params.pop("type")
    if kind == "munk":
        return munk_profile(depths, **params)
    if kind == "isovelocity":
        return np.full(depths.shape, float(params.get("speed_m_s", 1500.0)))
    if kind == "linear":
        surface = float(params.get("surface_speed_m_s", 1500.0))
        return surface + float(params.get("gradient_per_s", 0.017)) * depths
    if kind == "table":
        return np.interp(depths, params["depths_m"], params["speeds_m_s"])
    raise ValueError(f"unknown sound speed profile '{kind}'")


@OCEANS.register("idealised")
class IdealisedOcean(Ocean):
    """One sound speed profile everywhere, over a flat or sloping seabed.

    ``bathymetry`` is ``{"type": "flat", "depth_m": ...}`` or
    ``{"type": "slope", "depth_m": ..., "slope_deg": ..., "direction_deg": ...}``
    where ``depth_m`` is the depth at the domain centre and the seabed
    deepens in ``direction_deg``.
    """

    def __init__(
        self,
        x_km: float = 40.0,
        y_km: float = 40.0,
        z_m: float = 4000.0,
        vertical_spacing_m: float = 10.0,
        sound_speed: Mapping[str, Any] | str = "munk",
        bathymetry: Mapping[str, Any] | None = None,
        seabed: Mapping[str, float] | None = None,
        current: Mapping[str, Any] | CurrentField | None = None,
    ) -> None:
        depths = np.arange(0.0, z_m + vertical_spacing_m / 2, vertical_spacing_m)
        if isinstance(current, Mapping):
            current = CURRENTS.create(current)
        super().__init__(x_km * 1000.0, y_km * 1000.0, depths, current)
        self._profile = _profile(sound_speed, self.depths)
        bathymetry = dict(bathymetry or {"type": "flat", "depth_m": z_m})
        self._bathymetry_type = bathymetry.pop("type", "flat")
        if self._bathymetry_type not in ("flat", "slope"):
            raise ValueError(f"unknown bathymetry '{self._bathymetry_type}'")
        self._depth = float(bathymetry.get("depth_m", z_m))
        self._slope = float(np.tan(np.deg2rad(bathymetry.get("slope_deg", 0.0))))
        self._slope_direction = np.deg2rad(bathymetry.get("direction_deg", 0.0))
        self._seabed = Seabed(**(seabed or {}))
        self.seabed_gradient_per_s = self._seabed.gradient_per_s
        self.seabed_gradient_layer_m = self._seabed.gradient_layer_m

    def sound_speed(self, x: Array, y: Array, time_s: float = 0.0) -> Array:
        return np.broadcast_to(self._profile, (np.size(x), self._profile.size)).copy()

    def water_depth(self, x: Array, y: Array) -> Array:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if self._bathymetry_type == "flat":
            return np.full(x.shape, self._depth)
        along = (x - self.x_size / 2) * np.cos(self._slope_direction) + (
            y - self.y_size / 2
        ) * np.sin(self._slope_direction)
        return np.clip(self._depth + self._slope * along, 0.0, self.z_size)

    def seabed(self, x: Array, y: Array) -> tuple[Array, Array, Array]:
        shape = np.shape(x)
        s = self._seabed
        return (
            np.full(shape, s.density_g_cm3),
            np.full(shape, s.speed_ratio),
            np.full(shape, s.attenuation_db_per_wavelength),
        )
