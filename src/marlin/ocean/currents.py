"""Ocean currents: the water velocity that carries every platform."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.core.registry import Registry

Array = NDArray[np.float64]


class CurrentField(ABC):
    @abstractmethod
    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        """Water velocity ``[u east, v north, w down]`` in m/s at a point."""


CURRENTS: Registry[CurrentField] = Registry("current")


@CURRENTS.register("none")
class NoCurrent(CurrentField):
    """Still water."""

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        return np.zeros(3)


@CURRENTS.register("uniform")
class UniformCurrent(CurrentField):
    """The same horizontal current everywhere."""

    def __init__(self, east_m_s: float = 0.0, north_m_s: float = 0.0) -> None:
        self._velocity = np.array([east_m_s, north_m_s, 0.0])

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        return self._velocity.copy()


@CURRENTS.register("sheared")
class ShearedCurrent(CurrentField):
    """A surface current that decays exponentially with depth.

    ``scale_depth_m`` is the depth at which the speed has fallen to 1/e of
    its surface value. An optional rotation with depth gives an Ekman-like
    spiral (``turn_deg_per_scale`` degrees per scale depth).
    """

    def __init__(
        self,
        east_m_s: float = 0.0,
        north_m_s: float = 0.0,
        scale_depth_m: float = 100.0,
        turn_deg_per_scale: float = 0.0,
    ) -> None:
        if scale_depth_m <= 0:
            raise ValueError("scale_depth_m must be positive")
        self._surface = np.array([east_m_s, north_m_s])
        self._scale = float(scale_depth_m)
        self._turn = np.deg2rad(turn_deg_per_scale)

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        z = max(float(np.asarray(position, dtype=float)[2]), 0.0)
        ratio = z / self._scale
        angle = self._turn * ratio
        c, s = np.cos(angle), np.sin(angle)
        u, v = self._surface * np.exp(-ratio)
        return np.array([c * u - s * v, s * u + c * v, 0.0])


@CURRENTS.register("tidal")
class TidalCurrent(CurrentField):
    """A rectilinear tidal stream, sinusoidal in time, on a steady current."""

    def __init__(
        self,
        amplitude_m_s: float = 0.5,
        direction_deg: float = 0.0,
        period_h: float = 12.42,
        phase_deg: float = 0.0,
        mean_east_m_s: float = 0.0,
        mean_north_m_s: float = 0.0,
    ) -> None:
        d = np.deg2rad(direction_deg)
        self._axis = np.array([np.cos(d), np.sin(d), 0.0])
        self._amplitude = float(amplitude_m_s)
        self._omega = 2.0 * np.pi / (period_h * 3600.0)
        self._phase = np.deg2rad(phase_deg)
        self._mean = np.array([mean_east_m_s, mean_north_m_s, 0.0])

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        return self._mean + self._axis * self._amplitude * np.sin(
            self._omega * time_s + self._phase
        )


class LayerCurrent(CurrentField):
    """A current read from two data layers: eastward and northward speed (m/s).

    This is how reanalysis, forecast or measured currents enter: load each
    component as a :class:`~marlin.data.Layer` and name the pair here.
    """

    def __init__(self, east: Any, north: Any) -> None:
        self._east, self._north = east, north

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        return np.array(
            [self._east.sample(position, time_s), self._north.sample(position, time_s), 0.0]
        )
