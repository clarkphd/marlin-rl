"""Wind fields.

Wind enters MARLIN in three places: it drifts surface craft, it carries
aircraft, and its 10 m speed sets the wind-driven part of ambient noise.
Height is metres above the sea surface (the negative of z).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.core.registry import Registry

Array = NDArray[np.float64]

REFERENCE_HEIGHT_M = 10.0


class WindField(ABC):
    @abstractmethod
    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        """Air velocity ``[u east, v north, w down]`` in m/s at a point."""

    def speed_10m(self, position: ArrayLike, time_s: float = 0.0) -> float:
        """Wind speed at the 10 m reference height above the point."""
        p = np.asarray(position, dtype=float)
        at_10m = np.array([p[0], p[1], -REFERENCE_HEIGHT_M])
        return float(np.linalg.norm(self.velocity(at_10m, time_s)[:2]))


WINDS: Registry[WindField] = Registry("wind")


@WINDS.register("calm")
class Calm(WindField):
    """No wind."""

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        return np.zeros(3)


@WINDS.register("power_law")
class PowerLawWind(WindField):
    """Wind shear by the power law ``U(h) = U10 (h / 10)^alpha``.

    ``alpha`` = 0.11 is the usual value over open sea (Hsu, Meindl and
    Gilhousen, J. Appl. Meteorol. 33, 1994). ``veer_deg_per_km`` turns the
    wind direction with height. Below ``minimum_height_m`` the speed is
    held at its value there.
    """

    def __init__(
        self,
        speed_10m_m_s: float = 5.0,
        direction_deg: float = 0.0,
        alpha: float = 0.11,
        veer_deg_per_km: float = 0.0,
        minimum_height_m: float = 1.0,
    ) -> None:
        self._speed = float(speed_10m_m_s)
        self._direction = np.deg2rad(direction_deg)
        self._alpha = float(alpha)
        self._veer = np.deg2rad(veer_deg_per_km) / 1000.0
        self._floor = float(minimum_height_m)

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        height = max(-float(np.asarray(position, dtype=float)[2]), self._floor)
        speed = self._speed * (height / REFERENCE_HEIGHT_M) ** self._alpha
        direction = self._direction + self._veer * height
        return np.array([speed * np.cos(direction), speed * np.sin(direction), 0.0])


@WINDS.register("log_law")
class LogLawWind(WindField):
    """Neutral surface-layer shear, ``U(h) = (u* / k) ln(h / z0)``.

    Defined by the 10 m speed and the roughness length ``z0`` (about
    0.0002 m for open sea; WMO Guide to Instruments, No. 8).
    """

    def __init__(
        self,
        speed_10m_m_s: float = 5.0,
        direction_deg: float = 0.0,
        roughness_length_m: float = 2e-4,
    ) -> None:
        self._speed = float(speed_10m_m_s)
        self._direction = np.deg2rad(direction_deg)
        self._z0 = float(roughness_length_m)

    def velocity(self, position: ArrayLike, time_s: float = 0.0) -> Array:
        height = max(-float(np.asarray(position, dtype=float)[2]), 10.0 * self._z0)
        speed = self._speed * np.log(height / self._z0) / np.log(REFERENCE_HEIGHT_M / self._z0)
        return np.array([speed * np.cos(self._direction), speed * np.sin(self._direction), 0.0])
