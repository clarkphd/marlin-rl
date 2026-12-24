"""Navigation: where a platform believes it is.

The world moves each platform's true state. A navigator turns what the
platform's own instruments would report into an estimated position and
heading, and that estimate is what observations and messages carry. The
gap between estimate and truth is the navigation error a real vehicle
accumulates under water.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.core.geometry import wrap_angle
from marlin.core.registry import Registry
from marlin.platforms.state import VehicleState

if TYPE_CHECKING:
    from marlin.platforms.dynamics import Dynamics
    from marlin.world import World

Vector = NDArray[np.float64]


class Navigator(ABC):
    """Maintains ``position`` and ``heading_rad`` estimates."""

    position: Vector
    heading_rad: float
    #: One-sigma horizontal position uncertainty the navigator reports (m).
    uncertainty_m: float = 0.0

    @abstractmethod
    def reset(self, state: VehicleState, rng: np.random.Generator) -> None:
        """Start an episode from a known true state."""

    @abstractmethod
    def update(
        self,
        before: VehicleState,
        after: VehicleState,
        dt: float,
        dynamics: Dynamics,
        world: World,
        rng: np.random.Generator,
    ) -> None:
        """Advance the estimate over one world step."""

    def fix(self, position: ArrayLike, sigma_m: float) -> None:
        """Fuse an external position fix (GPS, acoustic ranging, ...).

        A scalar Kalman update on the horizontal position, weighting the
        fix against the current uncertainty.
        """
        measured = np.asarray(position, dtype=float)
        gain = 1.0
        if self.uncertainty_m > 0.0 or sigma_m > 0.0:
            gain = self.uncertainty_m**2 / (self.uncertainty_m**2 + sigma_m**2)
        self.position[:2] += gain * (measured[:2] - self.position[:2])
        self.uncertainty_m = float(np.sqrt(max(1.0 - gain, 0.0)) * self.uncertainty_m)

    def error_m(self, state: VehicleState) -> float:
        """True horizontal position error (for evaluation only)."""
        return float(np.hypot(*(self.position[:2] - state.position[:2])))


NAVIGATORS: Registry[Navigator] = Registry("navigator")


@NAVIGATORS.register("perfect")
class PerfectNavigation(Navigator):
    """The estimate equals the truth."""

    def reset(self, state: VehicleState, rng: np.random.Generator) -> None:
        self.position = state.position.copy()
        self.heading_rad = state.heading_rad

    def update(
        self,
        before: VehicleState,
        after: VehicleState,
        dt: float,
        dynamics: Dynamics,
        world: World,
        rng: np.random.Generator,
    ) -> None:
        self.position = after.position.copy()
        self.heading_rad = after.heading_rad


@NAVIGATORS.register("dead_reckoning")
class DeadReckoning(Navigator):
    """Dead reckoning from a compass, a speed sensor and a pressure sensor.

    Error sources, each drawn afresh every episode or step:

    * compass: a constant bias (``heading_bias_std_deg``) plus a random
      walk (``heading_walk_deg_per_sqrt_h``), as in a gyrocompass or a
      MEMS inertial unit;
    * speed: a constant scale error (``speed_scale_std``) plus white noise
      on each step's distance (``speed_noise_m_s``);
    * drift: without bottom lock the speed sensor measures speed through
      the water, so the current (and wind leeway) is missed entirely. A
      Doppler velocity log holds bottom lock within
      ``bottom_lock_range_m`` of the seabed and then measures velocity
      over the ground; set it to 0 for a vehicle with no such log;
    * depth: pressure gives depth directly (``depth_noise_m``), so depth
      error does not grow.

    A satellite fix replaces the horizontal estimate whenever the platform
    is shallower than ``surface_fix_depth_m`` (``gps_sigma_m`` accuracy).
    Set ``surface_fix_depth_m`` negative for a platform with no receiver.
    """

    def __init__(
        self,
        heading_bias_std_deg: float = 1.0,
        heading_walk_deg_per_sqrt_h: float = 0.5,
        speed_scale_std: float = 0.01,
        speed_noise_m_s: float = 0.01,
        bottom_lock_range_m: float = 0.0,
        depth_noise_m: float = 0.1,
        surface_fix_depth_m: float = 0.5,
        gps_sigma_m: float = 5.0,
        initial_sigma_m: float = 0.0,
    ) -> None:
        self.heading_bias_std = np.deg2rad(heading_bias_std_deg)
        self.heading_walk = np.deg2rad(heading_walk_deg_per_sqrt_h) / 60.0  # rad per sqrt(s)
        self.speed_scale_std = float(speed_scale_std)
        self.speed_noise_m_s = float(speed_noise_m_s)
        self.bottom_lock_range_m = float(bottom_lock_range_m)
        self.depth_noise_m = float(depth_noise_m)
        self.surface_fix_depth_m = float(surface_fix_depth_m)
        self.gps_sigma_m = float(gps_sigma_m)
        self.initial_sigma_m = float(initial_sigma_m)

    def reset(self, state: VehicleState, rng: np.random.Generator) -> None:
        self._heading_error = float(rng.normal(0.0, self.heading_bias_std))
        self._speed_scale = float(rng.normal(0.0, self.speed_scale_std))
        self.position = state.position.copy()
        if self.initial_sigma_m > 0.0:
            self.position[:2] += rng.normal(0.0, self.initial_sigma_m, 2)
        self.heading_rad = wrap_angle(state.heading_rad + self._heading_error)
        self.uncertainty_m = self.initial_sigma_m

    def update(
        self,
        before: VehicleState,
        after: VehicleState,
        dt: float,
        dynamics: Dynamics,
        world: World,
        rng: np.random.Generator,
    ) -> None:
        self._heading_error += float(rng.normal(0.0, self.heading_walk * np.sqrt(dt)))
        moved = after.position - before.position
        drift = dynamics.drift(before, world) * dt
        altitude = world.ocean.water_depth_at(after.position[0], after.position[1])
        altitude -= after.position[2]
        bottom_lock = dynamics.medium == "water" and 0.0 <= altitude <= self.bottom_lock_range_m
        through_medium = (moved - drift)[:2]
        c, s = np.cos(self._heading_error), np.sin(self._heading_error)
        measured = np.array(
            [
                c * through_medium[0] - s * through_medium[1],
                s * through_medium[0] + c * through_medium[1],
            ]
        ) * (1.0 + self._speed_scale)
        if bottom_lock:
            measured = measured + drift[:2]
        measured = measured + rng.normal(0.0, self.speed_noise_m_s * dt, 2) / np.sqrt(max(dt, 1.0))
        self.position[:2] += measured
        self.position[2] = after.position[2] + float(rng.normal(0.0, self.depth_noise_m))
        self.heading_rad = wrap_angle(after.heading_rad + self._heading_error)
        # Reported uncertainty grows with the error terms the navigator knows it has.
        distance = float(np.hypot(*through_medium))
        growth = distance * np.hypot(self.speed_scale_std, self.heading_bias_std)
        if not bottom_lock:
            growth = np.hypot(growth, float(np.hypot(*drift[:2])))
        self.uncertainty_m = float(np.hypot(self.uncertainty_m, growth))
        if dynamics.medium != "air" and after.position[2] <= self.surface_fix_depth_m:
            self.position[:2] = after.position[:2] + rng.normal(0.0, self.gps_sigma_m, 2)
            self.uncertainty_m = self.gps_sigma_m
