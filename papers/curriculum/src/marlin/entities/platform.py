"""AUV / platform entity.

The platform is the RL agent's embodiment.  It has position, orientation,
velocity, a battery, a sensor, and a movement model.  It records its state
history for the observation system.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from marlin.entities.movement import MovementModel
from marlin.entities.sensor import Sensor, SensorReading


class Platform:
    """Autonomous Underwater Vehicle (AUV).

    Parameters
    ----------
    position : list[float]
        Initial [x, y, z] in metres.
    velocity_ms : float
        Cruise speed (m/s).
    battery_hours : float
        Initial battery life (hours).
    movement : MovementModel
        Movement model for converting actions to motion.
    sensor : Sensor
        Detection sensor.
    max_history : int
        Maximum state history length.
    bathymetry_fn : callable or None
        ``(x, y) → seafloor_depth_m``.  Used to clamp depth so the
        platform cannot tunnel through the seabed.
    min_depth_m : float or None
        Shallowest depth the platform keeps (None: the surface, 0 m).
    min_altitude_m : float or None
        Smallest height above the seabed the platform keeps (None: 0 m).
    dive_reference_depth_m : float or None
        When set, the vertical travel of a step is scaled by
        ``min(1, water depth / dive_reference_depth_m)``.
    """

    def __init__(
        self,
        position: list[float],
        velocity_ms: float = 1.0,
        battery_hours: float = 8.0,
        movement: MovementModel | None = None,
        sensor: Sensor | None = None,
        max_history: int = 50,
        bathymetry_fn: Callable[[float, float], float] | None = None,
        min_depth_m: float | None = None,
        min_altitude_m: float | None = None,
        dive_reference_depth_m: float | None = None,
    ) -> None:
        self.initial_position = np.array(position, dtype=np.float64)
        self.position = self.initial_position.copy()
        self.velocity = velocity_ms
        self.battery_hours = battery_hours
        self.initial_battery = battery_hours
        self.movement = movement
        self.sensor = sensor
        self.max_history = max_history
        self.bathymetry_fn = bathymetry_fn
        self.min_depth_m = min_depth_m
        self.min_altitude_m = min_altitude_m
        self.dive_reference_depth_m = dive_reference_depth_m

        # Orientation: unit vector
        ndim = len(position)
        self.orientation = np.zeros(ndim, dtype=np.float64)
        self.orientation[0] = 1.0  # default: facing +x

        # History
        self.info_history: list[dict] = []
        self._trajectory: list[NDArray] = [self.position.copy()]

    # ── actions ────────────────────────────────────────────────────────

    def take_step(self, action: int | NDArray, dt: float) -> None:
        """Execute one time step.

        1. Convert action to heading via movement model.
        2. Rotate/set orientation.
        3. Move along orientation by ``velocity × dt``.
        4. Decrement battery.
        5. Record state to history.

        Parameters
        ----------
        action
            Action index (discrete) or continuous array.
        dt
            Time step in seconds.
        """
        if self.movement is None:
            return

        motion = self.movement.action_to_motion(action)

        if self.movement.dof == 2:
            # motion is [angle] — apply 2-D rotation
            angle = float(motion[0])
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            ox, oy = self.orientation[0], self.orientation[1]
            self.orientation[0] = cos_a * ox - sin_a * oy
            self.orientation[1] = sin_a * ox + cos_a * oy
            # Normalise
            norm = np.linalg.norm(self.orientation[:2])
            if norm > 1e-8:
                self.orientation[:2] /= norm
        else:
            # motion is [dx, dy, dz] — set directly
            self.orientation = motion / (np.linalg.norm(motion) + 1e-12)

        # Move
        displacement = self.orientation * self.velocity * dt
        # Shelf water: scale the vertical travel to the water column, so a
        # pitch action is a depth adjustment and not a jump to the surface
        # or the seabed (the horizontal travel keeps its nominal value).
        if len(self.position) > 2:
            displacement[2] *= self.vertical_scale()
        self.position += displacement

        # Clamp depth to seafloor (prevent tunnelling through seabed) and to
        # the surface — an AUV cannot leave the water. Configs with
        # out-of-bounds termination still end the episode (the hit_surface
        # check is `z <= 0`, which the clamp leaves true); configs without
        # it get a non-terminating surface, so a minimum-time reward offers
        # no cheap early-exit at the surface. Where min_depth_m or
        # min_altitude_m is set the band narrows by those margins; water too
        # shallow for both holds the platform at mid-water.
        if len(self.position) > 2:
            shallowest, deepest = self.depth_band()
            if self.position[2] > deepest:
                self.position[2] = deepest
            if self.position[2] < shallowest:
                self.position[2] = shallowest

        # Battery
        self.battery_hours -= dt / 3600.0

        # History
        state = {
            "position": self.position.copy(),
            "orientation": self.orientation.copy(),
            "battery": self.battery_hours,
            "snr": 0.0,
            "detected": False,
        }
        self.info_history.append(state)
        if len(self.info_history) > self.max_history:
            self.info_history = self.info_history[-self.max_history :]

        self._trajectory.append(self.position.copy())

    def vertical_scale(self) -> float:
        """Factor applied to the vertical travel of a step where the platform is (1 without depth scaling)."""
        if self.dive_reference_depth_m is None or self.bathymetry_fn is None or len(self.position) < 3:
            return 1.0
        water = float(self.bathymetry_fn(float(self.position[0]), float(self.position[1])))
        return min(1.0, max(water, 0.0) / self.dive_reference_depth_m)

    def depth_band(self) -> tuple[float, float]:
        """Shallowest and deepest depth (m) the platform may hold where it is (the clamp of ``take_step``)."""
        shallowest = self.min_depth_m or 0.0
        if self.bathymetry_fn is None or len(self.position) < 3:
            return shallowest, float("inf")
        water = float(self.bathymetry_fn(float(self.position[0]), float(self.position[1])))
        deepest = water - (self.min_altitude_m or 0.0)
        if deepest < shallowest:
            shallowest = deepest = max(0.5 * water, 0.0)
        return shallowest, deepest

    def action_sizes(self, dt: float) -> NDArray[np.float64]:
        """Size of the steepest pitch action where the platform is: ``[depth change in one step (m), effective
        pitch angle (rad), depth change as a fraction of the depth band]``. The gentler pitch actions scale with
        the sine of their angle. Zeros for a movement model without pitch actions."""
        angles = getattr(self.movement, "_dive_angles", None)
        if not angles or len(self.position) < 3:
            return np.zeros(3, dtype=np.float64)
        steepest = float(max(angles))
        travel = self.velocity * dt
        dz = travel * np.sin(steepest) * self.vertical_scale()
        pitch = float(np.arctan2(dz, travel * np.cos(steepest)))
        shallowest, deepest = self.depth_band()
        band = deepest - shallowest
        fraction = 1.0 if band <= dz else (dz / band if np.isfinite(band) else 0.0)
        return np.array([dz, pitch, fraction], dtype=np.float64)

    def take_reading(
        self,
        source_level: float,
        noise_level: float,
        transmission_loss: float,
    ) -> SensorReading:
        """Take a sensor reading and update history."""
        if self.sensor is None:
            from marlin.entities.sensor import SensorReading

            return SensorReading(snr=0.0, detected=False, probability=0.0)

        reading = self.sensor.take_reading(source_level, noise_level, transmission_loss)
        if self.info_history:
            self.info_history[-1]["snr"] = reading.snr
            self.info_history[-1]["detected"] = reading.detected
        return reading

    # ── reset ──────────────────────────────────────────────────────────

    def reset(self, position: NDArray | None = None) -> None:
        """Reset platform to initial or specified position."""
        if position is not None:
            self.position = np.array(position, dtype=np.float64)
        else:
            self.position = self.initial_position.copy()

        self.orientation = np.zeros_like(self.position)
        self.orientation[0] = 1.0
        self.battery_hours = self.initial_battery
        self.info_history.clear()
        self._trajectory = [self.position.copy()]

    # ── properties ────────────────────────────────────────────────────

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.position[0]), float(self.position[1])

    @property
    def depth(self) -> float:
        return float(self.position[2]) if len(self.position) > 2 else 0.0

    @property
    def trajectory(self) -> NDArray:
        """Full trajectory as (N, ndim) array."""
        return np.array(self._trajectory)

    @property
    def heading_deg(self) -> float:
        """Current heading in degrees from +x axis."""
        return float(np.degrees(np.arctan2(self.orientation[1], self.orientation[0])))

    def range_to(self, target_xy: tuple[float, float]) -> float:
        """Horizontal range to a target (x, y) in metres."""
        return float(
            np.hypot(self.position[0] - target_xy[0], self.position[1] - target_xy[1])
        )
