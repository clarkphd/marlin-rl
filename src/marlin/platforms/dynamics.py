"""Vehicle dynamics: how a command and the environment move a platform.

Every model works in one medium. In ``water`` the platform is carried by
the ocean current and kept between the surface and the seabed. On the
``surface`` it stays at z = 0 and is carried by the surface current plus a
fraction of the wind (leeway). In ``air`` it is carried by the wind at its
height, which is where wind shear acts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from marlin.core.geometry import wrap_angle
from marlin.core.registry import Registry
from marlin.platforms.state import Command, VehicleState

if TYPE_CHECKING:
    from marlin.world import World

Vector = NDArray[np.float64]

MEDIA = ("water", "surface", "air")


class Dynamics(ABC):
    medium: str = "water"
    #: Fraction of the 10 m wind speed added to a surface platform's drift.
    leeway: float = 0.0

    @abstractmethod
    def advance(self, state: VehicleState, command: Command, dt: float, world: World) -> None:
        """Move ``state`` forward by ``dt`` seconds under ``command``."""

    def reset(self, state: VehicleState) -> None:
        """Called when the platform is placed at the start of an episode."""

    def drift(self, state: VehicleState, world: World) -> Vector:
        """Velocity of the surrounding medium at the platform (m/s)."""
        if self.medium == "air":
            return world.wind.velocity(state.position, world.time_s)
        current = world.ocean.current.velocity(state.position, world.time_s)
        if self.medium == "surface" and self.leeway:
            wind = world.wind.velocity(np.array([*state.position[:2], -10.0]), world.time_s)
            current = current + self.leeway * np.array([wind[0], wind[1], 0.0])
        return current

    def constrain(self, state: VehicleState, world: World) -> None:
        """Keep the platform inside its medium."""
        p = state.position
        if self.medium == "surface":
            p[2] = 0.0
        elif self.medium == "air":
            p[2] = min(p[2], 0.0)
        else:
            floor = min(world.ocean.water_depth_at(p[0], p[1]), world.ocean.z_size)
            p[2] = min(max(p[2], 0.0), floor)


DYNAMICS: Registry[Dynamics] = Registry("dynamics")


def _clamp(value: float, low: float, high: float) -> float:
    """``np.clip`` for one number, without the array overhead."""
    return float(min(max(value, low), high))


def _check_medium(medium: str) -> str:
    if medium not in MEDIA:
        raise ValueError(f"medium must be one of {MEDIA}; got '{medium}'")
    return medium


@DYNAMICS.register("fixed")
class Fixed(Dynamics):
    """A platform that does not move: a moored buoy or a bottomed source."""

    def __init__(self, medium: str = "water") -> None:
        self.medium = _check_medium(medium)

    def advance(self, state: VehicleState, command: Command, dt: float, world: World) -> None:
        state.velocity = np.zeros(3)


@DYNAMICS.register("drifter")
class Drifter(Dynamics):
    """No propulsion: the platform goes where the current and wind take it."""

    def __init__(self, medium: str = "surface", leeway: float = 0.03) -> None:
        self.medium = _check_medium(medium)
        self.leeway = float(leeway)

    def advance(self, state: VehicleState, command: Command, dt: float, world: World) -> None:
        state.velocity = self.drift(state, world)
        state.position += state.velocity * dt
        self.constrain(state, world)


@DYNAMICS.register("ideal")
class IdealStep(Dynamics):
    """The commanded heading and pitch take effect at once, at constant speed.

    The simplest model: one straight leg per decision step. It ignores how
    long a vehicle takes to turn, so it suits long decision steps.
    """

    def __init__(self, speed_m_s: float = 1.0, medium: str = "water", leeway: float = 0.0) -> None:
        self.speed_m_s = float(speed_m_s)
        self.medium = _check_medium(medium)
        self.leeway = float(leeway)

    def reset(self, state: VehicleState) -> None:
        state.speed_m_s = self.speed_m_s

    def advance(self, state: VehicleState, command: Command, dt: float, world: World) -> None:
        if command.heading_rad is not None:
            state.heading_rad = wrap_angle(command.heading_rad)
        if command.pitch_rad is not None:
            state.pitch_rad = command.pitch_rad
        if command.speed_m_s is not None:
            state.speed_m_s = command.speed_m_s
        state.velocity = state.direction() * state.speed_m_s + self.drift(state, world)
        state.position += state.velocity * dt
        self.constrain(state, world)


@DYNAMICS.register("kinematic")
class Kinematic(Dynamics):
    """A vehicle with limited turn rate, pitch and acceleration.

    Heading, pitch and speed move towards their set-points at bounded
    rates, integrated in sub-steps of ``substep_s`` with the drift sampled
    at each. With a ``depth_m`` command the vehicle pitches towards the
    depth and levels off on reaching it. The same model serves underwater
    vehicles, surface vessels (``medium="surface"``) and aircraft
    (``medium="air"``, where a ``depth_m`` command of -500 means 500 m
    altitude).
    """

    def __init__(
        self,
        cruise_speed_m_s: float = 1.5,
        min_speed_m_s: float = 0.0,
        max_speed_m_s: float = 2.5,
        acceleration_m_s2: float = 0.05,
        max_turn_rate_deg_s: float = 3.0,
        max_pitch_deg: float = 20.0,
        max_pitch_rate_deg_s: float = 2.0,
        medium: str = "water",
        leeway: float = 0.0,
        substep_s: float = 5.0,
    ) -> None:
        if not 0.0 <= min_speed_m_s <= cruise_speed_m_s <= max_speed_m_s:
            raise ValueError("need min_speed <= cruise_speed <= max_speed")
        self.cruise_speed_m_s = float(cruise_speed_m_s)
        self.min_speed_m_s = float(min_speed_m_s)
        self.max_speed_m_s = float(max_speed_m_s)
        self.acceleration_m_s2 = float(acceleration_m_s2)
        self.max_turn_rate = np.deg2rad(max_turn_rate_deg_s)
        self.max_pitch = np.deg2rad(max_pitch_deg)
        self.max_pitch_rate = np.deg2rad(max_pitch_rate_deg_s)
        self.medium = _check_medium(medium)
        self.leeway = float(leeway)
        self.substep_s = float(substep_s)

    def reset(self, state: VehicleState) -> None:
        state.speed_m_s = self.cruise_speed_m_s

    def advance(self, state: VehicleState, command: Command, dt: float, world: World) -> None:
        start = state.position.copy()
        steps = max(int(np.ceil(dt / self.substep_s)), 1)
        h = dt / steps
        target_speed = (
            None
            if command.speed_m_s is None
            else _clamp(command.speed_m_s, self.min_speed_m_s, self.max_speed_m_s)
        )
        for _ in range(steps):
            if command.heading_rad is not None:
                error = wrap_angle(command.heading_rad - state.heading_rad)
                turn = _clamp(error, -self.max_turn_rate * h, self.max_turn_rate * h)
                state.heading_rad = wrap_angle(state.heading_rad + turn)
            target_pitch = self._target_pitch(state, command)
            if target_pitch is not None and self.medium != "surface":
                error = _clamp(target_pitch, -self.max_pitch, self.max_pitch)
                error -= state.pitch_rad
                state.pitch_rad += _clamp(error, -self.max_pitch_rate * h, self.max_pitch_rate * h)
            if target_speed is not None:
                change = self.acceleration_m_s2 * h
                state.speed_m_s += _clamp(target_speed - state.speed_m_s, -change, change)
            state.position += (state.direction() * state.speed_m_s + self.drift(state, world)) * h
            self.constrain(state, world)
        state.velocity = (state.position - start) / dt

    def _target_pitch(self, state: VehicleState, command: Command) -> float | None:
        if command.depth_m is None:
            return command.pitch_rad
        error = command.depth_m - state.position[2]
        # Proportional approach: full pitch far from the depth, level on it.
        capture = max(state.speed_m_s, 0.1) * np.sin(self.max_pitch) * 10.0
        return self.max_pitch * _clamp(error / capture, -1.0, 1.0)


@DYNAMICS.register("glider")
class Glider(Dynamics):
    """A buoyancy-driven glider: a sawtooth between two depths.

    The glider sinks and rises at ``vertical_speed_m_s`` along a path
    ``glide_angle_deg`` from the horizontal, turning round at ``min_depth_m``
    and ``max_depth_m`` (or 20 m above the seabed, whichever is shallower).
    Only the heading is commanded. Typical values from Rudnick et al.,
    Mar. Technol. Soc. J. 38, 2004.
    """

    def __init__(
        self,
        vertical_speed_m_s: float = 0.1,
        glide_angle_deg: float = 25.0,
        min_depth_m: float = 5.0,
        max_depth_m: float = 1000.0,
        max_turn_rate_deg_s: float = 1.0,
        seabed_clearance_m: float = 20.0,
        substep_s: float = 10.0,
    ) -> None:
        self.vertical_speed_m_s = float(vertical_speed_m_s)
        self.glide_angle = np.deg2rad(glide_angle_deg)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.max_turn_rate = np.deg2rad(max_turn_rate_deg_s)
        self.seabed_clearance_m = float(seabed_clearance_m)
        self.substep_s = float(substep_s)

    def reset(self, state: VehicleState) -> None:
        state.pitch_rad = self.glide_angle
        state.speed_m_s = self.vertical_speed_m_s / np.sin(self.glide_angle)

    def advance(self, state: VehicleState, command: Command, dt: float, world: World) -> None:
        start = state.position.copy()
        steps = max(int(np.ceil(dt / self.substep_s)), 1)
        h = dt / steps
        for _ in range(steps):
            if command.heading_rad is not None:
                error = wrap_angle(command.heading_rad - state.heading_rad)
                state.heading_rad = wrap_angle(
                    state.heading_rad
                    + float(np.clip(error, -self.max_turn_rate * h, self.max_turn_rate * h))
                )
            floor = world.ocean.water_depth_at(state.position[0], state.position[1])
            deepest = max(min(self.max_depth_m, floor - self.seabed_clearance_m), self.min_depth_m)
            if state.position[2] >= deepest:
                state.pitch_rad = -self.glide_angle
            elif state.position[2] <= self.min_depth_m:
                state.pitch_rad = self.glide_angle
            state.position += (state.direction() * state.speed_m_s + self.drift(state, world)) * h
            self.constrain(state, world)
        state.velocity = (state.position - start) / dt
