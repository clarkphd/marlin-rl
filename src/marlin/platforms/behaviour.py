"""Behaviours: what a platform does when no policy controls it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from marlin.core.registry import Registry
from marlin.platforms.state import Command

if TYPE_CHECKING:
    from marlin.platforms.platform import Platform
    from marlin.world import World


class Behaviour(ABC):
    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None:
        """Called at the start of every episode."""

    @abstractmethod
    def command(self, platform: Platform, world: World, rng: np.random.Generator) -> Command:
        """The command for the next step."""


BEHAVIOURS: Registry[Behaviour] = Registry("behaviour")


@BEHAVIOURS.register("hold")
class Hold(Behaviour):
    """Keep the present heading, depth and speed."""

    def command(self, platform: Platform, world: World, rng: np.random.Generator) -> Command:
        return Command()


@BEHAVIOURS.register("transit")
class Transit(Behaviour):
    """Steer a straight course, turning back at the edge of the domain.

    The course is ``heading_deg``, or drawn at random each episode when it
    is ``None``.
    """

    def __init__(self, heading_deg: float | None = None, speed_m_s: float | None = None) -> None:
        self._fixed = None if heading_deg is None else float(np.deg2rad(heading_deg))
        self._speed = speed_m_s
        self._heading = 0.0

    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None:
        self._heading = (
            self._fixed if self._fixed is not None else float(rng.uniform(-np.pi, np.pi))
        )

    def command(self, platform: Platform, world: World, rng: np.random.Generator) -> Command:
        x, y = platform.state.position[:2]
        dx, dy = np.cos(self._heading), np.sin(self._heading)
        if (x <= 0.0 and dx < 0) or (x >= world.ocean.x_size and dx > 0):
            dx = -dx
        if (y <= 0.0 and dy < 0) or (y >= world.ocean.y_size and dy > 0):
            dy = -dy
        self._heading = float(np.arctan2(dy, dx))
        return Command(heading_rad=self._heading, pitch_rad=0.0, speed_m_s=self._speed)


@BEHAVIOURS.register("waypoints")
class Waypoints(Behaviour):
    """Visit ``points_m`` (``[x, y]`` or ``[x, y, z]``) in order, then repeat."""

    def __init__(self, points_m: list[list[float]], arrival_radius_m: float = 100.0) -> None:
        if not points_m:
            raise ValueError("waypoints needs at least one point")
        self._points = [np.asarray(p, dtype=float) for p in points_m]
        self._radius = float(arrival_radius_m)
        self._index = 0

    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None:
        self._index = 0

    def command(self, platform: Platform, world: World, rng: np.random.Generator) -> Command:
        position = platform.navigator.position
        target = self._points[self._index]
        if np.hypot(*(target[:2] - position[:2])) < self._radius:
            self._index = (self._index + 1) % len(self._points)
            target = self._points[self._index]
        heading = float(np.arctan2(target[1] - position[1], target[0] - position[0]))
        depth = float(target[2]) if target.size > 2 else None
        return Command(heading_rad=heading, depth_m=depth)
