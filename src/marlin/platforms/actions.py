"""Action maps: from a policy's action to a vehicle command.

The action map is separate from the dynamics, so the same vehicle can be
driven through a coarse discrete action set or continuous set-points.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from marlin.core.registry import Registry
from marlin.platforms.state import Command, VehicleState


class ActionMap(ABC):
    space: gym.Space[Any]

    @abstractmethod
    def command(self, action: Any, state: VehicleState) -> Command:
        """Translate one action into set-points."""


ACTIONS: Registry[ActionMap] = Registry("action map")


@ACTIONS.register("heading")
class HeadingActions(ActionMap):
    """``n_headings`` compass headings, equally spaced from east."""

    def __init__(self, n_headings: int = 16) -> None:
        self._headings = np.linspace(0.0, 2.0 * np.pi, n_headings, endpoint=False)
        self.space = gym.spaces.Discrete(n_headings)

    def command(self, action: Any, state: VehicleState) -> Command:
        return Command(heading_rad=float(self._headings[int(action)]))


@ACTIONS.register("heading_dive")
class HeadingDiveActions(ActionMap):
    """Each heading combined with level flight, a dive or a climb.

    ``n_headings * (1 + 2 * len(dive_angles_deg))`` actions, ordered by
    heading and, within a heading, level, then dives by rising angle, then
    climbs by rising angle. The defaults give the 112 actions of the
    MARLIN search task.
    """

    def __init__(
        self, n_headings: int = 16, dive_angles_deg: Sequence[float] = (3.0, 6.0, 9.0)
    ) -> None:
        angles = sorted({abs(float(a)) for a in dive_angles_deg} - {0.0})
        pitches = [0.0, *np.deg2rad(angles), *(-np.deg2rad(angles))]
        headings = np.linspace(0.0, 2.0 * np.pi, n_headings, endpoint=False)
        self._table = [(float(h), float(p)) for h in headings for p in pitches]
        self.space = gym.spaces.Discrete(len(self._table))

    def command(self, action: Any, state: VehicleState) -> Command:
        heading, pitch = self._table[int(action)]
        return Command(heading_rad=heading, pitch_rad=pitch)


@ACTIONS.register("turn")
class TurnActions(ActionMap):
    """Turn relative to the current heading: ``turns_deg`` picks the options."""

    def __init__(self, turns_deg: Sequence[float] = (-30.0, 0.0, 30.0)) -> None:
        self._turns = np.deg2rad(np.asarray(turns_deg, dtype=float))
        self.space = gym.spaces.Discrete(len(self._turns))

    def command(self, action: Any, state: VehicleState) -> Command:
        return Command(heading_rad=state.heading_rad + float(self._turns[int(action)]))


@ACTIONS.register("setpoint")
class SetpointActions(ActionMap):
    """Continuous set-points in [-1, 1]: heading, then depth and speed if enabled.

    Heading maps to (-pi, pi]. Depth maps to ``depth_range_m`` and speed to
    ``speed_range_m_s``; leave either as ``None`` to drop it from the action.
    """

    def __init__(
        self,
        depth_range_m: Sequence[float] | None = None,
        speed_range_m_s: Sequence[float] | None = None,
    ) -> None:
        self._depth = None if depth_range_m is None else tuple(map(float, depth_range_m))
        self._speed = None if speed_range_m_s is None else tuple(map(float, speed_range_m_s))
        size = 1 + (self._depth is not None) + (self._speed is not None)
        self.space = gym.spaces.Box(-1.0, 1.0, shape=(size,), dtype=np.float32)

    @staticmethod
    def _scale(value: float, bounds: tuple[float, ...]) -> float:
        return bounds[0] + 0.5 * (value + 1.0) * (bounds[1] - bounds[0])

    def command(self, action: Any, state: VehicleState) -> Command:
        a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        index = 1
        depth = speed = None
        if self._depth is not None:
            depth = self._scale(a[index], self._depth)
            index += 1
        if self._speed is not None:
            speed = self._scale(a[index], self._speed)
        return Command(heading_rad=float(a[0] * np.pi), depth_m=depth, speed_m_s=speed)
