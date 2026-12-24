"""Reward terms: named, weighted pieces of an agent's reward.

A reward is the weighted sum of the terms a scenario lists. The value of
every term is reported each step in ``info["reward_terms"]``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from marlin.core.geometry import slant_range
from marlin.core.registry import Registry
from marlin.sensors.passive import PassiveReading
from marlin.tasks.base import AgentView


class RewardTerm(ABC):
    def reset(self, view: AgentView) -> None:
        """Called at the start of every episode."""

    @abstractmethod
    def __call__(self, view: AgentView) -> float:
        """The term's value this step, before weighting."""


REWARDS: Registry[RewardTerm] = Registry("reward term")


@REWARDS.register("step")
class Step(RewardTerm):
    """A constant every step; negative values charge for time."""

    def __init__(self, value: float = -1.0) -> None:
        self.value = float(value)

    def __call__(self, view: AgentView) -> float:
        return self.value


@REWARDS.register("detection")
class Detection(RewardTerm):
    """Paid on every step in which the named sonar detects."""

    def __init__(self, value: float = 1.0, sensor: str = "sonar") -> None:
        self.value, self.sensor = float(value), sensor

    def __call__(self, view: AgentView) -> float:
        reading = view.readings[self.sensor]
        assert isinstance(reading, PassiveReading)
        return self.value if reading.detected else 0.0


@REWARDS.register("new_ground")
class NewGround(RewardTerm):
    """Paid for each square of the domain the agent adds to its record of visited ground.

    The squares are those of the ``coverage`` observation, ``cells`` a side;
    a square a team-mate reported first earns nothing. It pays a team for
    spreading over water nobody has listened in yet. Only the batched
    environment supports it.
    """

    def __init__(self, value: float = 0.02, cells: int = 10) -> None:
        self.value, self.cells = float(value), int(cells)

    def __call__(self, view: AgentView) -> float:
        raise NotImplementedError("the new-ground reward needs the batched environment")


@REWARDS.register("approach")
class Approach(RewardTerm):
    """Paid for every kilometre by which the agent comes closer to the nearest target.

    It costs the same to move away. The term knows where the target is, so it
    makes learning quicker in training; the agent never observes it.
    """

    def __init__(self, value: float = 1.0, target_role: str = "target") -> None:
        self.value, self.target_role = float(value), target_role
        self._range_m = 0.0

    def _range(self, view: AgentView) -> float:
        platforms = view.world.platforms
        here = platforms[view.agent].state.position
        targets = [p for p in platforms.values() if self.target_role in p.roles]
        if not targets:
            raise ValueError(f"the reward needs a platform with the role '{self.target_role}'")
        return min(slant_range(here, target.state.position) for target in targets)

    def reset(self, view: AgentView) -> None:
        self._range_m = self._range(view)

    def __call__(self, view: AgentView) -> float:
        before, self._range_m = self._range_m, self._range(view)
        return self.value * (before - self._range_m) / 1000.0


@REWARDS.register("event")
class Event(RewardTerm):
    """Paid on the step a named task event occurs (``arrived``, ``out_of_bounds``, ...)."""

    def __init__(self, name: str, value: float) -> None:
        self.name, self.value = name, float(value)

    def __call__(self, view: AgentView) -> float:
        return self.value if view.events.get(self.name, False) else 0.0
