"""The task interface.

The world is physics only. A task adds the learning problem on top: which
platforms are agents, what each observes, what it is rewarded for and when
an episode ends. One world can serve many tasks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.core.registry import Registry
from marlin.platforms.platform import Platform
from marlin.sensors.base import Reading
from marlin.world import World


@dataclass
class AgentView:
    """Everything observation and reward terms may read for one agent.

    Terms should read the platform's own instruments (``readings``,
    ``platform.navigator``, ``history``). ``world`` is there for terms that
    deliberately use ground truth, such as rewards and privileged critics.
    """

    agent: str
    platform: Platform
    world: World
    readings: dict[str, Reading]
    #: Events of this step, set by the task ("arrived", "out_of_bounds", ...).
    events: dict[str, bool] = field(default_factory=dict)
    #: Recent ``(estimated position, value)`` records the task keeps per agent.
    history: deque[dict[str, Any]] = field(default_factory=deque)


@dataclass
class StepOutcome:
    """Per-agent results of one step, keyed by agent id."""

    observations: dict[str, NDArray[np.float32]]
    rewards: dict[str, float]
    terminated: dict[str, bool]
    truncated: dict[str, bool]
    infos: dict[str, dict[str, Any]]


class Task(ABC):
    @abstractmethod
    def agents(self, world: World) -> list[str]:
        """Ids of the platforms this task controls, in a fixed order."""

    @abstractmethod
    def observation_space(self, world: World, agent: str) -> gym.Space[Any]: ...

    @abstractmethod
    def reset(self, world: World) -> StepOutcome:
        """Called after ``world.reset``; returns first observations and infos."""

    @abstractmethod
    def step(self, world: World, active: list[str]) -> StepOutcome:
        """Called after ``world.step``; scores the step for the active agents."""

    def state(self, world: World) -> NDArray[np.float32]:
        """Global state for centralised critics; empty unless a task defines one."""
        return np.zeros(0, dtype=np.float32)


TASKS: Registry[Task] = Registry("task")
