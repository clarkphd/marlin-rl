"""The multi-agent environment (PettingZoo parallel interface)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from marlin.tasks.base import Task
from marlin.world import World


class MarlinParallelEnv(ParallelEnv):
    """All agents act at once each step.

    ``world`` and ``task`` are public: baselines, renderers and evaluation
    code read the true state from ``env.world`` rather than from private
    fields.
    """

    metadata = {"name": "marlin_v4", "render_modes": [], "is_parallelizable": True}  # noqa: RUF012

    def __init__(self, world: World, task: Task) -> None:
        self.world = world
        self.task = task
        self.possible_agents = task.agents(world)
        if not self.possible_agents:
            raise ValueError(
                "the scenario has no controllable platform (give one an 'actions' map)"
            )
        self.agents: list[str] = []
        self._action_spaces = {}
        for agent in self.possible_agents:
            actions = world.platforms[agent].actions
            assert actions is not None
            self._action_spaces[agent] = actions.space
        self._observation_spaces = {
            a: task.observation_space(world, a) for a in self.possible_agents
        }

    def observation_space(self, agent: str) -> gym.Space[Any]:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> gym.Space[Any]:
        return self._action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict[str, Any]]]:
        self.world.reset(seed)
        self.agents = list(self.possible_agents)
        outcome = self.task.reset(self.world)
        return outcome.observations, outcome.infos

    def step(self, actions: dict[str, Any]) -> tuple[
        dict[str, NDArray[np.float32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        active = list(self.agents)
        self.world.step({a: actions[a] for a in active})
        outcome = self.task.step(self.world, active)
        self.agents = [a for a in active if not (outcome.terminated[a] or outcome.truncated[a])]
        return (
            outcome.observations,
            outcome.rewards,
            outcome.terminated,
            outcome.truncated,
            outcome.infos,
        )

    def state(self) -> NDArray[np.float32]:
        return self.task.state(self.world)
