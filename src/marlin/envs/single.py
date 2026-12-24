"""The single-agent environment (Gymnasium interface)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.envs.parallel import MarlinParallelEnv


class MarlinEnv(gym.Env[NDArray[np.float32], Any]):
    """A scenario with exactly one agent, as a Gymnasium environment.

    Other platforms in the scenario still move and radiate; they follow
    their own behaviours.
    """

    metadata = {"render_modes": []}  # noqa: RUF012

    def __init__(self, parallel: MarlinParallelEnv) -> None:
        if len(parallel.possible_agents) != 1:
            raise ValueError(
                f"MarlinEnv needs one agent; the scenario has {parallel.possible_agents}. "
                "Use MarlinParallelEnv for several."
            )
        self.parallel = parallel
        self.agent = parallel.possible_agents[0]
        self.world = parallel.world
        self.task = parallel.task
        self.observation_space = parallel.observation_space(self.agent)
        self.action_space = parallel.action_space(self.agent)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        observations, infos = self.parallel.reset(seed=seed, options=options)
        return observations[self.agent], infos[self.agent]

    def step(self, action: Any) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        obs, rewards, terminated, truncated, infos = self.parallel.step({self.agent: action})
        a = self.agent
        return obs[a], rewards[a], terminated[a], truncated[a], infos[a]
