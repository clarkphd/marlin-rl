"""Tasks built from observation and reward terms.

:class:`ComposedTask` does the bookkeeping every such task shares: it
builds the terms, keeps each agent's history, assembles observations and
rewards and reports the value of every reward term. A concrete task says
which events happened this step and who is finished.
"""

from __future__ import annotations

from abc import abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.sensors.passive import PassiveReading
from marlin.tasks.base import AgentView, StepOutcome, Task
from marlin.tasks.observations import OBSERVATIONS, ObservationTerm
from marlin.tasks.rewards import REWARDS, RewardTerm
from marlin.world import World


class ComposedTask(Task):
    def __init__(
        self,
        observation: Sequence[Mapping[str, Any]],
        reward: Sequence[Mapping[str, Any]],
        shared_reward: bool = False,
        agent_role: str = "searcher",
        sonar: str = "sonar",
        max_steps: int | None = None,
        history_length: int = 64,
    ) -> None:
        self.shared_reward = shared_reward
        self.agent_role = agent_role
        self.sonar = sonar
        self.max_steps = max_steps
        self._history_length = int(history_length)
        self._observation: list[ObservationTerm] = [OBSERVATIONS.create(s) for s in observation]
        self._reward: list[tuple[str, float, RewardTerm]] = []
        labels: dict[str, int] = {}
        for spec in reward:
            params = dict(spec)
            weight = float(params.pop("weight", 1.0))
            label = str(params.get("name", params["type"]))
            labels[label] = labels.get(label, 0) + 1
            if labels[label] > 1:
                label = f"{label}_{labels[label]}"
            self._reward.append((label, weight, REWARDS.create(params)))
        self._history: dict[str, deque[dict[str, Any]]] = {}

    # -- hooks for concrete tasks ------------------------------------------------

    def begin(self, world: World) -> None:
        """Called at the start of an episode, before the first observation."""

    @abstractmethod
    def events(self, world: World, agent: str) -> dict[str, bool]:
        """What happened to ``agent`` this step; reward terms can pay on these."""

    def team_events(self, world: World, events: dict[str, dict[str, bool]]) -> None:
        """Add events that depend on every agent's events this step."""

    @abstractmethod
    def finished(self, world: World, agent: str, events: dict[str, bool]) -> str | None:
        """Why ``agent`` is finished, or ``None`` while it carries on."""

    def info(self, world: World, agent: str) -> dict[str, Any]:
        """Diagnostics for ``agent``; may use ground truth."""
        platform = world.platforms[agent]
        info: dict[str, Any] = {"navigation_error_m": platform.navigator.error_m(platform.state)}
        reading = world.readings[agent].get(self.sonar)
        if isinstance(reading, PassiveReading):
            info["snr_db"] = reading.snr_db
            info["detected"] = reading.detected
        return info

    # -- shared machinery --------------------------------------------------------

    def agents(self, world: World) -> list[str]:
        controlled = [p for p in world.platforms.values() if p.controlled]
        chosen = [p.id for p in controlled if self.agent_role in p.roles]
        return chosen or [p.id for p in controlled]

    def observation_space(self, world: World, agent: str) -> gym.Space[Any]:
        low = np.concatenate([np.full(t.size, t.low) for t in self._observation])
        high = np.concatenate([np.full(t.size, t.high) for t in self._observation])
        return gym.spaces.Box(low.astype(np.float32), high.astype(np.float32), dtype=np.float32)

    def _view(self, world: World, agent: str, events: dict[str, bool]) -> AgentView:
        return AgentView(
            agent=agent,
            platform=world.platforms[agent],
            world=world,
            readings=world.readings[agent],
            events=events,
            history=self._history[agent],
        )

    def _observe(self, view: AgentView) -> NDArray[np.float32]:
        observation = np.concatenate([term(view) for term in self._observation])
        if not np.all(np.isfinite(observation)):
            raise ValueError(f"non-finite observation for {view.agent}: {observation}")
        return observation.astype(np.float32)

    def reset(self, world: World) -> StepOutcome:
        agents = self.agents(world)
        self._history = {a: deque(maxlen=self._history_length) for a in agents}
        self.begin(world)
        observations, infos = {}, {}
        for agent in agents:
            view = self._view(world, agent, {})
            for _, _, term in self._reward:
                term.reset(view)
            observations[agent] = self._observe(view)
            infos[agent] = self.info(world, agent)
        nothing = dict.fromkeys(agents, False)
        return StepOutcome(observations, dict.fromkeys(agents, 0.0), nothing, dict(nothing), infos)

    def step(self, world: World, active: list[str]) -> StepOutcome:
        events = {agent: self.events(world, agent) for agent in active}
        self.team_events(world, events)
        for agent in active:
            reading = world.readings[agent].get(self.sonar)
            self._history[agent].append(
                {
                    "position": world.platforms[agent].navigator.position.copy(),
                    "snr_db": reading.snr_db if isinstance(reading, PassiveReading) else 0.0,
                    "detected": bool(getattr(reading, "detected", False)),
                }
            )
        out_of_time = self.max_steps is not None and world.step_count >= self.max_steps
        observations, rewards, terminated, truncated, infos = {}, {}, {}, {}, {}
        for agent in active:
            view = self._view(world, agent, events[agent])
            terms = {label: weight * term(view) for label, weight, term in self._reward}
            rewards[agent] = float(sum(terms.values()))
            if not np.isfinite(rewards[agent]):
                raise ValueError(f"non-finite reward for {agent}: {terms}")
            observations[agent] = self._observe(view)
            reason = self.finished(world, agent, events[agent])
            terminated[agent] = reason is not None
            truncated[agent] = out_of_time and reason is None
            info = self.info(world, agent)
            info["reward_terms"] = terms
            info["events"] = events[agent]
            if reason is not None or truncated[agent]:
                info["reason"] = reason or "max_steps"
            infos[agent] = info
        if self.shared_reward and rewards:
            mean = float(np.mean(list(rewards.values())))
            rewards = dict.fromkeys(rewards, mean)
        return StepOutcome(observations, rewards, terminated, truncated, infos)

    def state(self, world: World) -> NDArray[np.float32]:
        """True positions of every platform, scaled by the domain (for critics)."""
        size = np.array([world.ocean.x_size, world.ocean.y_size, world.ocean.z_size])
        return np.concatenate([p.state.position / size for p in world.platforms.values()]).astype(
            np.float32
        )
