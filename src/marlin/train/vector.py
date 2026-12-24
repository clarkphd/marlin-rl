"""Several copies of a multi-agent environment, each in its own process."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]

#: Diagnostics averaged over the agents and reported at the end of an episode.
EPISODE_KEYS = (
    "localisation_error_m",
    "belief_spread_m",
    "range_to_target_m",
    "navigation_error_m",
)


class _Episodes:
    """One multi-agent environment behind the array interface, reset when it ends."""

    def __init__(self, scenario: str, seed: int) -> None:
        from marlin.config import make

        self.env = make(scenario)
        self.agents = list(self.env.possible_agents)
        self.obs_size = int(self.env.observation_space(self.agents[0]).shape[0])  # type: ignore[index]
        self.observations, _ = self.env.reset(seed=seed)
        self.episode_return, self.episode_length = 0.0, 0

    def spaces(self) -> tuple[int, int, int, int]:
        n_actions = int(self.env.action_space(self.agents[0]).n)  # type: ignore[attr-defined]
        return len(self.agents), self.obs_size, int(self.env.state().size), n_actions

    def pack(self) -> tuple[Array, Array, Array]:
        obs = np.zeros((len(self.agents), self.obs_size), dtype=np.float32)
        alive = np.zeros(len(self.agents), dtype=np.float32)
        for i, agent in enumerate(self.agents):
            if agent in self.observations:
                obs[i], alive[i] = self.observations[agent], 1.0
        return obs, alive, self.env.state().astype(np.float32)

    def step(self, data: Any) -> tuple[Any, ...]:
        env, agents = self.env, self.agents
        actions = {a: int(data[i]) for i, a in enumerate(agents) if a in env.agents}
        self.observations, rewards, _, truncated, infos = env.step(actions)
        reward = np.array([rewards.get(a, 0.0) for a in agents], dtype=np.float32)
        self.episode_return += float(np.mean([rewards[a] for a in actions]))
        self.episode_length += 1
        done = not env.agents
        out_of_time = done and any(truncated.values())
        final = self.pack()
        summary = None
        if done:
            last = [infos[a] for a in actions]
            summary = {"return": self.episode_return, "length": self.episode_length}
            summary["success"] = float(any(i.get("success", False) for i in last))
            for key in EPISODE_KEYS:
                values = [i[key] for i in last if key in i]
                if values:
                    summary[key] = float(np.mean(values))
            self.observations, _ = env.reset()
            self.episode_return, self.episode_length = 0.0, 0
        return self.pack(), reward, done, out_of_time, final, summary


def _stack(results: list[tuple[Any, ...]]) -> tuple[Any, ...]:
    nxt, reward, done, out_of_time, final, summaries = zip(*results, strict=True)
    return (
        tuple(np.stack(part) for part in zip(*nxt, strict=True)),
        np.stack(reward),
        np.array(done, dtype=np.float32),
        np.array(out_of_time, dtype=np.float32),
        tuple(np.stack(part) for part in zip(*final, strict=True)),
        [s for s in summaries if s is not None],
    )


class SerialEnvs:
    """``n`` environments stepped one after another in this process."""

    def __init__(self, scenario: str | Path, n: int, seed: int = 0) -> None:
        self._envs = [_Episodes(str(scenario), seed + 1000 * i) for i in range(n)]
        self.n_agents, self.obs_size, self.state_size, self.n_actions = self._envs[0].spaces()
        self.n = n

    def observe(self) -> tuple[Array, Array, Array]:
        obs, alive, state = zip(*[e.pack() for e in self._envs], strict=True)
        return np.stack(obs), np.stack(alive), np.stack(state)

    def step(self, actions: NDArray[np.int64]) -> tuple[Any, ...]:
        return _stack([e.step(a) for e, a in zip(self._envs, actions, strict=True)])

    def close(self) -> None:
        """Nothing to release."""


def _worker(pipe: Connection, scenario: str, seed: int) -> None:
    episodes = _Episodes(scenario, seed)
    try:
        while True:
            command, data = pipe.recv()
            if command == "spaces":
                pipe.send(episodes.spaces())
            elif command == "observe":
                pipe.send(episodes.pack())
            elif command == "step":
                pipe.send(episodes.step(data))
            elif command == "close":
                break
    finally:
        pipe.close()


class VectorEnv:
    """Steps ``n`` environments in step and resets each when its episode ends."""

    def __init__(self, scenario: str | Path, n: int, seed: int = 0) -> None:
        context = mp.get_context("spawn")
        self._pipes: list[Connection] = []
        self._processes = []
        for i in range(n):
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker, args=(child, str(scenario), seed + 1000 * i), daemon=True
            )
            process.start()
            child.close()
            self._pipes.append(parent)
            self._processes.append(process)
        self._pipes[0].send(("spaces", None))
        self.n_agents, self.obs_size, self.state_size, self.n_actions = self._pipes[0].recv()
        self.n = n

    def observe(self) -> tuple[Array, Array, Array]:
        for pipe in self._pipes:
            pipe.send(("observe", None))
        obs, alive, state = zip(*[pipe.recv() for pipe in self._pipes], strict=True)
        return np.stack(obs), np.stack(alive), np.stack(state)

    def step(self, actions: NDArray[np.int64]) -> tuple[Any, ...]:
        for pipe, action in zip(self._pipes, actions, strict=True):
            pipe.send(("step", action))
        return _stack([pipe.recv() for pipe in self._pipes])

    def close(self) -> None:
        for pipe in self._pipes:
            pipe.send(("close", None))
        for process in self._processes:
            process.join(timeout=5)
