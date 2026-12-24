"""A batch of environments split across processes, one shard of the batch each."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _worker(pipe: Connection, scenario: str, n: int, seed: int) -> None:
    from marlin.batched import make_batched

    env = make_batched(scenario, n, seed)
    try:
        while True:
            command, data = pipe.recv()
            if command == "spaces":
                pipe.send((env.n_agents, env.obs_size, env.state_size, env.n_actions))
            elif command == "observe":
                pipe.send(env.observe())
            elif command == "step":
                pipe.send(env.step(data))
            else:
                break
    finally:
        pipe.close()


class ShardedEnv:
    """``n`` batched environments shared out over ``workers`` processes.

    Each worker steps its share as arrays, so throughput grows with both
    the batch and the number of cores. The interface is that of
    :class:`~marlin.batched.BatchedLocalisation`.
    """

    def __init__(self, scenario: str | Path, n: int, workers: int, seed: int = 0) -> None:
        workers = max(1, min(int(workers), n))
        sizes = [n // workers + (1 if i < n % workers else 0) for i in range(workers)]
        self._edges = np.cumsum([0, *sizes])
        context = mp.get_context("spawn")
        self._pipes: list[Connection] = []
        self._processes = []
        for i, size in enumerate(sizes):
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker, args=(child, str(scenario), size, seed + 7919 * i), daemon=True
            )
            process.start()
            child.close()
            self._pipes.append(parent)
            self._processes.append(process)
        self._pipes[0].send(("spaces", None))
        self.n_agents, self.obs_size, self.state_size, self.n_actions = self._pipes[0].recv()
        self.n = n

    @staticmethod
    def _join(parts: list[tuple[Any, ...]]) -> tuple[NDArray[np.float32], ...]:
        return tuple(np.concatenate(column) for column in zip(*parts, strict=True))

    def observe(self) -> tuple[NDArray[np.float32], ...]:
        for pipe in self._pipes:
            pipe.send(("observe", None))
        return self._join([pipe.recv() for pipe in self._pipes])

    def step(self, actions: NDArray[np.int64]) -> tuple[Any, ...]:
        for i, pipe in enumerate(self._pipes):
            pipe.send(("step", actions[self._edges[i] : self._edges[i + 1]]))
        results = [pipe.recv() for pipe in self._pipes]
        nxt, reward, done, out_of_time, final, summaries = zip(*results, strict=True)
        return (
            self._join(list(nxt)),
            np.concatenate(reward),
            np.concatenate(done),
            np.concatenate(out_of_time),
            self._join(list(final)),
            [s for part in summaries for s in part],
        )

    def close(self) -> None:
        for pipe in self._pipes:
            pipe.send(("close", None))
        for process in self._processes:
            process.join(timeout=5)
