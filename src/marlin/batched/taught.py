"""A tracker-free environment that also carries a teacher with a tracker.

The vehicles are those of a ``policy_estimate`` scenario: the network under
training steers them and gives the estimate. Alongside, each vehicle runs
the particle tracker of a second scenario on the same measurements and
messages, and a policy trained with that tracker says what it would do at
every step. Its choice and the tracker's estimate are the lessons; they
never reach the vehicles.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.batched.localisation import BatchedLocalisation, Unsupported
from marlin.tasks import observations as terms

Lesson = tuple[NDArray[np.int64], NDArray[np.float32]]


class TaughtLocalisation(BatchedLocalisation):
    """``scenario`` without trackers, shadowed by ``teacher_scenario`` and its policy."""

    def __init__(
        self,
        scenario: str | Path,
        n: int,
        seed: int = 0,
        *,
        teacher_scenario: str | Path,
        teacher_policy: str | Path,
    ) -> None:
        import torch

        from marlin.train.mappo import ActorCritic

        super().__init__(scenario, n, seed)
        if not self.learned:
            raise Unsupported("the scenario's agents do not carry a 'policy_estimate'")
        teacher = BatchedLocalisation(teacher_scenario, 1, seed)
        if teacher.learned or teacher.A != self.A or teacher.n_actions != self.n_actions:
            raise Unsupported("the teacher needs trackers and the same vehicles and actions")
        steps = max(
            [t.steps for t in teacher._obs_terms if isinstance(t, terms.History)], default=0
        )
        if steps > self._history_steps:
            raise Unsupported("the teacher looks further back than the scenario records")
        self._trackers = teacher._trackers
        self.N, self.D = teacher.N, teacher.D
        self._teacher_terms = teacher._obs_terms
        self.particles = np.zeros((self.n, self.A, self.N, self.D), dtype=np.float32)
        self.weights = np.full((self.n, self.A, self.N), 1.0 / self.N, dtype=np.float32)
        saved = torch.load(Path(teacher_policy), weights_only=True)
        self._teacher = ActorCritic(
            teacher.obs_size, self.A, teacher.state_size, self.n_actions, saved["config"]["hidden"]
        )
        self._teacher.load_state_dict(saved["model"])
        self._reset(np.ones(self.n, dtype=bool))

    def lesson(self) -> Lesson:
        """The teacher's action (n, agents) and its tracker's estimate as domain fractions."""
        import torch

        mean, spread = self._tracker_belief()
        own, self._obs_terms = self._obs_terms, self._teacher_terms
        try:
            obs = self._observation(mean, spread)
        finally:
            self._obs_terms = own
        with torch.no_grad():
            action = self._teacher.policy(torch.as_tensor(obs)).probs.argmax(-1)
        where = (mean[..., :2] / self.size[:2]).astype(np.float32)
        return np.asarray(action.numpy(), dtype=np.int64), where


def _worker(pipe: Connection, arguments: tuple[Any, ...], n: int, seed: int) -> None:
    scenario, teacher_scenario, teacher_policy = arguments
    env = TaughtLocalisation(
        scenario, n, seed, teacher_scenario=teacher_scenario, teacher_policy=teacher_policy
    )
    try:
        while True:
            command, data = pipe.recv()
            if command == "spaces":
                pipe.send((env.n_agents, env.obs_size, env.state_size, env.n_actions))
            elif command == "observe":
                pipe.send((env.observe(), env.lesson()))
            elif command == "step":
                pipe.send((env.step(data), env.lesson()))
            else:
                break
    finally:
        pipe.close()


class TaughtShards:
    """``n`` taught environments over ``workers`` processes.

    ``observe`` and ``step`` return what the plain environment returns,
    followed by the lesson for the observations that come next.
    """

    def __init__(
        self,
        scenario: str | Path,
        teacher_scenario: str | Path,
        teacher_policy: str | Path,
        n: int,
        workers: int,
        seed: int = 0,
    ) -> None:
        workers = max(1, min(int(workers), n))
        sizes = [n // workers + (1 if i < n % workers else 0) for i in range(workers)]
        self._edges = np.cumsum([0, *sizes])
        context = mp.get_context("spawn")
        self._pipes: list[Connection] = []
        self._processes = []
        arguments = (str(scenario), str(teacher_scenario), str(teacher_policy))
        for i, size in enumerate(sizes):
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker, args=(child, arguments, size, seed + 7919 * i), daemon=True
            )
            process.start()
            child.close()
            self._pipes.append(parent)
            self._processes.append(process)
        self._pipes[0].send(("spaces", None))
        self.n_agents, self.obs_size, self.state_size, self.n_actions = self._pipes[0].recv()
        self.n = n

    @staticmethod
    def _join(parts: Any) -> tuple[Any, ...]:
        return tuple(np.concatenate(column) for column in zip(*parts, strict=True))

    def observe(self) -> tuple[tuple[Any, ...], Lesson]:
        for pipe in self._pipes:
            pipe.send(("observe", None))
        seen, lessons = zip(*[pipe.recv() for pipe in self._pipes], strict=True)
        action, where = self._join(lessons)
        return self._join(seen), (action, where)

    def step(self, actions: NDArray[np.float32]) -> tuple[tuple[Any, ...], Lesson]:
        for i, pipe in enumerate(self._pipes):
            pipe.send(("step", actions[self._edges[i] : self._edges[i + 1]]))
        results, lessons = zip(*[pipe.recv() for pipe in self._pipes], strict=True)
        nxt, reward, done, out_of_time, final, summaries = zip(*results, strict=True)
        action, where = self._join(lessons)
        stepped = (
            self._join(nxt),
            np.concatenate(reward),
            np.concatenate(done),
            np.concatenate(out_of_time),
            self._join(final),
            [s for part in summaries for s in part],
        )
        return stepped, (action, where)

    def close(self) -> None:
        for pipe in self._pipes:
            pipe.send(("close", None))
        for process in self._processes:
            process.join(timeout=5)
