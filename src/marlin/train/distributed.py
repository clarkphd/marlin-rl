"""Training with actors that gather experience apart from the learner.

The layout follows the rollout-worker and optimiser split of large-scale
PPO systems (Berner et al., "Dota 2 with large scale deep reinforcement
learning", 2019), cut down to what this problem needs:

* an **actor** steps its own environments with a copy of the policy and
  sends back short chunks of experience, each stamped with the version of
  the weights that produced it;
* the **learner** gathers chunks from any number of actors, makes a PPO
  update and publishes new weights;
* a **transport** carries chunks one way and weights the other.

Actors never wait for the learner, so experience is slightly stale: a
chunk may come from weights a few versions old. The learner discards
chunks older than ``max_staleness`` versions. Two transports are built in:
queues between local processes, and a shared directory, which lets actors
on several machines with a common filesystem feed one learner.
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import queue
import socket
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from marlin.train.mappo import (
    ActorCritic,
    Chunk,
    MappoConfig,
    Progress,
    collect,
    make_envs,
    settle,
    update,
)

Weights = dict[str, Any]


class Transport(ABC):
    """Carries chunks from actors to the learner and weights back."""

    # -- learner side --
    @abstractmethod
    def publish(self, version: int, weights: Weights) -> None:
        """Make ``weights`` the latest for every actor."""

    @abstractmethod
    def chunks(self, timeout_s: float) -> list[Chunk]:
        """Chunks that have arrived, waiting up to ``timeout_s`` for the first."""

    @abstractmethod
    def stop(self) -> None:
        """Tell every actor to finish."""

    # -- actor side --
    @abstractmethod
    def latest(self, have: int, wait: bool) -> tuple[int, Weights] | None:
        """Weights newer than version ``have``, or ``None``. ``wait`` blocks for them."""

    @abstractmethod
    def send(self, chunk: Chunk) -> None:
        """Hand a chunk to the learner; blocks while the learner is too far behind."""

    @abstractmethod
    def stopped(self) -> bool: ...


class QueueTransport(Transport):
    """Queues between processes on one machine. Create it, then pass it to each actor."""

    def __init__(self, n_actors: int, backlog: int = 4) -> None:
        context = mp.get_context("spawn")
        self._chunks: Any = context.Queue(maxsize=max(backlog * n_actors, 1))
        self._weights: list[Any] = [context.Queue() for _ in range(n_actors)]
        self._stop: Any = context.Event()
        self.actor = 0

    def for_actor(self, index: int) -> QueueTransport:
        self.actor = index
        return self

    def publish(self, version: int, weights: Weights) -> None:
        for q in self._weights:
            q.put((version, weights))

    def chunks(self, timeout_s: float) -> list[Chunk]:
        out: list[Chunk] = []
        try:
            out.append(Chunk.from_arrays(self._chunks.get(timeout=timeout_s)))
            while True:
                out.append(Chunk.from_arrays(self._chunks.get_nowait()))
        except queue.Empty:
            return out

    def stop(self) -> None:
        self._stop.set()
        try:  # release actors blocked on a full queue
            while True:
                self._chunks.get_nowait()
        except queue.Empty:
            pass

    def latest(self, have: int, wait: bool) -> tuple[int, Weights] | None:
        mine, newest = self._weights[self.actor], None
        while True:
            try:
                newest = mine.get(timeout=0.2) if wait and newest is None else mine.get_nowait()
            except queue.Empty:
                if newest is not None or not wait or self.stopped():
                    return newest
        return newest

    def send(self, chunk: Chunk) -> None:
        arrays = chunk.to_arrays()
        while not self.stopped():
            try:
                self._chunks.put(arrays, timeout=0.2)
                return
            except queue.Full:
                continue

    def stopped(self) -> bool:
        return bool(self._stop.is_set())


class DirectoryTransport(Transport):
    """Files in a directory every actor and the learner can reach.

    ``weights/v<version>.pt`` holds published weights and ``chunks/`` the
    chunks waiting for the learner; a file ``STOP`` ends the run. Every
    file is written under a temporary name and renamed, so a reader never
    sees part of one. An actor pauses while more than ``backlog`` of its
    own chunks are waiting.
    """

    def __init__(self, root: str | Path, backlog: int = 4, poll_s: float = 0.2) -> None:
        self.root = Path(root)
        self._weights, self._chunks = self.root / "weights", self.root / "chunks"
        self._weights.mkdir(parents=True, exist_ok=True)
        self._chunks.mkdir(parents=True, exist_ok=True)
        self.backlog, self.poll_s = int(backlog), float(poll_s)
        self._name = f"{socket.gethostname()}-{os.getpid()}"
        self._sent = 0

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)

    def publish(self, version: int, weights: Weights) -> None:
        buffer = io.BytesIO()
        torch.save(weights, buffer)
        self._write(self._weights / f"v{version:09d}.pt", buffer.getvalue())
        for old in sorted(self._weights.glob("v*.pt"))[:-2]:
            old.unlink(missing_ok=True)

    def chunks(self, timeout_s: float) -> list[Chunk]:
        deadline = time.time() + timeout_s
        while True:
            out = []
            for path in sorted(self._chunks.glob("*.npz")):
                try:
                    with np.load(path) as arrays:
                        out.append(Chunk.from_arrays(arrays))
                    path.unlink()
                except FileNotFoundError:
                    continue
            if out or time.time() >= deadline:
                return out
            time.sleep(self.poll_s)

    def stop(self) -> None:
        (self.root / "STOP").touch()

    def latest(self, have: int, wait: bool) -> tuple[int, Weights] | None:
        while True:
            files = sorted(self._weights.glob("v*.pt"))
            if files:
                version = int(files[-1].stem[1:])
                if version > have:
                    try:
                        return version, torch.load(files[-1], weights_only=True)
                    except FileNotFoundError:
                        continue  # replaced while we looked; look again
            if not wait or self.stopped():
                return None
            time.sleep(self.poll_s)

    def send(self, chunk: Chunk) -> None:
        while len(list(self._chunks.glob(f"{self._name}-*.npz"))) >= self.backlog:
            if self.stopped():
                return
            time.sleep(self.poll_s)
        buffer = io.BytesIO()
        np.savez(buffer, **chunk.to_arrays())
        self._sent += 1
        self._write(self._chunks / f"{self._name}-{self._sent:09d}.npz", buffer.getvalue())

    def stopped(self) -> bool:
        return (self.root / "STOP").exists()


@dataclass
class Job:
    """What an actor needs to know; the learner writes it for directory runs."""

    scenario: str
    hidden: int = 128
    chunk_steps: int = 64

    def save(self, root: Path) -> None:
        # Written aside and moved, so an actor never reads half a file.
        temporary = root / ".job.json.tmp"
        temporary.write_text(json.dumps(asdict(self), indent=2))
        os.replace(temporary, root / "job.json")

    @classmethod
    def load(cls, root: Path, wait_s: float = 600.0) -> Job:
        deadline = time.time() + wait_s
        while not (root / "job.json").exists():
            if time.time() > deadline:
                raise TimeoutError(f"no job.json appeared under {root}")
            time.sleep(0.5)
        return cls(**json.loads((root / "job.json").read_text()))


def run_actor(
    transport: Transport,
    job: Job,
    n_envs: int,
    backend: str = "serial",
    seed: int = 0,
    max_chunks: int | None = None,
) -> int:
    """Gather experience until the transport says stop. Returns the chunks sent."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    envs = make_envs(job.scenario, n_envs, backend, seed)
    net = ActorCritic(envs.obs_size, envs.n_agents, envs.state_size, envs.n_actions, job.hidden)
    version, sent = -1, 0
    carry = tuple(torch.as_tensor(x) for x in envs.observe())
    try:
        while not transport.stopped() and (max_chunks is None or sent < max_chunks):
            newer = transport.latest(version, wait=version < 0)
            if newer is not None:
                version, weights = newer
                net.load_state_dict(weights)
            if version < 0:
                continue
            chunk, carry = collect(net, envs, carry, job.chunk_steps, version)
            transport.send(chunk)
            sent += 1
    finally:
        envs.close()
    return sent


def _local_actor(
    transport: QueueTransport, index: int, job: Job, n: int, backend: str, seed: int
) -> None:
    run_actor(transport.for_actor(index), job, n, backend, seed)


def run_learner(
    transport: Transport,
    scenario: str | Path,
    out: str | Path,
    config: MappoConfig | None = None,
    chunk_steps: int = 64,
    max_staleness: int = 4,
    header: dict[str, Any] | None = None,
) -> Path:
    """Learn from whatever chunks arrive until ``total_steps`` have been used.

    An update is made each time ``rollout_steps * n_envs`` steps have
    arrived, whichever actors they came from.
    """
    cfg = config or MappoConfig()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    probe = make_envs(scenario, 1, "serial", cfg.seed)
    net = ActorCritic(probe.obs_size, probe.n_agents, probe.state_size, probe.n_actions, cfg.hidden)
    probe.close()
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, eps=1e-5)
    progress = Progress(Path(out), net, cfg, {"scenario": str(scenario), **(header or {})})
    if isinstance(transport, DirectoryTransport):
        Job(str(scenario), cfg.hidden, chunk_steps).save(transport.root)
    batch_steps = cfg.rollout_steps * cfg.n_envs
    version, waiting, dropped = 0, [], 0
    transport.publish(version, net.state_dict())
    try:
        while progress.steps < cfg.total_steps:
            for chunk in transport.chunks(timeout_s=5.0):
                if version - chunk.version > max_staleness:
                    dropped += 1
                else:
                    waiting.append(chunk)
            if sum(c.steps for c in waiting) < batch_steps:
                continue
            staleness = float(np.mean([version - c.version for c in waiting]))
            settle(optimiser, cfg, progress.steps)
            losses = update(net, optimiser, waiting, cfg)
            version += 1
            transport.publish(version, net.state_dict())
            progress.record(waiting, losses, staleness=staleness, chunks_dropped=dropped)
            waiting = []
    finally:
        transport.stop()
    return progress.save()


def train_distributed(
    scenario: str | Path,
    out: str | Path,
    config: MappoConfig | None = None,
    actors: int = 4,
    envs_per_actor: int = 8,
    backend: str = "serial",
    chunk_steps: int = 64,
    max_staleness: int = 4,
) -> Path:
    """Train on this machine with ``actors`` processes feeding one learner."""
    cfg = config or MappoConfig()
    transport = QueueTransport(actors)
    job = Job(str(scenario), cfg.hidden, chunk_steps)
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_local_actor,
            args=(transport, i, job, envs_per_actor, backend, cfg.seed + 7919 * (i + 1)),
            daemon=True,
        )
        for i in range(actors)
    ]
    for process in processes:
        process.start()
    try:
        header = {"actors": actors, "envs_per_actor": envs_per_actor, "backend": backend}
        return run_learner(transport, scenario, out, cfg, chunk_steps, max_staleness, header)
    finally:
        transport.stop()
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
