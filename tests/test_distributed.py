"""Actors and a learner joined by a transport."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from conftest import SCENARIOS

pytestmark = pytest.mark.rl
SCENARIO = SCENARIOS / "two_auv_localisation.json"


def _chunk(version: int = 3):  # type: ignore[no-untyped-def]
    import torch

    from marlin.train.mappo import ActorCritic, collect, make_envs

    envs = make_envs(SCENARIO, 4, "batched", seed=0)
    net = ActorCritic(envs.obs_size, envs.n_agents, envs.state_size, envs.n_actions, 32)
    carry = tuple(torch.as_tensor(x) for x in envs.observe())
    return collect(net, envs, carry, 6, version)[0], net


def test_directory_transport_carries_chunks_and_weights(tmp_path: Path) -> None:
    import torch

    from marlin.train.distributed import DirectoryTransport

    chunk, net = _chunk()
    learner, actor = DirectoryTransport(tmp_path), DirectoryTransport(tmp_path)
    assert actor.latest(-1, wait=False) is None
    for version in range(4):
        learner.publish(version, net.state_dict())
    version, weights = actor.latest(-1, wait=False)  # type: ignore[misc]
    assert version == 3 and actor.latest(3, wait=False) is None
    assert len(list((tmp_path / "weights").glob("v*.pt"))) == 2  # old versions are pruned
    assert all(torch.equal(weights[k], v) for k, v in net.state_dict().items())

    actor.send(chunk)
    actor.send(chunk)
    received = learner.chunks(timeout_s=1.0)
    assert len(received) == 2 and learner.chunks(timeout_s=0.0) == []
    got = received[0]
    assert got.version == 3 and got.steps == 24 and got.episodes == chunk.episodes
    for name in chunk.ARRAYS:
        np.testing.assert_array_equal(getattr(got, name).numpy(), getattr(chunk, name).numpy())
    assert not actor.stopped()
    learner.stop()
    assert actor.stopped()


def test_learner_trains_from_an_actor_over_a_shared_directory(tmp_path: Path) -> None:
    from marlin.train.distributed import DirectoryTransport, Job, run_actor, run_learner
    from marlin.train.mappo import MappoConfig

    shared = tmp_path / "shared"
    config = MappoConfig(total_steps=1024, n_envs=1, rollout_steps=256, epochs=1, hidden=32)

    def act() -> None:
        job = Job.load(shared, wait_s=30.0)
        run_actor(DirectoryTransport(shared, poll_s=0.02), job, 8, "batched", seed=1)

    thread = threading.Thread(target=act, daemon=True)
    thread.start()
    transport = DirectoryTransport(shared, poll_s=0.02)
    policy = run_learner(transport, SCENARIO, tmp_path / "out", config, chunk_steps=16)
    thread.join(timeout=30)
    assert policy.exists() and not thread.is_alive()
    rows = (tmp_path / "out" / "progress.jsonl").read_text().splitlines()
    # The learner uses whatever has arrived, so a slow machine makes fewer, larger updates.
    last = json.loads(rows[-1])
    assert len(rows) >= 2 and last["steps"] >= config.total_steps and "staleness" in last


def test_local_actors_feed_the_learner(tmp_path: Path) -> None:
    from marlin.train.distributed import train_distributed
    from marlin.train.mappo import MappoConfig

    config = MappoConfig(total_steps=768, n_envs=1, rollout_steps=256, epochs=1, hidden=32)
    policy = train_distributed(
        SCENARIO, tmp_path, config, actors=2, envs_per_actor=4, backend="batched", chunk_steps=16
    )
    assert policy.exists()
