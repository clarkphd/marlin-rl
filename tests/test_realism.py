"""Warnings for privileged information, and a source that moves."""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pytest

from conftest import SCENARIOS
from marlin.batched import BatchedLocalisation
from marlin.config import make
from marlin.realism import PrivilegedInformationWarning, audit


def load(name: str) -> dict[str, Any]:
    spec: dict[str, Any] = json.loads((SCENARIOS / f"{name}.json").read_text())
    return spec


@pytest.mark.parametrize(
    "name", ["two_auv_localisation", "four_auv_localisation", "four_auv_moving_source"]
)
def test_shipped_localisation_scenarios_hold_no_privileged_information(name: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", PrivilegedInformationWarning)
        env = make(load(name))
    assert audit(env.world, env.task).privileged == []


def test_privileged_observations_and_parts_warn() -> None:
    spec = load("two_auv_localisation")
    spec["task"]["observation"] = [
        {"type": "snr", "detections_only": False},
        {"type": "history", "steps": 2, "detections_only": False},
        {"type": "teammates"},
    ]
    spec["network"] = {"type": "perfect"}
    spec["platforms"][1]["navigator"] = {"type": "perfect"}
    with pytest.warns(PrivilegedInformationWarning) as caught:
        env = make(spec)
    text = " | ".join(str(w.message) for w in caught)
    for part in ("Snr", "History", "Teammates", "network 'perfect'", "navigator 'perfect'"):
        assert part in text
    assert len(audit(env.world, env.task).privileged) == 5


def test_assumed_knowledge_is_listed() -> None:
    spec = load("two_auv_localisation")
    tracker = spec["platforms"][1]["estimators"]["tracker"]
    tracker.update({"depth_prior_m": [200.0, 200.0], "model": "world"})
    env = make(spec)
    notes = " | ".join(audit(env.world, env.task).assumed)
    for part in ("source level exactly", "source depth exactly", "true ocean", "at rest"):
        assert part in notes


def test_no_ratio_reaches_the_policy_without_a_detection() -> None:
    spec = load("two_auv_localisation")
    spec["task"]["observation"] = [{"type": "snr"}]
    env = BatchedLocalisation(spec, n=64, seed=0)
    obs = env.observe()[0][..., 0]
    assert (~env.detected).any() and (env.snr[~env.detected] > 0.0).any()
    assert np.all(obs[~env.detected] == 0.0)


def test_a_transit_source_moves_and_the_tracker_follows() -> None:
    spec = load("four_auv_moving_source")
    env = BatchedLocalisation(spec, n=8, seed=0)
    assert env.particles.shape[-1] == 6
    start = env.position[:, 0, :2].copy()
    actions = np.zeros((8, 4), dtype=np.int64)
    for _ in range(10):
        env.step(actions)
    moved = np.linalg.norm(env.position[:, 0, :2] - start, axis=1)
    np.testing.assert_allclose(moved, 0.8 * 120.0 * 10, rtol=0.02)
    assert np.all(env.particles[..., :2] >= 0.0)
    assert np.all(env.particles[..., 0] <= env.size[0])

    scalar = make(spec)
    scalar.reset(seed=0)
    before = scalar.world.platforms["source"].state.position.copy()
    for _ in range(10):
        scalar.step({a: 0 for a in scalar.agents})
    after = scalar.world.platforms["source"].state.position
    assert 0.9 * 960.0 < float(np.linalg.norm(after[:2] - before[:2])) < 1.05 * 960.0
    assert scalar.world.platforms["auv_1"].estimators["tracker"].particles.shape == (2000, 6)
