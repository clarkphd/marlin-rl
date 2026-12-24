"""Baseline policies, the belief map and loss by range and depth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import SCENARIOS
from marlin.baselines import POLICIES, evaluate
from marlin.batched import BatchedLocalisation
from marlin.config import make
from marlin.propagation.base import Field
from marlin.tasks.localise import BeliefMap


def two_vehicles(**task: Any) -> dict[str, Any]:
    spec: dict[str, Any] = json.loads((SCENARIOS / "two_auv_localisation.json").read_text())
    spec["task"].update(task)
    return spec


def test_field_array_lookup_matches_the_point_lookup() -> None:
    rng = np.random.default_rng(0)
    for depths in (np.arange(5.0, 100.0, 5.0), np.array([5.0, 7.0, 20.0, 60.0, 95.0])):
        field = Field(
            ranges=np.arange(0.0, 5000.0, 50.0),
            depths=depths,
            loss_db=rng.uniform(40.0, 120.0, (100, depths.size)),
            frequency_hz=100.0,
            source_depth_m=10.0,
            model="test",
        )
        r = rng.uniform(-100.0, 5200.0, 400)
        z = rng.uniform(0.5, 110.0, 400)
        expected = np.array([field.loss_at(a, b) for a, b in zip(r, z, strict=True)])
        np.testing.assert_allclose(field.loss_many(r, z), expected, atol=1e-9)
        single = field.loss_many(r.astype(np.float32), z.astype(np.float32))
        assert single.dtype == np.float32
        np.testing.assert_allclose(single, expected, atol=2e-2)
        # One depth for many ranges takes the single-row path.
        row = np.array([field.loss_at(a, 33.0) for a in r])
        np.testing.assert_allclose(field.loss_many(r, 33.0), row, atol=1e-9)


def test_belief_map_is_a_probability_by_bearing_and_range() -> None:
    term = BeliefMap(n_bearings=8, range_edges_km=[1.0, 3.0])
    assert term.size == 24
    # East of the platform at 2 km: sector 4 of 8 (sectors start at west), middle band.
    assert int(term.cells(np.array([2000.0]), np.array([1.0]))[0]) == 4 * 3 + 1
    assert int(term.cells(np.array([-500.0]), np.array([-1.0]))[0]) == 0
    assert int(term.cells(np.array([0.0]), np.array([9000.0]))[0]) == 6 * 3 + 2


def test_batched_belief_map_matches_the_scalar_one() -> None:
    spec = two_vehicles()
    spec["task"]["observation"] = [
        {"type": "belief_map", "n_bearings": 8, "range_edges_km": [2, 6]}
    ]
    batched = BatchedLocalisation(spec, n=3, seed=0)
    obs = batched.observe()[0]
    assert obs.shape == (3, 2, 24)
    np.testing.assert_allclose(obs.sum(axis=-1), 1.0, atol=1e-5)
    scalar = make(spec)
    observations, _ = scalar.reset(seed=0)
    for value in observations.values():
        assert value.shape == (24,) and abs(float(value.sum()) - 1.0) < 1e-6


@pytest.mark.slow
def test_lookahead_baselines_beat_random_actions() -> None:
    spec = two_vehicles(max_steps=150)
    results = {
        name: evaluate(spec, POLICIES[name], episodes=24, seed=5)
        for name in ("random", "greedy", "space_aware_infotaxis")
    }
    assert results["random"]["success"] < 0.5
    for name in ("greedy", "space_aware_infotaxis"):
        assert results[name]["success"] > 0.8
        assert results[name]["length"] < results["random"]["length"]
    assert len(results["greedy"]["episodes"]) == 24


def test_every_baseline_gives_one_action_for_each_agent() -> None:
    env = BatchedLocalisation(two_vehicles(), n=4, seed=0)
    for policy in POLICIES.values():
        actions = policy(env)
        assert actions.shape == (4, 2)
        assert actions.min() >= 0 and actions.max() < env.n_actions


def test_infotaxis_with_the_distance_rule_does_not_move_too_close() -> None:
    env = BatchedLocalisation(two_vehicles(), n=32, seed=0)
    own = env.nav_position[:, env.agents, :2]
    # Every particle lies 2,080 m east: one step of 180 m east breaks the 2 km rule.
    env.particles[..., 0] = own[..., 0, None] + 2080.0
    env.particles[..., 1] = own[..., 1, None]
    step = env.speed[:, env.agents].mean() * env.dt
    headings = env._platforms[env.agents[0]].actions._headings

    def distance_after(name: str) -> np.ndarray:
        chosen = headings[POLICIES[name](env)]
        return np.hypot(2080.0 - step * np.cos(chosen), step * np.sin(chosen))

    assert (distance_after("space_aware_infotaxis") < 2000.0).any()
    assert (distance_after("space_aware_infotaxis_standoff") >= 2000.0).all()


def test_evaluation_keeps_traces_when_asked() -> None:
    result = evaluate(two_vehicles(max_steps=12), POLICIES["greedy"], episodes=3, seed=1, trace=2)
    assert len(result["traces"]) == 2
    trace = result["traces"][0]
    assert len(trace["agents"]) >= 1 and len(trace["agents"][0]) == 2


@pytest.mark.pe
def test_batched_environment_runs_range_independent_fields() -> None:
    pytest.importorskip("pyram")
    spec = json.loads((SCENARIOS / "shelf_single_auv_localisation.json").read_text())
    for platform in spec["platforms"][1:]:
        platform["estimators"]["tracker"]["n_particles"] = 200
    batched = BatchedLocalisation(spec, n=2, seed=0)
    scalar = make(spec)
    scalar.reset(seed=0)
    world = scalar.unwrapped.world if hasattr(scalar, "unwrapped") else scalar.world
    source, vehicle = (world.platforms[k].state.position for k in ("source", "auv"))
    expected = world.propagation.loss_db(source, vehicle, 200.0)
    distance = np.array([np.hypot(*(source[:2] - vehicle[:2]))])
    got = batched._service.loss_many(distance, source[2], vehicle[2], 200.0)
    assert abs(float(got[0]) - expected) < 1e-6
    # The tracker predicts by reciprocity: the same field family, within a few decibels.
    tracker = world.platforms["auv"].estimators["tracker"]
    assert tracker.model is None
    for _ in range(3):
        batched.step(np.zeros((2, 1), dtype=np.int64))
    assert np.isfinite(batched.weights).all()


def test_phases_split_an_episode_at_the_first_detection(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from marlin.plot import phases, plot_phases

    trace = {
        "detected": [[0, 0], [0, 0], [0, 0], [0, 1], [0, 0], [1, 1]],
        "error_m": [[9e3, 9e3], [9e3, 8e3], [8e3, 8e3], [4e3, 2e3], [2e3, 2e3], [500.0, 300.0]],
    }
    silent = {"detected": [[0, 0]] * 4, "error_m": [[9e3, 9e3]] * 4}
    result = {"traces": [trace, silent]}
    split = phases(result)
    assert split["first_detection_step"].tolist() == [3, -1]
    assert split["steps"].tolist() == [6, 4]
    assert split["final_error_m"][0] == 400.0
    assert abs(split["detection_fraction_after_first"][0] - 2 / 3) < 1e-9
    out = plot_phases({"two vehicles": result}, tmp_path / "phases.png", step_s=300.0)
    assert out.stat().st_size > 0


def test_hand_over_switches_each_agent_on_its_own_belief() -> None:
    """An agent with a tight belief takes the fixing policy's action; the rest keep searching."""
    from marlin.baselines import hand_over, named_policy
    from marlin.batched import make_batched

    env = make_batched(SCENARIOS / "four_auv_localisation.json", 8, seed=0)
    spread = env._belief()[1]
    limit = float(np.median(spread))
    assert (spread < limit).any() and (spread >= limit).any()

    def search(_: Any) -> Any:
        return np.full((env.n, env.A), 1, dtype=np.int64)

    def fix(_: Any) -> Any:
        return np.full((env.n, env.A), 2, dtype=np.int64)

    actions = hand_over(search, fix, spread_m=limit)(env)
    assert np.array_equal(actions, np.where(spread < limit, 2, 1))
    # Never tight: all search. By name, a baseline is itself.
    assert (hand_over(search, fix, spread_m=0.0)(env) == 1).all()
    assert named_policy("greedy") is POLICIES["greedy"]
    with pytest.raises(ValueError):
        hand_over(lambda _: np.zeros((env.n, env.A, 4)), fix)(env)
