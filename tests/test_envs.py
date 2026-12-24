"""The learning interfaces and the tasks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from conftest import SCENARIOS, search_scenario
from marlin.config import load_scenario, make, make_single, override
from marlin.localisation import Measurement, ParticleTracker
from marlin.propagation.base import MODELS


@pytest.mark.parametrize("path", sorted(SCENARIOS.glob("*.json")), ids=lambda p: p.stem)
def test_example_scenarios_pass_the_pettingzoo_api_test(path: Path) -> None:
    scenario = json.loads(path.read_text())
    model = scenario.get("network", {}).get("model", {})
    if model.get("type") == "band_field":
        # Its table of modem loss takes minutes of ten cores in deep water. The table itself
        # is tested in shallow water (test_wavenumber.py); here the model only has to build.
        MODELS.create(model)
        scenario = override(scenario, {"network.model": {"type": "spherical"}})
    if "depth_tolerance_m" in scenario.get("propagation", {}):
        # One field for each 300 m of source depth in place of each 25 m: 6 s of solving apiece.
        scenario = override(scenario, {"propagation.depth_tolerance_m": 300.0})
    parallel_api_test(make(scenario), num_cycles=50)


def test_single_agent_environment_passes_the_gymnasium_checker() -> None:
    check_env(make_single(SCENARIOS / "search_deep_water.json"), skip_render_check=True)


def test_unknown_keys_and_parts_are_refused() -> None:
    with pytest.raises(ValueError, match="oceann"):
        load_scenario(search_scenario(oceann={}))
    with pytest.raises(ValueError, match="unknown propagation model 'bellhop'"):
        make(search_scenario(propagation={"model": {"type": "bellhop"}}))
    with pytest.raises(ValueError, match="needs one agent"):
        make_single(SCENARIOS / "two_auv_localisation.json")


def test_same_seed_gives_the_same_episode() -> None:
    def run(seed: int) -> list[np.ndarray]:
        env = make(SCENARIOS / "two_auv_localisation.json")
        observations, _ = env.reset(seed=seed)
        out = [np.concatenate(list(observations.values()))]
        for step in range(30):
            observations, *_ = env.step({a: step % 16 for a in env.agents})
            out.append(np.concatenate(list(observations.values())))
        return out

    first, again, other = run(7), run(7), run(8)
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(first[0], other[0])


def test_search_ends_on_arrival_with_the_arrival_bonus() -> None:
    env = make_single(search_scenario())
    env.reset(seed=0)
    world = env.world
    total, done, info = 0.0, False, {}
    for _ in range(200):
        vehicle, source = world.platforms["vehicle"].state, world.platforms["source"].state
        bearing = np.arctan2(*(source.position[:2] - vehicle.position[:2])[::-1])
        heading = int(np.round(bearing / (2 * np.pi / 16))) % 16
        _, reward, done, _, info = env.step(heading * 7)  # level flight on that heading
        total += reward
        if done:
            break
    assert done and info["reason"] == "arrived" and info["success"]
    assert info["range_to_target_m"] < 3000.0
    assert info["reward_terms"]["arrived"] == 1000.0
    # About 32 km to close at 500 m a step; every step costs 1 and pays 1 on detection.
    assert 900.0 < total <= 1000.0


def test_battery_exhaustion_ends_the_search() -> None:
    scenario = search_scenario()
    scenario["platforms"][1]["endurance_h"] = 1.0
    env = make_single(scenario)
    env.reset(seed=0)
    steps = 0
    terminated, info = False, {}
    while not terminated and steps < 20:
        *_, terminated, _, info = env.step(8 * 7)  # heading west, away from the source
        steps += 1
    assert terminated and info["reason"] == "battery_exhausted" and steps == 8


def test_particle_tracker_localises_from_two_receivers() -> None:
    env = make(SCENARIOS / "two_auv_localisation.json")
    env.reset(seed=4)
    world = env.world
    source = np.array([12_000.0, 9_000.0, 200.0])
    tracker = ParticleTracker(
        n_particles=4000,
        source_level_db=150.0,
        noise_level_db=65.0,
        snr_sigma_db=2.0,
        depth_prior_m=(150.0, 250.0),
    )
    rng = np.random.default_rng(0)
    tracker.reset(world.platforms["auv_1"], world, rng)
    assert np.hypot(*(tracker.mean[:2] - source[:2])) > 1500.0
    start_spread = tracker.spread_m
    # Two receivers on crossing tracks; three range circles fix a point.
    for k in range(40):
        for receiver in (
            [4000.0 + 250.0 * k, 5000.0, 100.0],
            [15_000.0, 2000.0 + 300.0 * k, 100.0],
        ):
            rx = np.array(receiver)
            snr = 150.0 - 20 * np.log10(np.linalg.norm(rx - source)) - 65.0 + rng.normal(0, 1.0)
            tracker.update(Measurement(rx, snr, snr > 6.0, 0.0, 300.0), rng)
    assert np.hypot(*(tracker.mean[:2] - source[:2])) < 400.0
    assert tracker.spread_m < 0.1 * start_spread


def test_reports_reach_the_partner_only_within_modem_range() -> None:
    env = make(SCENARIOS / "two_auv_localisation.json")
    env.reset(seed=1)
    world = env.world
    a, b = world.platforms["auv_1"], world.platforms["auv_2"]
    for separation, expect in ((2_000.0, True), (18_000.0, False)):
        world.network.reset()
        heard = 0
        for _ in range(10):
            a.state.position[:] = [1000.0, 10_000.0, 100.0]
            b.state.position[:] = [1000.0 + separation, 10_000.0, 100.0]
            world.step({"auv_1": 4, "auv_2": 4})
            heard += len(world.inbox["auv_1"]) + len(world.inbox["auv_2"])
        assert (heard >= 8) is expect, (separation, heard)
        assert (world.network.delivered > 0) is expect


def test_localisation_reward_is_the_fall_in_error() -> None:
    env = make(SCENARIOS / "two_auv_localisation.json")
    _, infos = env.reset(seed=2)
    before = infos["auv_1"]["localisation_error_m"]
    _, _, _, _, infos = env.step({"auv_1": 0, "auv_2": 0})
    after = infos["auv_1"]["localisation_error_m"]
    assert infos["auv_1"]["reward_terms"]["localisation_gain"] == pytest.approx(
        (before - after) / 1000.0
    )


def test_gridded_ocean_reads_the_celtic_sea_shelf() -> None:
    env = make(SCENARIOS / "celtic_sea_localisation.json")
    ocean = env.world.ocean
    assert ocean.x_size == pytest.approx(28_900, rel=0.01)
    depth = ocean.water_depth(*ocean._survey())
    assert depth.min() > 95.0 and depth.max() < 140.0
    first = ocean.profile_at(1000.0, 1000.0).copy()
    seen = set()
    for seed in range(4):
        ocean.reset(np.random.default_rng(seed))
        seen.add(float(ocean.profile_at(1000.0, 1000.0)[0]))
    assert len(seen) > 1 and np.all((first > 1480.0) & (first < 1530.0))


@pytest.mark.pe
def test_shelf_loss_lies_between_cylindrical_and_spherical_spreading() -> None:
    env = make(SCENARIOS / "celtic_sea_localisation.json")
    env.reset(seed=1)
    world = env.world
    source = world.platforms["source"].state.position
    ranges = np.arange(3000.0, 12_000.0, 250.0)
    offsets = [np.array([r, 0.0, 10.0]) for r in ranges]
    loss = np.mean([world.propagation.loss_db(source, source + o, 100.0) for o in offsets])
    mid = float(np.mean(np.log10(ranges)))
    assert 10 * mid + 10 < loss < 20 * mid + 5
    assert world.propagation.solves == 1


@pytest.mark.rl
def test_trainer_runs_and_writes_a_policy(tmp_path: Path) -> None:
    from marlin.train.mappo import MappoConfig, train

    config = MappoConfig(total_steps=512, n_envs=2, rollout_steps=128, epochs=1, torch_threads=1)
    policy = train(SCENARIOS / "two_auv_localisation.json", tmp_path, config)
    assert policy.exists()
    rows = (tmp_path / "progress.jsonl").read_text().splitlines()
    assert len(rows) == 2 and '"entropy"' in rows[-1]


def test_scalar_and_array_depth_lookups_agree() -> None:
    ocean = make(SCENARIOS / "celtic_sea_localisation.json").world.ocean
    rng = np.random.default_rng(0)
    x = rng.uniform(-500.0, ocean.x_size + 500.0, 50)
    y = rng.uniform(-500.0, ocean.y_size + 500.0, 50)
    one_by_one = [ocean.water_depth_at(a, b) for a, b in zip(x, y, strict=True)]
    np.testing.assert_allclose(one_by_one, ocean.water_depth(x, y), atol=1e-9)


def test_a_marlin_3_file_is_named_as_such() -> None:
    with pytest.raises(ValueError, match="configuration file of MARLIN 3"):
        load_scenario({"platform": {}, "ocean": {}})


def test_the_approach_reward_adds_up_to_the_distance_closed() -> None:
    spec = json.loads((SCENARIOS / "first_search.json").read_text())
    spec["task"]["reward"] = [{"type": "approach", "value": 2.0}]
    env = make_single(spec)
    _, info = env.reset(seed=3)
    start = info["range_to_target_m"]
    total = 0.0
    for _ in range(5):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += float(reward)
        if terminated or truncated:
            break
    assert total == pytest.approx(2.0 * (start - info["range_to_target_m"]) / 1000.0)
