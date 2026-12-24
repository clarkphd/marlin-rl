"""The batched environment against the per-environment code it mirrors."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from conftest import SCENARIOS
from marlin.batched import BatchedLocalisation
from marlin.batched.localisation import Unsupported
from marlin.config import make

QUIET_NAVIGATOR = {
    "type": "dead_reckoning",
    "heading_bias_std_deg": 0.0,
    "heading_walk_deg_per_sqrt_h": 0.0,
    "speed_scale_std": 0.0,
    "speed_noise_m_s": 0.0,
    "depth_noise_m": 0.0,
}


def scenario(**changes: Any) -> dict[str, Any]:
    """The two-vehicle scenario with fixed starts and every random error removed."""
    spec = json.loads((SCENARIOS / "two_auv_localisation.json").read_text())
    spec["ocean"]["current"] = {"type": "uniform", "east_m_s": 0.2, "north_m_s": -0.1}
    spec["network"] = {"type": "perfect"}
    starts = {
        "source": [12_000, 9_000, 200],
        "auv_1": [4_000, 5_000, 100],
        "auv_2": [15_000, 3_000, 100],
    }
    for platform in spec["platforms"]:
        platform["placement"] = {"type": "fixed", "position_m": starts[platform["id"]]}
        if platform["id"] != "source":
            platform["navigator"] = dict(QUIET_NAVIGATOR)
            platform["sensors"]["sonar"]["snr_noise_db"] = 0.0
    spec.update(changes)
    return spec


def test_batched_steps_match_the_scalar_world_exactly() -> None:
    spec = scenario()
    scalar = make(spec)
    batched = BatchedLocalisation(spec, n=3, seed=0)
    observations, _ = scalar.reset(seed=0)
    rng = np.random.default_rng(1)
    obs, _, state = batched.observe()
    # Everything but the tracker's belief (columns 6 to 8) is deterministic here.
    same = np.r_[0:6, 9:45]
    for step in range(60):
        expected = np.stack([observations[a] for a in ("auv_1", "auv_2")])
        np.testing.assert_allclose(obs[1][:, same], expected[:, same], atol=2e-6, err_msg=str(step))
        np.testing.assert_allclose(state[1], scalar.state(), atol=1e-6, err_msg=str(step))
        actions = rng.integers(0, 16, 2)
        observations, *_ = scalar.step({"auv_1": int(actions[0]), "auv_2": int(actions[1])})
        (obs, _, state), *_ = batched.step(np.tile(actions, (3, 1)))
    # The current carried the vehicles and dead reckoning missed it, in both.
    truth = scalar.world.platforms["auv_1"].state.position
    believed = scalar.world.platforms["auv_1"].navigator.position
    assert np.hypot(*(truth - believed)[:2]) > 1000.0
    np.testing.assert_allclose(batched.nav_position[1, 1], believed, atol=1e-6)


def test_batched_rewards_match_the_scalar_task() -> None:
    spec = scenario()
    spec["task"]["reward"] = [
        {"type": "standoff", "distance_m": 9000.0, "value": -1.0},
        {"type": "step", "value": -0.01},
    ]
    scalar, batched = make(spec), BatchedLocalisation(spec, n=2, seed=0)
    scalar.reset(seed=0)
    for _ in range(40):
        expected = scalar.step({"auv_1": 1, "auv_2": 7})[1]
        reward = batched.step(np.tile([1, 7], (2, 1)))[1]
        np.testing.assert_allclose(reward[0], [expected["auv_1"], expected["auv_2"]], atol=1e-6)
    assert reward[0, 0] < -0.5  # the pair has closed inside the stand-off distance


def test_batched_trackers_localise_as_well_as_the_scalar_ones() -> None:
    spec = scenario()
    spec["ocean"].pop("current")
    spec["task"]["error_tolerance_m"] = 1.0  # never succeed: compare at a fixed step
    steps, actions = 80, {"auv_1": 1, "auv_2": 6}

    errors = []
    for seed in range(6):
        scalar = make(spec)
        scalar.reset(seed=seed)
        for _ in range(steps):
            *_, infos = scalar.step(actions)
        errors += [infos[a]["localisation_error_m"] for a in actions]

    batched = BatchedLocalisation(spec, n=64, seed=0)
    for _ in range(steps):
        batched.step(np.tile([1, 6], (64, 1)))
    mean, spread = batched._belief()
    batch_errors = batched._error(mean)

    # On this geometry both codes settle about 800 m from the source.
    assert np.median(errors) < 1200.0 and np.median(batch_errors) < 1200.0
    assert np.median(batch_errors) == pytest.approx(np.median(errors), abs=150.0)
    assert np.median(spread) < 1000.0


def test_batched_acoustic_link_reaches_only_within_modem_range() -> None:
    for x2, expect in ((6_000, True), (19_500, False)):
        spec = scenario(network={"type": "acoustic"})
        spec["platforms"][1]["placement"]["position_m"] = [500, 10_000, 100]
        spec["platforms"][2]["placement"]["position_m"] = [x2, 10_000, 100]
        batched = BatchedLocalisation(spec, n=8, seed=0)
        for _ in range(6):
            batched.step(np.tile([4, 4], (8, 1)))  # both head north, keeping their separation
        delivered, lost = batched.messages[:, 1].sum(), batched.messages[:, 2].sum()
        assert bool(delivered > 0.9 * (delivered + lost)) is expect
        assert bool(batched.heard.any()) is expect


def test_episodes_end_and_restart() -> None:
    spec = scenario()
    spec["task"]["max_steps"] = 5
    batched = BatchedLocalisation(spec, n=4, seed=0)
    for step in range(1, 6):
        _, _, done, out_of_time, _, summaries = batched.step(np.zeros((4, 2), dtype=int))
        assert bool(done.all()) is (step == 5)
    assert out_of_time.all() and len(summaries) == 4 and summaries[0]["length"] == 5
    assert (batched.step_count == 0).all() and not batched.history.any()


def test_unsupported_scenarios_are_refused_with_a_reason() -> None:
    with pytest.raises(Unsupported, match="changes between episodes"):
        BatchedLocalisation(SCENARIOS / "celtic_sea_localisation.json", n=2)
    with pytest.raises(Unsupported, match="not 'localise'"):
        BatchedLocalisation(SCENARIOS / "search_deep_water.json", n=2)


def test_shards_give_the_same_interface(tmp_path: Any) -> None:
    from marlin.batched.shards import ShardedEnv

    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario()))
    envs = ShardedEnv(path, n=6, workers=2, seed=0)
    try:
        obs, alive, state = envs.observe()
        assert obs.shape == (6, 2, 45) and alive.shape == (6, 2) and state.shape == (6, 9)
        nxt, reward, done, *_ = envs.step(np.zeros((6, 2), dtype=int))
        assert nxt[0].shape == (6, 2, 45) and reward.shape == (6, 2) and done.shape == (6,)
        assert (envs.n_agents, envs.obs_size, envs.state_size, envs.n_actions) == (2, 45, 9, 16)
    finally:
        envs.close()


@pytest.mark.rl
def test_trainer_runs_on_the_batched_environment(tmp_path: Any) -> None:
    from marlin.train.mappo import MappoConfig, train

    config = MappoConfig(total_steps=640, n_envs=8, rollout_steps=40, epochs=1, torch_threads=1)
    policy = train(SCENARIOS / "two_auv_localisation.json", tmp_path, config, backend="batched")
    assert policy.exists()


def test_search_by_arrival_with_heading_and_dive_actions() -> None:
    """The thesis search: straight legs with dives, success on coming within 3 km."""
    from marlin.batched import make_batched

    env = make_batched(SCENARIOS / "thesis_search_deep_water.json", 4, seed=0)
    assert env.n_actions == 112
    start = env.position[:, env.agents[0]].copy()
    env.step(np.full((4, 1), 1))  # heading 0, the shallowest dive
    moved = env.position[:, env.agents[0]] - start
    assert np.allclose(moved[:, 0], 500.0 * np.cos(np.deg2rad(3.0)), atol=1.0)
    assert np.allclose(moved[:, 2], 500.0 * np.sin(np.deg2rad(3.0)), atol=1.0)
    # A vehicle put beside the source arrives at the next step.
    env.position[:, env.agents[0]] = env.position[:, env.targets[0]] + [1000.0, 0.0, 0.0]
    done = env.step(np.zeros((4, 1), dtype=np.int64))[2]
    assert done.all()


def test_start_depth_and_source_level_are_drawn_each_episode() -> None:
    """Depth ranges and a level spread give a new draw per episode, in both environments."""
    from marlin.batched import make_batched
    from marlin.config import make

    spec = json.loads((SCENARIOS / "two_auv_localisation.json").read_text())
    spec["platforms"][0]["placement"]["depth_m"] = [50.0, 400.0]
    spec["platforms"][0]["tones"][0]["level_spread_db"] = 3.0
    env = make_batched(spec, 256, seed=0)
    depth = env.position[:, env.targets[0], 2]
    assert depth.min() >= 50.0 and depth.max() <= 400.0 and depth.std() > 50.0
    assert np.abs(env.level_offset).max() <= 3.0 and env.level_offset.std() > 1.0
    before = env.level_offset.copy()
    env._reset(np.ones(256, dtype=bool))
    assert not np.allclose(before, env.level_offset)

    scalar = make(spec)
    seen = set()
    for seed in range(4):
        scalar.reset(seed=seed)
        source = scalar.world.platforms[spec["platforms"][0]["id"]]
        assert 50.0 <= source.state.position[2] <= 400.0
        assert abs(source.tone_offsets_db[0]) <= 3.0
        seen.add(round(float(source.state.position[2]), 3))
    assert len(seen) == 4


def test_ranging_lines_up_the_vehicles_charts_and_relative_error_ignores_shared_drift() -> None:
    """Measured ranges between vehicles hold their dead-reckoned charts together."""
    from marlin.batched import make_batched

    spec = json.loads(
        (SCENARIOS / "batched_only" / "four_auv_relative_localisation.json").read_text()
    )
    spec["task"]["error_tolerance_m"] = 0.001  # never stop early
    spec["task"]["max_steps"] = 200
    for platform in spec["platforms"][1:]:  # the tracker the thresholds below were set with
        platform["placement"]["min_separation_m"]["source"] = 5000.0
        platform["estimators"]["tracker"].update({"n_particles": 2000, "roughening_fraction": 0.0})
    plain = json.loads(json.dumps(spec))
    plain["network"].pop("range_sigma_m")

    def slip(scenario: dict[str, Any]) -> float:
        from marlin.baselines import POLICIES

        env = make_batched(scenario, 16, seed=0)
        rows: list[dict[str, float]] = []
        while not rows:  # steering at the estimate brings the vehicles within modem range
            rows = env.step(POLICIES["greedy"](env))[5]
        return float(np.mean([row["frame_offset_error_m"] for row in rows]))

    with_ranging, without = slip(spec), slip(plain)
    assert without > 50.0  # the charts drift apart
    assert with_ranging < 20.0 and with_ranging < without / 5

    # A drift common to the estimate and the vehicle does not count in the relative frame.
    env = make_batched(spec, 4, seed=0)
    mean = env._belief()[0]
    before = env._error(mean)
    env.nav_position[:, env.agents, :2] += 500.0
    mean[..., :2] += 500.0
    assert np.allclose(env._error(mean), before)


def test_own_position_from_the_team_beats_dead_reckoning_alone() -> None:
    """Averaging the team's charts through measured ranges roughly halves the position error."""
    from marlin.baselines import POLICIES
    from marlin.batched import make_batched

    spec = json.loads((SCENARIOS / "batched_only" / "four_auv_joint_localisation.json").read_text())
    spec["task"]["error_tolerance_m"] = 0.001
    spec["task"]["max_steps"] = 200
    env = make_batched(spec, 32, seed=0)
    rows: list[dict[str, float]] = []
    while not rows:
        rows = env.step(POLICIES["greedy"](env))[5]
    alone = float(np.mean([row["navigation_error_m"] for row in rows]))
    team = float(np.mean([row["own_position_error_m"] for row in rows]))
    assert team < 0.75 * alone


def test_jitter_scaled_to_the_spread_lets_the_belief_tighten() -> None:
    """A fixed jitter holds the belief's spread up; a scaled one lets it fall below it."""
    from marlin.baselines import POLICIES
    from marlin.batched import make_batched

    spec = json.loads(
        (SCENARIOS / "batched_only" / "four_auv_relative_localisation.json").read_text()
    )
    spec["task"]["error_tolerance_m"] = 0.001
    spec["task"]["max_steps"] = 250
    fixed = json.loads(json.dumps(spec))
    for platform in fixed["platforms"][1:]:
        platform["estimators"]["tracker"]["roughening_fraction"] = 0.0

    def spread(scenario: dict[str, Any]) -> float:
        env = make_batched(scenario, 8, seed=0)
        rows: list[dict[str, float]] = []
        while not rows:
            rows = env.step(POLICIES["greedy"](env))[5]
        return float(np.median([row["belief_spread_m"] for row in rows]))

    assert spread(spec) < 0.5 * spread(fixed)


def test_a_sound_speed_profile_is_drawn_each_episode_and_can_be_observed() -> None:
    """Copies with different profiles see different sound fields and report their profile."""
    from marlin.batched import make_batched

    spec = json.loads(
        (SCENARIOS / "batched_only" / "four_auv_deep_water_profiles.json").read_text()
    )
    spec["ocean"]["x_km"] = spec["ocean"]["y_km"] = 30.0
    spec["sound_speed_profiles"] = spec["sound_speed_profiles"][::3]  # two, to keep it quick
    env = make_batched(spec, 16, seed=0)
    assert env._profile_set is not None
    index = env._profile_set.index
    assert set(index) == {0, 1}
    observation = env.observe()[0]
    profile = observation[:, 0, -8:]
    assert np.allclose(profile[index == 0], profile[index == 0][0])
    assert not np.allclose(profile[index == 0][0], profile[index == 1][0])
    # The same path has a different loss under the two profiles.
    env._using(np.array([int(np.flatnonzero(index == 0)[0]), int(np.flatnonzero(index == 1)[0])]))
    loss = env._service.loss_many(np.full(2, 20_000.0), np.full(2, 200.0), np.full(2, 300.0), 300.0)
    assert abs(float(loss[0] - loss[1])) > 0.5


def test_detection_reward_is_paid_only_to_vehicles_that_detect() -> None:
    from marlin.batched import make_batched

    spec = json.loads((SCENARIOS / "four_auv_localisation.json").read_text())
    spec["task"]["shared_reward"] = False
    spec["task"]["reward"] = [{"type": "detection", "value": 0.5}]
    env = make_batched(spec, 64, seed=3)
    _, reward, *_ = env.step(np.zeros((64, env.A), dtype=np.int64))
    assert np.allclose(reward, np.where(env.detected, 0.5, 0.0))
    assert env.detected.any() and not env.detected.all()


def test_coverage_records_own_track_and_new_ground_pays_once() -> None:
    from marlin.batched import make_batched

    spec = json.loads((SCENARIOS / "four_auv_localisation.json").read_text())
    spec["task"]["shared_reward"] = False
    spec["task"]["reward"] = [{"type": "new_ground", "value": 1.0, "cells": 6}]
    spec["task"]["observation"].append({"type": "coverage", "cells": 6})
    env = make_batched(spec, 16, seed=2)
    obs = env.observe()[0]
    grid = obs[..., -36:]
    assert np.all(grid.sum(-1) >= 1)  # the start square at least
    total = np.zeros((16, env.A))
    for _ in range(40):
        _, reward, done, *_ = env.step(np.zeros((16, env.A), dtype=np.int64))
        total += np.where(np.asarray(done)[:, None] > 0.5, 0.0, reward)
        if np.asarray(done).any():
            break
    # Each square pays once: the pay can never exceed the squares marked.
    assert np.all(total <= env.covered.reshape(16, env.A, -1).sum(-1))
    assert total.max() >= 1.0


def test_fading_matches_its_closed_form_and_estimates_cost_bits() -> None:
    """Both environments fade a packet by one exponential draw; its mean success is an integral."""
    from scipy.integrate import quad

    from conftest import SCENARIOS
    from marlin.comms.network import AcousticNetwork
    from marlin.localisation.base import ESTIMATE_BITS, REPORT_BITS

    quiet = {"frequency_hz": 900.0, "source_level_db": 172.0, "bandwidth_hz": 100.0}
    spec = scenario(network={"type": "acoustic", "fading": "rayleigh"})
    for platform in spec["platforms"][1:]:
        platform["modem"] = {**quiet, "bit_rate_bps": 50.0}
    batched = BatchedLocalisation(spec, n=4000, seed=0)
    network = batched.network
    assert isinstance(network, AcousticNetwork)
    batched._world.reset(seed=0)
    snr = network.link_snr_db(batched._world, "auv_1", "auv_2")
    expected = quad(
        lambda g: np.exp(-g) * network.packet_success(snr + 10 * np.log10(g), 100, 50, REPORT_BITS),
        1e-9,
        60,
        limit=200,
    )[0]
    assert 0.05 < expected < 0.95  # a level at which fading decides
    batched.position[:, batched.agents] = [
        batched._world.platforms[a].state.position for a in batched.agent_ids
    ]
    batched.step_count[:] = 0
    batched._send()
    assert batched.link_success[:, 1, 0].mean() == pytest.approx(expected, abs=0.03)

    learned = BatchedLocalisation(SCENARIOS / "four_auv_learned_localisation.json", n=1, seed=0)
    assert learned._report_bits == [REPORT_BITS + ESTIMATE_BITS] * learned.A


def test_a_belief_in_the_wrong_place_starts_again() -> None:
    """A collapsed cloud far from the source stays there for good, unless restarts are on."""
    errors, restarts = {}, {}
    for odds in (0.0, 1000.0):
        spec = scenario()
        spec["task"]["error_tolerance_m"] = 1.0  # never succeed: look at a fixed step
        for platform in spec["platforms"][1:]:
            platform["estimators"]["tracker"]["restart_evidence"] = odds
        env = BatchedLocalisation(spec, n=32, seed=0)
        env.particles[..., 0] = 2_000.0 + env.rng.normal(0.0, 100.0, env.particles.shape[:3])
        env.particles[..., 1] = 18_000.0 + env.rng.normal(0.0, 100.0, env.particles.shape[:3])
        for _ in range(80):
            env.step(np.tile([1, 6], (32, 1)))
        errors[odds] = float(np.median(env._error(env._belief()[0])))
        restarts[odds] = int(env.restarts.sum())
    assert restarts[0.0] == 0 and restarts[1000.0] >= 32
    assert errors[1000.0] < 1_500.0 < 4_000.0 < errors[0.0]


def test_a_sound_belief_is_left_alone() -> None:
    spec = scenario()
    spec["task"]["error_tolerance_m"] = 1.0
    for platform in spec["platforms"][1:]:
        platform["estimators"]["tracker"]["restart_evidence"] = 1000.0
    env = BatchedLocalisation(spec, n=64, seed=0)
    for _ in range(80):
        env.step(np.tile([1, 6], (64, 1)))
    assert env.restarts.mean() < 0.05
