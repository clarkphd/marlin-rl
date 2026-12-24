"""Tests for the literature ASW / SAR search-pattern baseline policies."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest

import marlin  # noqa: F401 — registers Marlin-v3
from marlin.baselines import (
    BarrierPatrolPolicy,
    ExpandingSquarePolicy,
    GreedyPdPolicy,
    OraclePolicy,
    SectorSearchPolicy,
    create_baseline,
    evaluate_policy,
)
from marlin.registry import BASELINE_POLICIES

SMALL_ENV = {
    "ocean": {"type": "idealised", "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0}},
    "source": {
        "position_m": [15000.0, 15000.0, 250.0],
        "frequency_hz": 100.0,
        "source_level_db": 190.0,
    },
    "platform": {
        "position_m": [10000.0, 10000.0, 100.0],
        "velocity_ms": 1.0,
        "battery_hours": 24.0,
        "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 16},
        "sensor": {"type": "threshold", "threshold_db": 10.0},
    },
    "propagation": {"model": "spherical", "mode": "full"},
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {"type": "flat", "components": {"snr": True, "history_steps": 2}},
    "reward": {"components": [{"type": "terminal_bonus", "params": {"value": 1.0}}]},
    "termination": {"battery": True, "out_of_bounds": False, "min_range_m": 1500.0},
    "time_step_s": 500.0,
}


def make_env():
    return gym.make("Marlin-v3", config=SMALL_ENV)


def rollout(policy, env, seed: int = 3, n_steps: int = 60):
    positions = []
    obs, _ = env.reset(seed=seed)
    policy.reset()
    info = {}
    for _ in range(n_steps):
        obs, _, term, trunc, info = env.step(policy.act(obs))
        positions.append(env.unwrapped.platform.position[:2].copy())
        if term or trunc:
            break
    return np.array(positions), info


class TestRegistry:
    def test_all_builtin_policies_registered(self):
        for name in (
            "oracle",
            "random",
            "lawnmower",
            "spiral",
            "gradient",
            "lawnmower_gradient",
            "expanding_square",
            "sector_search",
            "barrier_patrol",
            "greedy_pd",
            "transit",
        ):
            assert name in BASELINE_POLICIES

    def test_create_baseline_roundtrip(self):
        env = make_env()
        policy = create_baseline("sector_search", env, radius_m=4000.0)
        assert isinstance(policy, SectorSearchPolicy)
        assert policy.radius_m == 4000.0
        env.close()

    def test_unknown_name_lists_available(self):
        env = make_env()
        with pytest.raises(ValueError, match="Unknown baseline policy"):
            create_baseline("zamboni", env)
        env.close()


class TestExpandingSquare:
    def test_leg_lengths_follow_iamsar_progression(self):
        env = make_env()
        env.reset(seed=0)
        policy = ExpandingSquarePolicy(env, track_spacing_m=1000.0, margin_m=0.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        wps = policy._waypoints
        assert wps is not None and len(wps) >= 6
        start = np.array(env.unwrapped.platform.position[:2])
        pts = np.vstack([start, np.array(wps[:6])])
        legs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        # S, S, 2S, 2S, 3S, 3S (un-clipped near the domain centre)
        np.testing.assert_allclose(legs, [1000, 1000, 2000, 2000, 3000, 3000], rtol=1e-6)
        env.close()

    def test_turns_are_90_degrees(self):
        env = make_env()
        env.reset(seed=0)
        policy = ExpandingSquarePolicy(env, track_spacing_m=1000.0, margin_m=0.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        start = np.array(env.unwrapped.platform.position[:2])
        pts = np.vstack([start, np.array(policy._waypoints[:6])])
        vecs = np.diff(pts, axis=0)
        for a, b in zip(vecs[:-1], vecs[1:], strict=True):
            dot = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            assert abs(dot) < 1e-9  # successive legs perpendicular
        env.close()

    def test_default_spacing_couples_to_capture_radius(self):
        env = make_env()
        env.reset(seed=0)
        policy = ExpandingSquarePolicy(env)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        start = np.array(env.unwrapped.platform.position[:2])
        first_leg = np.linalg.norm(np.array(policy._waypoints[0]) - start)
        assert first_leg == pytest.approx(2.0 * 1500.0)  # 2 × min_range_m
        env.close()

    def test_waypoints_clipped_to_domain(self):
        env = make_env()
        env.reset(seed=0)
        policy = ExpandingSquarePolicy(env, track_spacing_m=8000.0, margin_m=1000.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        wps = np.array(policy._waypoints)
        assert wps[:, 0].min() >= 1000.0 - 1e-9
        assert wps[:, 0].max() <= 19000.0 + 1e-9
        assert wps[:, 1].min() >= 1000.0 - 1e-9
        assert wps[:, 1].max() <= 19000.0 + 1e-9
        env.close()


class TestSectorSearch:
    def test_rim_waypoints_at_radius_and_petals_cover_circle(self):
        env = make_env()
        env.reset(seed=0)
        policy = SectorSearchPolicy(env, radius_m=3000.0, margin_m=0.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        datum = np.array(env.unwrapped.platform.position[:2])
        first_pattern = policy._waypoints[:9]  # 3 petals × (rim, rim, datum)
        rim_bearings = []
        for j, wp in enumerate(first_pattern):
            d = np.linalg.norm(np.array(wp) - datum)
            if j % 3 == 2:
                assert d == pytest.approx(0.0, abs=1e-6)  # back through datum
            else:
                assert d == pytest.approx(3000.0, rel=1e-9)
                dx, dy = np.array(wp) - datum
                rim_bearings.append(math.degrees(math.atan2(dy, dx)) % 360.0)
        # Six rim points 60° apart cover the circle
        assert sorted(round(b) % 360 for b in rim_bearings) == [0, 60, 120, 180, 240, 300]
        env.close()

    def test_reorientation_between_patterns(self):
        env = make_env()
        env.reset(seed=0)
        policy = SectorSearchPolicy(env, radius_m=3000.0, reorient_deg=30.0, margin_m=0.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        datum = np.array(env.unwrapped.platform.position[:2])
        second_first_rim = np.array(policy._waypoints[9]) - datum
        bearing = math.degrees(math.atan2(second_first_rim[1], second_first_rim[0]))
        assert bearing % 360 == pytest.approx(30.0, abs=1e-6)
        env.close()


class TestArchimedeanSpiral:
    def test_radius_grows_and_coils_spaced_by_track_spacing(self):
        from marlin.baselines import SpiralPolicy

        env = make_env()
        env.reset(seed=0)
        policy = SpiralPolicy(env, track_spacing_m=2000.0, margin_m=0.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        datum = np.array(env.unwrapped.platform.position[:2])
        wps = np.array(policy._waypoints)
        radii = np.linalg.norm(wps - datum, axis=1)
        # Monotone expansion (up to clipping, which the centre avoids)
        head = radii[: len(radii) // 2]
        assert np.all(np.diff(head) > 0)
        # One full revolution increases the radius by one track spacing
        angles = np.unwrap(np.arctan2(wps[:, 1] - datum[1], wps[:, 0] - datum[0]))
        rev = np.searchsorted(angles, angles[0] + 2 * np.pi)
        assert rev < len(radii)
        assert radii[rev] - radii[0] == pytest.approx(2000.0, rel=0.05)
        env.close()

    def test_area_form_centres_on_domain(self):
        """centre_on_domain: first waypoint is the domain centre, then the
        spiral expands about it (the area-search form, Koopman 1980)."""
        from marlin.baselines import SpiralPolicy

        env = make_env()
        env.reset(seed=0)
        policy = SpiralPolicy(env, track_spacing_m=2000.0, margin_m=0.0, centre_on_domain=True)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        raw = env.unwrapped
        centre = np.array([0.5 * raw.ocean.x_size, 0.5 * raw.ocean.y_size])
        wps = np.array(policy._waypoints)
        assert np.allclose(wps[0], centre)
        radii = np.linalg.norm(wps[1:] - centre, axis=1)
        head = radii[: len(radii) // 2]
        assert np.all(np.diff(head) > 0)
        env.close()

    def test_deprecated_params_still_accepted(self):
        from marlin.baselines import SpiralPolicy

        env = make_env()
        policy = SpiralPolicy(env, turns_per_revolution=3.5, expansion_rate=2.0)
        assert policy.track_spacing_m is None  # pitch governed by spacing
        env.close()


class TestAreaLawnmower:
    def test_corner_start_covers_domain_within_half_spacing(self):
        from marlin.baselines import LawnmowerPolicy

        env = make_env()
        env.reset(seed=0)
        policy = LawnmowerPolicy(
            env, track_spacing_m=2000.0, margin_m=0.0, sweep_axis="y", corner_start=True
        )
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        wps = np.array(policy._waypoints)
        raw = env.unwrapped
        xmax, ymax = float(raw.ocean.x_size), float(raw.ocean.y_size)
        # First waypoint is a corner; lanes are half a spacing inside the boundary.
        assert wps[0, 0] in (0.0, xmax) and wps[0, 1] in (0.0, ymax)
        lanes = np.unique(wps[1:, 0])
        assert lanes[0] == pytest.approx(1000.0) and xmax - lanes[-1] <= 2000.0
        assert np.allclose(np.diff(lanes), 2000.0)
        env.close()

    def test_area_is_the_ocean_extent_not_the_configured_domain(self):
        """An ocean built from data takes its extent from the region, and the
        configured ``ocean.domain`` sizes can disagree with it (the ATL3 task
        carries 40 km against a 44 km box). The sweep must cover the ocean."""
        from marlin.baselines import LawnmowerPolicy

        env = make_env()
        env.reset(seed=0)
        raw = env.unwrapped
        xmax, ymax = float(raw.ocean.x_size), float(raw.ocean.y_size)
        raw.cfg.ocean.domain.x_km = 0.75 * xmax / 1000.0  # a stale configured size
        raw.cfg.ocean.domain.y_km = 0.75 * ymax / 1000.0
        policy = LawnmowerPolicy(
            env, track_spacing_m=2000.0, margin_m=0.0, sweep_axis="y", corner_start=True
        )
        policy.reset()
        policy.act(raw.obs_builder.observe(raw._state))
        wps = np.array(policy._waypoints)
        lanes = np.unique(wps[1:, 0])
        assert xmax - lanes[-1] <= 2000.0
        assert wps[:, 1].max() == pytest.approx(ymax)
        env.close()


class TestVolumetricActionSelection:
    """Doctrines steer with LEVEL actions in the 3-DoF set; the oracle steers in 3-D."""

    @staticmethod
    def _env_3dof():
        import copy

        cfg = copy.deepcopy(SMALL_ENV)
        cfg["platform"]["movement"] = {
            "type": "discrete",
            "degrees_of_freedom": 3,
            "n_directions": 16,
            "dive_angles_deg": [3.0, 6.0, 9.0],
        }
        return gym.make("Marlin-v3", config=cfg)

    def test_doctrine_holds_depth_in_3dof(self):
        from marlin.baselines import SpiralPolicy

        env = self._env_3dof()
        env.reset(seed=0)
        policy = SpiralPolicy(env, track_spacing_m=2000.0, margin_m=0.0)
        policy.reset()
        z0 = float(env.unwrapped.platform.position[2])
        obs, _ = env.reset(seed=0)
        policy.reset()
        for _ in range(40):
            obs, _, term, trunc, _ = env.step(policy.act(obs))
            if term or trunc:
                break
        assert float(env.unwrapped.platform.position[2]) == pytest.approx(z0, abs=1e-6)
        env.close()

    def test_oracle_closes_in_depth_in_3dof(self):
        from marlin.baselines import OraclePolicy

        env = self._env_3dof()
        obs, _ = env.reset(seed=0)
        raw = env.unwrapped
        # source deeper than the platform
        raw.source.position[2] = raw.platform.position[2] + 300.0
        policy = OraclePolicy(env)
        z0 = float(raw.platform.position[2])
        obs, _, _, _, _ = env.step(policy.act(obs))
        assert float(raw.platform.position[2]) > z0
        env.close()

    def _gradient_motion(self, three_d: bool) -> np.ndarray:
        """Motion chosen by SNR-gradient ascent when the SNR rises with depth only."""
        from marlin.baselines import GradientPolicy

        env = self._env_3dof()
        obs, _ = env.reset(seed=0)
        raw = env.unwrapped
        x0, y0, z0 = (float(v) for v in raw.platform.position)
        # Readings spread in x, y and z; SNR above threshold and growing with depth.
        raw.platform.info_history = [
            {"position": np.array([x0 + dx, y0 + dy, z0 + dz]), "snr": 20.0 + 0.05 * dz}
            for dx, dy, dz in [(0, 0, 0), (500, 0, 50), (0, 500, 100), (500, 500, 150), (250, 250, 200)]
        ]
        policy = GradientPolicy(env, seed=0, three_d=three_d)
        motion = np.asarray(raw.platform.movement.action_to_motion(policy.act(obs)), dtype=float)
        env.close()
        return motion

    def test_gradient_3d_dives_toward_higher_snr(self):
        assert self._gradient_motion(three_d=True)[2] > 0.0

    def test_gradient_horizontal_stays_level(self):
        assert self._gradient_motion(three_d=False)[2] == pytest.approx(0.0, abs=1e-9)

    def test_transit_holds_heading_and_depth(self):
        env = self._env_3dof()
        obs, _ = env.reset(seed=0)
        policy = create_baseline("transit", env)
        policy.reset()
        raw = env.unwrapped
        z0 = float(raw.platform.position[2])
        p0 = raw.platform.position[:2].copy()
        for _ in range(5):
            obs, _, term, trunc, _ = env.step(policy.act(obs))
            if term or trunc:
                break
        d = raw.platform.position[:2] - p0
        assert float(raw.platform.position[2]) == pytest.approx(z0, abs=1e-6)
        assert abs(math.atan2(d[1], d[0]) - policy._heading) < math.radians(12.0)
        env.close()


class TestBarrierPatrol:
    def test_shuttles_between_barrier_endpoints(self):
        env = make_env()
        env.reset(seed=0)
        policy = BarrierPatrolPolicy(env, axis="x", offset_frac=0.5, margin_m=2000.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        wps = np.array(policy._waypoints)
        # All waypoints on the mid-domain line, alternating ends
        np.testing.assert_allclose(wps[:, 1], 10000.0)
        xs = wps[:, 0]
        assert set(np.round(xs)) == {2000.0, 18000.0}
        assert all(xs[i] != xs[i + 1] for i in range(1, len(xs) - 1))
        env.close()

    def test_invalid_params_rejected(self):
        env = make_env()
        with pytest.raises(ValueError, match="axis"):
            BarrierPatrolPolicy(env, axis="diagonal")
        with pytest.raises(ValueError, match="offset_frac"):
            BarrierPatrolPolicy(env, offset_frac=1.5)
        env.close()


class TestGreedyPd:
    def test_reduces_to_oracle_under_spherical_spreading(self):
        """Under 20·log10(r) PL, P_d is monotone in range, so the myopic
        P_d maximiser must close range like the straight-line oracle."""
        env_a, env_b = make_env(), make_env()
        greedy, oracle = GreedyPdPolicy(env_a), OraclePolicy(env_b)
        pos_g, info_g = rollout(greedy, env_a, seed=5, n_steps=40)
        pos_o, info_o = rollout(oracle, env_b, seed=5, n_steps=40)
        # Same termination outcome and essentially the same path length
        assert info_g.get("reason") == info_o.get("reason") == "reached_source"
        assert len(pos_g) <= len(pos_o) + 2
        env_a.close()
        env_b.close()

    def test_range_monotonically_decreases(self):
        env = make_env()
        policy = GreedyPdPolicy(env)
        positions, _ = rollout(policy, env, seed=7, n_steps=30)
        src = np.array([15000.0, 15000.0])
        ranges = np.linalg.norm(positions - src, axis=1)
        assert np.all(np.diff(ranges) < 0)
        env.close()


class TestAllPatternsRunEndToEnd:
    @pytest.mark.parametrize(
        "name", ["expanding_square", "sector_search", "barrier_patrol", "greedy_pd"]
    )
    def test_policy_completes_episodes(self, name):
        env = make_env()
        policy = create_baseline(name, env)
        stats = evaluate_policy(policy, n_episodes=3, seed=11, verbose=False)
        assert 0.0 <= stats["success_rate"] <= 1.0
        assert stats["mean_length"] > 0
        env.close()

    def test_patterns_are_deterministic_given_seed(self):
        for name in ("expanding_square", "sector_search", "barrier_patrol"):
            env_a, env_b = make_env(), make_env()
            pos_a, _ = rollout(create_baseline(name, env_a), env_a, seed=13)
            pos_b, _ = rollout(create_baseline(name, env_b), env_b, seed=13)
            np.testing.assert_allclose(pos_a, pos_b, err_msg=name)
            env_a.close()
            env_b.close()
