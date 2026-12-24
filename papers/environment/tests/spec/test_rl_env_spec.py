"""Conformance tests for openspec/specs/reinforcement-learning/spec.md."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import marlin  # noqa: F401 — registers Marlin-v3

TESTS_DIR = Path(__file__).resolve().parents[1]

FAST = {
    "ocean": {"type": "idealised", "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0}},
    "source": {
        "position_m": [15000.0, 15000.0, 250.0],
        "frequency_hz": 100.0,
        "source_level_db": 190.0,
    },
    "platform": {
        "position_m": "random",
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


def fast_env(**overrides):
    cfg = {**FAST}
    for key, value in overrides.items():
        cfg[key] = value
    return gym.make("Marlin-v3", config=cfg)


class TestGymnasiumCompliance:
    """Requirement: Gymnasium API compliance (canonical test:
    tests/test_gym_compliance.py runs the full env_checker)."""

    def test_canonical_checker_test_exists(self):
        canonical = TESTS_DIR / "test_gym_compliance.py"
        assert canonical.exists() and "check_env" in canonical.read_text()

    def test_step_returns_five_tuple(self):
        env = fast_env()
        env.reset(seed=0)
        out = env.step(env.action_space.sample())
        assert len(out) == 5
        obs, reward, terminated, truncated, info = out
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert isinstance(info, dict)
        env.close()


class TestSeededDeterminism:
    """Requirement: Seeded determinism"""

    def test_same_seed_same_episode_with_stochastic_components(self):
        # Stochastic noise AND stochastic sensor: this is the configuration
        # that exposed the rebound-RNG bug (reset(seed) used to rebind the
        # master generator, orphaning component references).
        noisy = {
            "model": "gaussian",
            "level_db": 90.0,
            "std_db": 3.0,
            "temporal_correlation": 0.5,
        }
        sensor_platform = {
            **FAST["platform"],
            "sensor": {"type": "sigmoid", "threshold_db": 10.0, "stochastic": True},
        }
        env1 = fast_env(noise=noisy, platform=sensor_platform)
        env2 = fast_env(noise=noisy, platform=sensor_platform)
        obs1, i1 = env1.reset(seed=123)
        obs2, i2 = env2.reset(seed=123)
        np.testing.assert_allclose(obs1, obs2)
        assert i1["noise_level_db"] == i2["noise_level_db"]
        for _ in range(5):
            a = env1.action_space.sample()
            o1, r1, t1, tr1, info1 = env1.step(a)
            o2, r2, t2, tr2, info2 = env2.step(a)
            np.testing.assert_allclose(o1, o2)
            assert r1 == r2 and t1 == t2 and tr1 == tr2
            assert info1["noise_level_db"] == info2["noise_level_db"]
        env1.close()
        env2.close()

    def test_different_seed_different_start(self):
        env = fast_env()
        obs1, _ = env.reset(seed=1)
        obs2, _ = env.reset(seed=2)
        assert not np.allclose(obs1, obs2)
        env.close()


class TestNormalisedObservations:
    """Requirement: Normalised observations stay in bounds"""

    def test_full_episode_never_leaves_unit_box(self):
        platform = {**FAST["platform"], "battery_hours": 2.0}  # ≤15 steps
        env = fast_env(platform=platform)
        obs, _ = env.reset(seed=3)
        assert obs.min() >= 0.0 and obs.max() <= 1.0
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            assert obs.min() >= -1e-6 and obs.max() <= 1.0 + 1e-6
            done = term or trunc
        env.close()


class TestStructuredRewardBreakdown:
    """Requirement: Structured reward breakdown"""

    def test_breakdown_sums_to_reward(self):
        env = fast_env()
        env.reset(seed=0)
        for _ in range(5):
            _, reward, term, trunc, info = env.step(env.action_space.sample())
            assert "reward_components" in info
            assert reward == pytest.approx(sum(info["reward_components"].values()))
            if term or trunc:
                break
        env.close()


class TestStepInformationChannel:
    """Requirement: Step information channel"""

    def test_info_keys_present_from_reset_onward(self):
        env = fast_env()
        _, info = env.reset(seed=0)
        for key in ("snr", "detected", "range_to_source", "noise_level_db", "noise_components_db"):
            assert key in info, key
        _, _, _, _, step_info = env.step(env.action_space.sample())
        assert "reason" in step_info and "snr" in step_info
        env.close()

    def test_capture_reports_oracle_efficiency(self):
        from marlin.baselines import OraclePolicy

        platform = {**FAST["platform"], "position_m": [5000.0, 5000.0, 100.0]}
        env = fast_env(platform=platform)
        policy = OraclePolicy(env)
        obs, _ = env.reset(seed=0)
        info: dict = {}
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy.act(obs))
            done = term or trunc
        assert info["reason"] == "reached_source"
        assert 0.0 < info["oracle_efficiency"] <= 1.0
        assert int(info["oracle_steps"]) <= int(info["agent_steps"]) + 1
        env.close()


class TestBatteryBoundsEpisode:
    """Requirement: Battery bounds episode length"""

    def test_short_battery_caps_episode_exactly(self):
        platform = {
            **FAST["platform"],
            "battery_hours": 1.0,
            "position_m": [1000.0, 1000.0, 100.0],
        }
        termination = {**FAST["termination"], "min_range_m": 1.0}
        env = fast_env(platform=platform, termination=termination)
        env.reset(seed=0)
        steps = 0
        info: dict = {}
        done = False
        while not done:
            _, _, term, trunc, info = env.step(0)
            steps += 1
            done = term or trunc
            assert steps <= 8, "episode exceeded the battery-implied cap"
        assert steps == 8  # ceil(1 h · 3600 / 500 s)
        assert info["reason"] == "battery_exhausted"
        env.close()


class TestBoundaryClamp:
    """Requirement: Non-terminating boundary clamp"""

    def test_driving_at_a_wall_stays_in_domain(self):
        platform = {**FAST["platform"], "position_m": [1000.0, 10000.0, 100.0]}
        env = fast_env(platform=platform)
        env.reset(seed=0)
        env.step(8)  # rotate π: face −x
        for _ in range(10):
            _, _, term, trunc, info = env.step(0)  # keep heading west
            x = env.unwrapped.platform.position[0]
            assert x >= 0.0
            assert not (term or trunc), info.get("reason")
        env.close()

    def test_climbing_at_the_surface_without_depth_termination(self):
        platform = {
            **FAST["platform"],
            "position_m": [10000.0, 10000.0, 50.0],
            "movement": {
                "type": "discrete",
                "degrees_of_freedom": 3,
                "n_directions": 8,
                "dive_angles_deg": [-9.0, 0.0, 9.0],
            },
        }
        env = fast_env(platform=platform)
        env.reset(seed=0)
        # Find the steepest-climb action (most negative dz).
        movement = env.unwrapped.platform.movement
        climb = min(
            range(env.action_space.n),
            key=lambda a: movement.action_to_motion(a)[2],
        )
        for _ in range(20):
            _, _, term, trunc, info = env.step(climb)
            z = env.unwrapped.platform.position[2]
            assert z >= 0.0
            assert not (term or trunc), info.get("reason")
        env.close()


class TestConstantDepthStartRandomisation:
    """Requirement: Constant-depth start randomisation"""

    @staticmethod
    def _starts(source_depth, platform_depth, seeds=(0, 1, 2, 3)):
        source = {**FAST["source"], "position_m": "random", "random_depth_m": source_depth}
        platform = {**FAST["platform"], "position_m": "random", "random_depth_m": platform_depth}
        env = fast_env(source=source, platform=platform)
        out = []
        for seed in seeds:
            env.reset(seed=seed)
            u = env.unwrapped
            out.append((u.source.position.copy(), u.platform.position.copy()))
        env.close()
        return out

    def test_random_horizontal_start_at_a_pinned_depth(self):
        starts = self._starts(250.0, 60.0)
        for src, plat in starts:
            assert src[2] == pytest.approx(250.0)
            assert plat[2] == pytest.approx(60.0)
        src_xy = {tuple(np.round(s[:2], 1)) for s, _ in starts}
        plat_xy = {tuple(np.round(p[:2], 1)) for _, p in starts}
        assert len(src_xy) > 1 and len(plat_xy) > 1

    def test_pinned_depths_in_water_too_shallow_for_them(self):
        source = {**FAST["source"], "position_m": "random", "random_depth_m": 500.0}
        platform = {**FAST["platform"], "position_m": "random", "random_depth_m": 100.0}
        ocean = {**FAST["ocean"], "bathymetry": {"type": "flat", "depth_m": 120.0}}
        env = fast_env(source=source, platform=platform, ocean=ocean)
        for seed in (0, 1, 2):
            env.reset(seed=seed)
            u = env.unwrapped
            assert u.source.position[2] == pytest.approx(60.0)
            assert u.platform.position[2] == pytest.approx(30.0)
        env.close()

    def test_unpinned_depth_still_varies(self):
        starts = self._starts(None, None, seeds=tuple(range(8)))
        assert len({round(float(s[2]), 3) for s, _ in starts}) > 1
        assert len({round(float(p[2]), 3) for _, p in starts}) > 1


class TestNoiseModelLifecycle:
    """Requirement: Noise model lifecycle"""

    def test_temporally_correlated_noise_restarts_each_episode(self):
        noisy = {"model": "gaussian", "level_db": 80.0, "std_db": 2.0, "temporal_correlation": 0.9}
        env = fast_env(noise=noisy)
        _, i1 = env.reset(seed=11)
        env.step(env.action_space.sample())
        _, i2 = env.reset(seed=11)
        assert i1["noise_level_db"] == i2["noise_level_db"]
        env.close()


class TestEnvironmentalObservationComponents:
    """Requirement: Environmental observation components describe the local seabed and the conditioning profile"""  # noqa: E501 — the traceability test needs the requirement title on one line

    @staticmethod
    def _pool(path, offset: float = 0.0):
        rng = np.random.default_rng(3)
        depths = np.arange(0.0, 600.0 + 5.0, 10.0)
        base = 1500.0 + offset + 0.016 * depths - 20.0 * np.exp(-depths / 100.0)
        profiles = base[None, :] + rng.normal(0.0, 3.0, (12, 1)) * np.exp(-depths / 60.0)[None, :]
        np.savez(path, depths=depths, profiles=profiles, median=np.median(profiles, axis=0))
        return str(path)

    def test_seabed_section_starts_beneath_the_platform_and_follows_the_heading(self):
        ocean = {
            "type": "idealised",
            "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0},
            "bathymetry": {"type": "slope", "depth_m": 300.0, "gradient": {"x": 0.01, "y": 0.0}},
        }
        obs_cfg = {
            **FAST["observation"],
            "components": {**FAST["observation"]["components"], "bathymetry": True},
        }
        env = fast_env(ocean=ocean, observation=obs_cfg)
        env.reset(seed=0)
        u = env.unwrapped
        section = u._seabed_section()
        assert section is not None and section.size == u.SEABED_SECTION_SAMPLES
        x, y = float(u.platform.position[0]), float(u.platform.position[1])
        assert section[0] == pytest.approx(u.ocean.get_bathymetry_at(x, y), rel=1e-6)
        d = np.diff(section)
        assert np.ptp(section) > 1.0
        assert np.all(d >= -1e-6) or np.all(d <= 1e-6)
        obs, _ = env.reset(seed=1)
        assert obs.shape[0] == env.observation_space.shape[0]
        env.close()

    def test_profile_observed_is_the_conditioning_profile(self, tmp_path):
        pool = self._pool(tmp_path / "pool.npz")
        ocean = {
            "type": "mismatch",
            "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
            "gebco_path": None,
            "bathymetry": {"type": "flat", "depth_m": 500.0},
            "resolution": {"horizontal_m": 2000.0},
            "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0},
        }
        obs_cfg = {
            **FAST["observation"],
            "components": {**FAST["observation"]["components"], "sound_speed_profile": True},
        }
        env = fast_env(ocean=ocean, observation=obs_cfg)
        u = env.unwrapped
        median = np.load(pool)["median"]
        trues = []
        for seed in (0, 1, 2, 3):
            env.reset(seed=seed)
            assert np.allclose(u._conditioning_profile(), median)
            trues.append(u.ocean._range_independent_profile.copy())
        assert any(not np.allclose(trues[0], t) for t in trues[1:])
        env.close()


class TestEnvironmentalDeviationEncoding:
    """Requirement: Environmental observation components describe the local seabed and the conditioning profile
    (the deviation encoding)."""  # noqa: E501 — the traceability test needs the requirement title on one line

    _OBS = {
        **FAST["observation"],
        "components": {
            **FAST["observation"]["components"],
            "bathymetry": True,
            "sound_speed_profile": True,
        },
        "environment_encoding": "deviation",
    }

    @staticmethod
    def _builder(env):
        return next(v for v in vars(env.unwrapped).values() if hasattr(v, "_env_slices"))

    def test_reference_ocean_observes_zero_environmental_components(self):
        ocean = {
            "type": "idealised",
            "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 4000.0},
            "sound_speed": {"type": "munk", "value": 1500.0},
            "bathymetry": {"type": "flat", "depth_m": 3900.0},
        }
        env = fast_env(ocean=ocean, observation=self._OBS)
        obs, _ = env.reset(seed=0)
        slices = self._builder(env)._env_slices()
        assert len(slices) == 2 and all(b - a == 16 for a, b in slices)
        low = env.observation_space.low
        other = np.ones(obs.size, dtype=bool)
        for a, b in slices:
            assert np.all(np.abs(obs[a:b]) < 1e-6)
            assert np.all(low[a:b] == -1.0)
            other[a:b] = False
        assert np.all(low[other] == 0.0)
        for _ in range(5):
            obs, *_ = env.step(env.action_space.sample())
            for a, b in slices:
                assert np.all(np.abs(obs[a:b]) < 1e-6)
        env.close()

    def test_shelf_seabed_observes_positive_shoaling(self):
        ocean = {
            "type": "idealised",
            "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0},
            "sound_speed": {"type": "munk", "value": 1500.0},
            "bathymetry": {"type": "slope", "depth_m": 300.0, "gradient": {"x": 0.01, "y": 0.0}},
        }
        env = fast_env(ocean=ocean, observation=self._OBS)
        obs, _ = env.reset(seed=0)
        (a, b), (c, d) = self._builder(env)._env_slices()
        section = env.unwrapped._seabed_section()
        assert np.allclose(obs[a:b], np.clip((3900.0 - section) / 4000.0, -1.0, 1.0), atol=1e-5)
        assert np.all(obs[a:b] > 0.8)
        # the Munk profile is the reference whatever the domain depth
        assert np.all(np.abs(obs[c:d]) < 1e-6)
        assert env.observation_space.contains(obs)
        env.close()

    def test_real_profile_observes_bounded_nonzero_deviations(self, tmp_path):
        pool = TestEnvironmentalObservationComponents._pool(tmp_path / "pool.npz")
        ocean = {
            "type": "mismatch",
            "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
            "gebco_path": None,
            "bathymetry": {"type": "flat", "depth_m": 500.0},
            "resolution": {"horizontal_m": 2000.0},
            "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0},
        }
        env = fast_env(ocean=ocean, observation=self._OBS)
        obs, _ = env.reset(seed=0)
        (a, b), (c, d) = self._builder(env)._env_slices()
        assert (
            np.all(obs[c:d] >= -1.0)
            and np.all(obs[c:d] <= 1.0)
            and np.any(np.abs(obs[c:d]) > 1e-3)
        )
        assert env.observation_space.contains(obs)
        env.close()


class TestEnvironmentalLogEncoding:
    """Requirement: Environmental observation components describe the local seabed and the conditioning profile
    (the deviation_log encoding stays resolved on the shelf)."""  # noqa: E501 — the traceability test needs the requirement title on one line

    _OBS = {
        **FAST["observation"],
        "components": {
            **FAST["observation"]["components"],
            "bathymetry": True,
            "sound_speed_profile": True,
        },
        "environment_encoding": "deviation_log",
        "sound_speed_deviation_scale_m_s": 100.0,
        "sound_speed_knee_m_s": 5.0,
        "depth_min_m": 10.0,
    }

    def test_reference_ocean_is_zero_and_shelf_depths_stay_apart(self):
        ocean = {
            "type": "idealised",
            "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 4000.0},
            "sound_speed": {"type": "munk", "value": 1500.0},
            "bathymetry": {"type": "flat", "depth_m": 3900.0},
        }
        env = fast_env(ocean=ocean, observation=self._OBS)
        obs, _ = env.reset(seed=0)
        slices = next(
            v for v in vars(env.unwrapped).values() if hasattr(v, "_env_slices")
        )._env_slices()
        for a, b in slices:
            assert np.all(np.abs(obs[a:b]) < 1e-6)
        env.close()
        from marlin.observation.components import extract_bathymetry, extract_ssp_profile

        shelf = extract_bathymetry(np.full(16, 130.0), encoding="deviation_log")
        shallow = extract_bathymetry(np.full(16, 50.0), encoding="deviation_log")
        assert np.all(shelf < 1.0) and np.all(shallow < 1.0) and np.all(shallow - shelf > 0.1)
        assert extract_bathymetry(np.full(16, 3900.0), encoding="deviation_log")[
            0
        ] == pytest.approx(0.0, abs=1e-6)
        depths = np.linspace(0.0, 600.0, 61)
        from marlin.ocean.sound_speed import munk_ssp

        cold = munk_ssp(depths) - 60.0  # a shelf profile 60 m/s below the Munk reference
        small = munk_ssp(depths) + 4.0  # a deep-site deviation of the ensemble spread
        enc_cold = extract_ssp_profile(
            cold, depths=depths, encoding="deviation_log", scale_m_s=100.0, knee_m_s=5.0
        )
        enc_small = extract_ssp_profile(
            small, depths=depths, encoding="deviation_log", scale_m_s=100.0, knee_m_s=5.0
        )
        assert np.all(enc_cold > -1.0) and np.all(enc_cold < -0.7)
        assert np.all(enc_small > 0.15) and np.all(enc_small < 0.25)
