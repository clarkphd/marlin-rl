"""Conformance tests for openspec/specs/policy-assessment/spec.md."""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import pytest

import marlin  # noqa: F401
from marlin.baselines import OraclePolicy, create_baseline, evaluate_policy

TESTS_DIR = Path(__file__).resolve().parents[1]
PAPER_A = TESTS_DIR.parent / "experiments" / "paper_a"

SMALL = {
    "ocean": {"type": "idealised", "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0}},
    "source": {"position_m": [15000.0, 15000.0, 250.0], "frequency_hz": 100.0,
               "source_level_db": 190.0},
    "platform": {
        "position_m": [5000.0, 5000.0, 100.0],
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

BUILTIN_POLICIES = (
    "oracle", "greedy_pd", "random", "lawnmower", "spiral",
    "expanding_square", "sector_search", "barrier_patrol",
    "gradient", "lawnmower_gradient",
)


class TestBaselinePolicyRegistry:
    """Requirement: Baseline policy registry"""

    def test_doctrine_patterns_resolve_by_name(self):
        env = gym.make("Marlin-v3", config=SMALL)
        for name in BUILTIN_POLICIES:
            policy = create_baseline(name, env)
            assert hasattr(policy, "act"), name
        with pytest.raises(ValueError, match="Unknown baseline policy"):
            create_baseline("zigzag_disco", env)
        env.close()


class TestDoctrinePatternGeometry:
    """Requirement: Doctrine pattern geometry (canonical tests:
    tests/test_baseline_policies.py)."""

    def test_canonical_geometry_tests_exist(self):
        canonical = TESTS_DIR / "test_baseline_policies.py"
        text = canonical.read_text()
        for marker in (
            "test_leg_lengths_follow_iamsar_progression",
            "test_rim_waypoints_at_radius_and_petals_cover_circle",
            "test_radius_grows_and_coils_spaced_by_track_spacing",
            "test_shuttles_between_barrier_endpoints",
            "test_patterns_are_deterministic_given_seed",
        ):
            assert marker in text, marker

    def test_expanding_square_first_legs_progression(self):
        import numpy as np

        env = gym.make("Marlin-v3", config=SMALL)
        env.reset(seed=0)
        policy = create_baseline("expanding_square", env,
                                 track_spacing_m=1000.0, margin_m=0.0)
        policy.reset()
        policy.act(env.unwrapped.obs_builder.observe(env.unwrapped._state))
        start = np.array(env.unwrapped.platform.position[:2])
        pts = np.vstack([start, np.array(policy._waypoints[:6])])
        legs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        np.testing.assert_allclose(legs, [1000, 1000, 2000, 2000, 3000, 3000],
                                   rtol=1e-6)
        env.close()


class TestPrivilegedReferences:
    """Requirement: Privileged references bound the task"""

    def test_greedy_pd_equals_oracle_under_spherical(self):
        lengths = {}
        for name in ("oracle", "greedy_pd"):
            env = gym.make("Marlin-v3", config=SMALL)
            policy = create_baseline(name, env)
            obs, _ = env.reset(seed=9)
            policy.reset()
            steps, done, info = 0, False, {}
            while not done:
                obs, _, term, trunc, info = env.step(policy.act(obs))
                steps += 1
                done = term or trunc
            assert info["reason"] == "reached_source", name
            lengths[name] = steps
            env.close()
        assert abs(lengths["oracle"] - lengths["greedy_pd"]) <= 2


class TestEvaluationProtocol:
    """Requirement: Evaluation protocol"""

    def test_success_counted_by_termination_reason(self):
        env = gym.make("Marlin-v3", config=SMALL)
        stats = evaluate_policy(OraclePolicy(env), n_episodes=3, seed=7,
                                verbose=False)
        for key in ("success_rate", "mean_reward", "std_reward",
                    "mean_length", "std_length", "reasons"):
            assert key in stats, key
        assert stats["success_rate"] == 1.0
        assert all(r == "reached_source" for r in stats["reasons"])
        env.close()


class TestPublishedCheckpointIntegrity:
    """Requirement: Published checkpoint integrity (canonical tests:
    tests/test_published_models.py)."""

    def test_canonical_integrity_tests_exist(self):
        canonical = TESTS_DIR / "test_published_models.py"
        text = canonical.read_text()
        assert "observation_space" in text and "sha256" in text.lower()

