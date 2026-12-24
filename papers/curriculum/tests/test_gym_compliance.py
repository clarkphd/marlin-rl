"""Gymnasium API compliance — what an RL practitioner checks first."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import marlin  # noqa: F401 — registers Marlin-v3

FAST_CONFIG = {
    "ocean": {"type": "idealised", "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 500.0}},
    "source": {"position_m": [8000.0, 8000.0, 250.0], "frequency_hz": 100.0},
    "platform": {"position_m": "random", "sensor": {"type": "threshold", "threshold_db": 10.0}},
    "propagation": {"model": "spherical", "mode": "full"},
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {
        "type": "flat",
        "components": {"snr": True, "history_steps": 2},
        "normalize": True,
    },
    "reward": {"components": [{"type": "terminal_bonus", "params": {"value": 1.0}}]},
    "termination": {"battery": True, "out_of_bounds": False, "min_range_m": 1000.0},
}


class TestGymnasiumCompliance:
    def test_env_checker_passes(self):
        """gymnasium.utils.env_checker.check_env — the standard first gate."""
        from gymnasium.utils.env_checker import check_env

        env = gym.make("Marlin-v3", config=FAST_CONFIG).unwrapped
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_same_seed_same_episode(self):
        """Seeded resets must reproduce randomised starts and rollouts."""
        env1 = gym.make("Marlin-v3", config=FAST_CONFIG)
        env2 = gym.make("Marlin-v3", config=FAST_CONFIG)
        obs1, _ = env1.reset(seed=123)
        obs2, _ = env2.reset(seed=123)
        np.testing.assert_allclose(obs1, obs2)
        for _ in range(5):
            a = env1.action_space.sample()
            o1, r1, t1, tr1, _ = env1.step(a)
            o2, r2, t2, tr2, _ = env2.step(a)
            np.testing.assert_allclose(o1, o2)
            assert r1 == r2 and t1 == t2 and tr1 == tr2
        env1.close()
        env2.close()

    def test_different_seed_different_start(self):
        env = gym.make("Marlin-v3", config=FAST_CONFIG)
        obs1, _ = env.reset(seed=1)
        obs2, _ = env.reset(seed=2)
        assert not np.allclose(obs1, obs2)
        env.close()

    def test_reward_components_logged_every_step(self):
        env = gym.make("Marlin-v3", config=FAST_CONFIG)
        env.reset(seed=0)
        _, reward, _, _, info = env.step(env.action_space.sample())
        assert "reward_components" in info
        assert reward == pytest.approx(sum(info["reward_components"].values()))
        env.close()
