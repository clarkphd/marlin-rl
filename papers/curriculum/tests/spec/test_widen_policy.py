"""Conformance test for marlin.training.widen (Paper C revised programme, 3 Nov 2026; test added 4 Nov)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


class TestWiden:
    """Requirement: A 51-input policy can be widened to the 143-value observation without changing its outputs"""

    def test_new_slots_do_not_change_the_policy(self):
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env

        from marlin.observation.vector_obs import FlatObservation
        from marlin.training.widen import _load_obs_config, column_map, widen_model

        src_cfg = _load_obs_config(REPO / "experiments/paper_b/env_config_atl3.json")
        tgt_cfg = _load_obs_config(REPO / "experiments/paper_b/env_config_prog_v2.json")
        cols, n_src, n_tgt = column_map(src_cfg, tgt_cfg)
        assert (n_src, n_tgt) == (51, 143)
        src_space = FlatObservation(src_cfg).build_space()
        tgt_space = FlatObservation(tgt_cfg).build_space()

        class Dummy(gym.Env):
            observation_space = src_space
            action_space = gym.spaces.Discrete(112)

            def reset(self, seed=None, options=None):
                return self.observation_space.sample(), {}

            def step(self, a):
                return self.observation_space.sample(), 0.0, True, False, {}

        model = PPO("MlpPolicy", make_vec_env(Dummy, n_envs=1), n_steps=64, batch_size=64, seed=0, device="cpu",
                    policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.Tanh))
        rng = np.random.default_rng(1)
        x51 = rng.uniform(0.0, 1.0, (32, 51)).astype(np.float32)
        x143 = rng.uniform(-1.0, 1.0, (32, 143)).astype(np.float32)  # arbitrary values in the new slots
        x143[:, cols] = x51
        with torch.no_grad():
            o51 = torch.as_tensor(x51)
            d0 = model.policy.get_distribution(o51).distribution.logits.numpy()
            v0 = model.policy.predict_values(o51).numpy()
            a0, _ = model.predict(x51, deterministic=True)
        widen_model(model, tgt_space, cols)
        with torch.no_grad():
            o143 = torch.as_tensor(x143)
            d1 = model.policy.get_distribution(o143).distribution.logits.numpy()
            v1 = model.policy.predict_values(o143).numpy()
            a1, _ = model.predict(x143, deterministic=True)
        np.testing.assert_array_equal(a0, a1)
        np.testing.assert_allclose(d0, d1, rtol=0, atol=1e-5)
        np.testing.assert_allclose(v0, v1, rtol=0, atol=1e-5)
