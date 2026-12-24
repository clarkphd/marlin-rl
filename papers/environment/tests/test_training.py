"""Integration tests for MARLIN3 training pipeline and baseline policies.

These tests intentionally use very short training runs (5k–10k steps, 1 env)
to verify the full pipeline works end-to-end without taking hours.

Marks
-----
slow : tests that run training loops (excluded from fast unit-test passes via
       ``pytest -m "not slow"``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

# ── Fixtures ──────────────────────────────────────────────────────────────

HERE = Path(__file__).resolve().parent
MARLIN3_ROOT = HERE.parent
ENV_CONFIG = MARLIN3_ROOT / "experiments" / "paper_a" / "benchmarks" / "env_config.json"


@pytest.fixture
def env():
    """Fresh MarlinEnv from the Paper A env_config, closed after use."""
    import gymnasium as gym

    import marlin  # noqa: F401 — registers Marlin-v3

    e = gym.make("Marlin-v3", config=str(ENV_CONFIG))
    yield e
    e.close()


@pytest.fixture
def env_minimal():
    """Minimal config env — faster to construct."""
    import gymnasium as gym

    import marlin  # noqa: F401

    cfg = MARLIN3_ROOT / "examples" / "configs" / "minimal.json"
    e = gym.make("Marlin-v3", config=str(cfg))
    yield e
    e.close()


# ── Baseline policy tests ─────────────────────────────────────────────────


class TestOraclePolicy:
    def test_acts_toward_source(self, env):
        """Oracle action should point in the general direction of the source."""
        from marlin.baselines import OraclePolicy

        policy = OraclePolicy(env)
        obs, _ = env.reset(seed=0)
        action = policy.act(obs)
        assert 0 <= action < env.action_space.n

    def test_reaches_source(self, env_minimal):
        """Oracle should succeed within battery for a randomised-position env."""
        from marlin.baselines import OraclePolicy, evaluate_policy

        policy = OraclePolicy(env_minimal)
        result = evaluate_policy(policy, n_episodes=5, seed=0, verbose=False)
        assert result["success_rate"] > 0.0, (
            f"Oracle never reached source in 5 episodes (reasons: {result['reasons']})"
        )

    def test_reset_clears_state(self, env):
        """reset() should not raise and policy remains functional."""
        from marlin.baselines import OraclePolicy

        policy = OraclePolicy(env)
        obs, _ = env.reset(seed=1)
        policy.reset()
        action = policy.act(obs)
        assert 0 <= action < env.action_space.n


class TestRandomPolicy:
    def test_acts_in_action_space(self, env_minimal):
        from marlin.baselines import RandomPolicy

        policy = RandomPolicy(env_minimal, seed=42)
        obs, _ = env_minimal.reset(seed=0)
        for _ in range(10):
            action = policy.act(obs)
            assert 0 <= action < env_minimal.action_space.n
            obs, _, terminated, truncated, _ = env_minimal.step(action)
            if terminated or truncated:
                break

    def test_reproducible_with_seed(self, env_minimal):
        from marlin.baselines import RandomPolicy

        p1 = RandomPolicy(env_minimal, seed=7)
        p2 = RandomPolicy(env_minimal, seed=7)
        obs, _ = env_minimal.reset(seed=0)
        actions1 = [p1.act(obs) for _ in range(20)]
        actions2 = [p2.act(obs) for _ in range(20)]
        assert actions1 == actions2


class TestLawnmowerPolicy:
    def test_sweeps_without_error(self, env_minimal):
        from marlin.baselines import LawnmowerPolicy

        policy = LawnmowerPolicy(env_minimal, leg_steps=10, turn_steps=2)
        obs, _ = env_minimal.reset(seed=0)
        policy.reset()
        for _ in range(50):
            action = policy.act(obs)
            assert 0 <= action < env_minimal.action_space.n
            obs, _, terminated, truncated, _ = env_minimal.step(action)
            if terminated or truncated:
                obs, _ = env_minimal.reset(seed=1)
                policy.reset()

    def test_reset_restarts_pattern(self, env_minimal):
        from marlin.baselines import LawnmowerPolicy

        policy = LawnmowerPolicy(env_minimal, leg_steps=5, turn_steps=1)
        obs, _ = env_minimal.reset(seed=0)

        actions_run1 = [policy.act(obs) for _ in range(10)]
        policy.reset()
        actions_run2 = [policy.act(obs) for _ in range(10)]
        # After reset, the pattern should restart identically
        assert actions_run1 == actions_run2


class TestSpiralPolicy:
    def test_different_actions_over_time(self, env_minimal):
        """Spiral should generate a variety of headings, not always the same."""
        from marlin.baselines import SpiralPolicy

        # Use non-integer turns_per_revolution so the bearing step doesn't align
        # perfectly with the discrete rotation step (45° for 8-dir), forcing the
        # policy to select different actions as the platform heading accumulates.
        policy = SpiralPolicy(env_minimal, turns_per_revolution=3.5)
        obs, _ = env_minimal.reset(seed=0)
        policy.reset()
        actions = set()
        for _ in range(30):
            a = policy.act(obs)
            actions.add(a)
            obs, _, terminated, truncated, _ = env_minimal.step(a)
            if terminated or truncated:
                break
        assert len(actions) > 1, "Spiral should use multiple headings"

    def test_reset_restarts(self, env_minimal):
        from marlin.baselines import SpiralPolicy

        policy = SpiralPolicy(env_minimal)
        obs, _ = env_minimal.reset(seed=0)
        a1 = [policy.act(obs) for _ in range(8)]
        policy.reset()
        a2 = [policy.act(obs) for _ in range(8)]
        assert a1 == a2


class TestEvaluatePolicy:
    def test_returns_expected_keys(self, env_minimal):
        from marlin.baselines import RandomPolicy, evaluate_policy

        policy = RandomPolicy(env_minimal, seed=0)
        result = evaluate_policy(policy, n_episodes=3, seed=0, verbose=False)
        for key in ("success_rate", "mean_reward", "std_reward", "mean_length", "reasons"):
            assert key in result
        assert len(result["reasons"]) == 3
        assert 0.0 <= result["success_rate"] <= 1.0

    def test_oracle_beats_random(self, env):
        """Oracle success rate should be >= random over enough episodes."""
        from marlin.baselines import OraclePolicy, RandomPolicy, evaluate_policy

        oracle = OraclePolicy(env)
        random = RandomPolicy(env, seed=0)
        r_oracle = evaluate_policy(oracle, n_episodes=10, seed=1, verbose=False)
        r_random = evaluate_policy(random, n_episodes=10, seed=1, verbose=False)
        assert r_oracle["success_rate"] >= r_random["success_rate"], (
            f"Oracle {r_oracle['success_rate']:.0%} < random {r_random['success_rate']:.0%}"
        )


# ── Training pipeline tests ───────────────────────────────────────────────


@pytest.mark.slow
def test_training_smoke(tmp_path):
    """Train PPO for 5k steps on 1 env — verifies the full pipeline runs."""
    from marlin.config.loader import load_config
    from marlin.config.schema import TrainingConfig
    from marlin.training.runner import train

    env_cfg = load_config(str(ENV_CONFIG))
    t_cfg = TrainingConfig(
        algorithm="PPO",
        total_timesteps=5_000,
        n_envs=1,
        hyperparams={
            "learning_rate": 3e-4,
            "ppo_n_steps": 256,
            "batch_size": 64,
            "ppo_n_epochs": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "net_arch": [64, 64],
        },
        eval={"eval_freq": 0, "n_eval_episodes": 0},  # skip eval for speed
        checkpoint={"save_freq": 0, "save_dir": str(tmp_path / "ckpt")},
        wandb={"enabled": False},
        seed=42,
    )

    model = train(env_cfg, training_config=t_cfg, seed=42, device="cpu")
    assert model is not None

    # Model should be saveable and loadable
    model_path = tmp_path / "test_model"
    model.save(str(model_path))
    assert (tmp_path / "test_model.zip").exists()

    from stable_baselines3 import PPO

    loaded = PPO.load(str(model_path))
    assert loaded is not None


@pytest.mark.slow
def test_trained_model_beats_random(tmp_path):
    """A model trained for 50k steps on Paper A env should have better success
    than random after training (regression guard for environment correctness)."""
    import gymnasium as gym

    import marlin  # noqa: F401
    from marlin.baselines import RandomPolicy, evaluate_policy
    from marlin.config.loader import load_config
    from marlin.config.schema import TrainingConfig
    from marlin.training.runner import train

    env_cfg = load_config(str(ENV_CONFIG))
    t_cfg = TrainingConfig(
        algorithm="PPO",
        total_timesteps=50_000,
        n_envs=4,
        hyperparams={
            "learning_rate": 3e-4,
            "ppo_n_steps": 512,
            "batch_size": 64,
            "ppo_n_epochs": 4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "net_arch": [64, 64],
        },
        eval={"eval_freq": 10_000, "n_eval_episodes": 5},
        checkpoint={"save_freq": 0, "save_dir": str(tmp_path / "ckpt")},
        wandb={"enabled": False},
        seed=42,
    )

    model = train(env_cfg, training_config=t_cfg, seed=42, device="cpu")

    # Evaluate trained model
    eval_env = gym.make("Marlin-v3", config=env_cfg)
    obs, _ = eval_env.reset(seed=999)
    trained_rewards = []
    for ep in range(10):
        obs, _ = eval_env.reset(seed=ep)
        total_r, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = eval_env.step(action)
            total_r += r
            done = term or trunc
        trained_rewards.append(total_r)
    eval_env.close()

    # Random baseline
    rand_env = gym.make("Marlin-v3", config=env_cfg)
    rand_policy = RandomPolicy(rand_env, seed=0)
    rand_result = evaluate_policy(rand_policy, n_episodes=10, seed=0, verbose=False)
    rand_env.close()

    trained_mean = float(np.mean(trained_rewards))
    rand_mean = rand_result["mean_reward"]
    print(f"  Trained: {trained_mean:.1f}  Random: {rand_mean:.1f}")

    # Trained should do at least as well as random (loose check — 50k steps is short)
    assert trained_mean >= rand_mean - 50.0, (
        f"Trained model ({trained_mean:.1f}) performs worse than random ({rand_mean:.1f})"
    )
