#!/usr/bin/env python
"""Minimal Stable-Baselines3 training example — no acoustics knowledge needed.

A shrunk search task in the spirit of the Paper A experiment (which is
``experiments/paper_b/run_experiments.py -e atl3_cached_direct``: a 44 km
ATL3 box, the Range-independent setting at 15 Hz, a 120 h battery and
2e8 steps per seed). Here: sparse +1 on entering the arrival radius,
nothing otherwise, boundary contact held rather than terminated, and a
20 km domain so that PPO visibly learns within a few minutes on a laptop
CPU.

Usage
-----
    python examples/train_sb3_minimal.py                  # ~200k steps, a few minutes
    python examples/train_sb3_minimal.py --timesteps 50000

For the paper's ten-seed protocol see experiments/paper_b/run_experiments.py
and docs/papers/paper-a.md.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

ENV_CONFIG = {
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0},
        "sound_speed": {"type": "constant", "value": 1500.0},
        "bathymetry": {"type": "flat", "depth_m": 500.0},
        "sediment": {
            "type": "uniform",
            "uniform": {"density": 1.5, "ssr": 0.98, "attenuation": 0.5},
        },
    },
    "source": {
        "type": "stationary",
        "position_m": [15000.0, 15000.0, 250.0],
        "frequency_hz": 100.0,
        "source_level_db": 190.0,
    },
    "platform": {
        "position_m": "random",  # re-sampled every episode (≥ 5 km from source)
        "velocity_ms": 1.0,
        "battery_hours": 24.0,
        "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 16},
        "sensor": {"type": "threshold", "threshold_db": 10.0},
    },
    "propagation": {"model": "spherical", "mode": "full"},
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {
        "type": "flat",
        "components": {
            "platform_location": True,
            "platform_orientation": True,
            "platform_velocity": True,
            "snr": True,
            "history_steps": 2,
            "ocean_bounds": True,
        },
        "normalize": True,
    },
    # Sparse terminal reward, exactly as in the paper's smoke test:
    # +1 on capture, 0 otherwise; γ < 1 implicitly prefers faster capture.
    "reward": {
        "components": [
            {"type": "terminal_bonus", "params": {"value": 1.0}},
        ]
    },
    "termination": {"battery": True, "out_of_bounds": False, "min_range_m": 3000.0},
    "time_step_s": 500.0,
}


def make_env(seed: int):
    import gymnasium as gym

    import marlin  # noqa: F401 — registers Marlin-v3

    def _thunk():
        env = gym.make("Marlin-v3", config=ENV_CONFIG)
        env.reset(seed=seed)
        return env

    return _thunk


def evaluate(model, n_episodes: int = 50, seed: int = 1000) -> tuple[float, float]:
    """Deterministic success rate + mean return over fresh episodes."""
    import gymnasium as gym

    import marlin  # noqa: F401

    env = gym.make("Marlin-v3", config=ENV_CONFIG)
    successes, returns = 0, []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, ep_return = False, 0.0
        while not done:
            action = (
                env.action_space.sample()
                if model is None
                else model.predict(obs, deterministic=True)[0]
            )
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += float(reward)
            done = terminated or truncated
        successes += bool(info.get("reached_source", False))
        returns.append(ep_return)
    env.close()
    return successes / n_episodes, float(np.mean(returns))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes", type=int, default=50)
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    print("Evaluating random policy ...")
    rand_success, rand_return = evaluate(None, args.eval_episodes)
    print(f"  random: success {rand_success:.0%}, mean return {rand_return:.2f}")

    vec_env = DummyVecEnv([make_env(args.seed + i) for i in range(args.n_envs)])
    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=args.seed,
        learning_rate=3e-4,
        gamma=0.995,  # paper Table I: discounting does the time-shaping
        n_steps=512,
        batch_size=128,
        policy_kwargs={"net_arch": [128, 128]},
        verbose=1,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    dt = time.perf_counter() - t0
    print(f"Trained {args.timesteps} steps in {dt:.0f} s "
          f"({args.timesteps / dt:.0f} steps/s incl. PPO updates)")

    print("Evaluating trained policy ...")
    success, mean_return = evaluate(model, args.eval_episodes)
    print(f"  trained: success {success:.0%}, mean return {mean_return:.2f}")
    print(f"  (random baseline was {rand_success:.0%})")

    model.save("ppo_marlin_minimal")
    print("Saved → ppo_marlin_minimal.zip")


if __name__ == "__main__":
    main()
