#!/usr/bin/env python
"""Minimal Stable-Baselines3 training example — no acoustics knowledge needed.

A shrunk search task in the spirit of the Paper A experiment (which is
``python -m experiments.paper_a train atl3_cached_direct``: a 44 km
ATL3 box, the Range-independent setting at 15 Hz, a 120 h battery and
2e8 steps per seed). Here: sparse +1 on entering the arrival radius,
nothing otherwise, boundary contact held rather than terminated, and a
20 km domain so that PPO visibly learns within a few minutes on a laptop
CPU.

Usage
-----
    python examples/train_sb3_minimal.py                  # ~200k steps, a few minutes
    python examples/train_sb3_minimal.py --timesteps 50000

The command line does the same from the two configuration files, with
evaluations and checkpoints along the way:

    marlin run examples/configs/search_task.json -t examples/configs/training_ppo.json

For the paper's ten-seed protocol see experiments/paper_a/README.md.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

# The task: sparse +1 on capture and nothing otherwise, so the discount factor
# alone favours a faster capture. The same file works with `marlin run`.
ENV_CONFIG = str(Path(__file__).parent / "configs" / "search_task.json")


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
    print(
        f"Trained {args.timesteps} steps in {dt:.0f} s "
        f"({args.timesteps / dt:.0f} steps/s incl. PPO updates)"
    )

    print("Evaluating trained policy ...")
    success, mean_return = evaluate(model, args.eval_episodes)
    print(f"  trained: success {success:.0%}, mean return {mean_return:.2f}")
    print(f"  (random baseline was {rand_success:.0%})")

    model.save("ppo_marlin_minimal")
    print("Saved → ppo_marlin_minimal.zip")


if __name__ == "__main__":
    main()
