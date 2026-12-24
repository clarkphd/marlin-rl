#!/usr/bin/env python
"""Quick-start example: create a MarlinEnv and run random actions.

Usage
-----
    python examples/quickstart.py
"""

from __future__ import annotations

import gymnasium as gym

# Importing marlin triggers gym.register("Marlin-v3")
import marlin  # noqa: F401
from marlin.config.loader import load_config


def main() -> None:
    # Load the minimal example config
    cfg = load_config("examples/configs/minimal.json")

    # Create the environment
    env = gym.make("Marlin-v3", config=cfg, render_mode="rgb_array")

    obs, info = env.reset(seed=42)
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")

    total_reward = 0.0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 20 == 0:
            print(
                f"Step {step:3d} | reward={reward:+.3f} | "
                f"range_to_source={info.get('range_to_source', '?'):.0f} m | "
                f"detected={info.get('detected', False)}"
            )

        if terminated or truncated:
            print(f"\nEpisode ended at step {step} (terminated={terminated})")
            break

    print(f"\nTotal reward: {total_reward:.2f}")
    env.close()


if __name__ == "__main__":
    main()
