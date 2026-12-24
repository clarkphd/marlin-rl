#!/usr/bin/env python
"""Example: record a GIF of an episode with random actions.

Usage
-----
    python examples/record_gif.py
"""

from __future__ import annotations

import gymnasium as gym

import marlin  # noqa: F401
from marlin.config.loader import load_config
from marlin.rendering import collect_episode_gif


def main() -> None:
    cfg = load_config("examples/configs/minimal.json")
    env = gym.make("Marlin-v3", config=cfg, render_mode="rgb_array")

    path = collect_episode_gif(
        env,
        "episode.gif",
        policy=None,  # random actions
        max_steps=200,
        fps=8,
    )
    print(f"Saved GIF → {path}")
    env.close()


if __name__ == "__main__":
    main()
