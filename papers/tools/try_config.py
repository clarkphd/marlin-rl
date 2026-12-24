#!/usr/bin/env python3
"""Build the environment of a configuration file and run one episode with random actions.

python papers/reproduce.py try                      the file printed in the MARLIN paper
python papers/reproduce.py try my_search.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--steps", type=int, default=None, help="stop after this many steps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    ocean = json.loads(Path(args.config).read_text(encoding="utf-8")).get("ocean", {})
    seabed = ocean.get("gebco_path")
    if ocean.get("type") == "real" and seabed and not Path(seabed).expanduser().exists():
        print(
            f"{args.config} needs the seabed file {seabed}, which is not here yet.\n"
            "Get the GEBCO grid (papers/DATA.md, section 3), then run\n"
            "  python papers/reproduce.py step environment fetch-gebco-atl3"
        )
        return 1

    import gymnasium as gym

    import marlin  # noqa: F401  (registers Marlin-v3)

    began = time.time()
    try:
        env = gym.make("Marlin-v3", config=args.config)
    except Exception as error:
        # Gymnasium wraps the reason in the whole configuration; show the reason alone.
        reason = error.__cause__ or error
        print(f"{args.config} did not start.\n{type(reason).__name__}: {reason}")
        return 1
    env.action_space.seed(args.seed)
    observation, info = env.reset(seed=args.seed)
    ocean = env.unwrapped.ocean
    print(
        f"built in {time.time() - began:.1f} s: {type(ocean).__name__}, "
        f"{ocean.x_size / 1000:.1f} km by {ocean.y_size / 1000:.1f} km, {ocean.z_size:.0f} m deep"
    )
    print(f"observation {observation.shape}, actions {env.action_space}")
    began, steps, total, done, terminated = time.time(), 0, 0.0, False, False
    while not done and steps != args.steps:
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        steps, total, done = steps + 1, total + float(reward), terminated or truncated
    end = "the episode ended" if done else "stopped"
    print(f"{end} after {steps} steps in {time.time() - began:.1f} s; total reward {total:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
