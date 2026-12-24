"""Train one vehicle to find a source, with Stable-Baselines3, then score it.

    pip install -e ".[sb3]"
    python examples/train_search.py

Any scenario with one agent works in place of the default, which is small enough
to learn in minutes. The scenario of the thesis experiment is
``thesis_search_deep_water.json``; it needs many millions of steps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from marlin.config import make_single

DEFAULT = Path(__file__).parent / "scenarios" / "first_search.json"


def score(scenario: Path, choose, episodes: int, seed: int = 10_000) -> tuple[float, float]:
    """Share of episodes that reach the source, and their mean search time in hours."""
    env = make_single(scenario)
    times = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        steps, over, info = 0, False, {}
        while not over:
            observation, _, terminated, truncated, info = env.step(choose(env, observation))
            steps += 1
            over = terminated or truncated
        if info["success"]:
            times.append(steps * env.world.time_step_s / 3600.0)
    return len(times) / episodes, float(np.mean(times)) if times else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", type=Path, default=DEFAULT)
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=100, help="episodes of the final test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/search"))
    args = parser.parse_args()
    torch.set_num_threads(1)  # as fast for a network this small, and leaves the other cores free

    envs = make_vec_env(lambda: make_single(args.scenario), n_envs=args.envs, seed=args.seed)
    model = PPO(
        "MlpPolicy", envs, gamma=0.98, learning_rate=3e-4, ent_coef=0.002, n_epochs=5,
        batch_size=256, policy_kwargs={"net_arch": [256, 256]}, seed=args.seed, device="cpu",
        verbose=1,
    )  # fmt: skip
    model.learn(args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "policy.zip")

    print(f"Trained. Scoring on {args.episodes} new episodes ...", flush=True)
    # Every policy is scored on the same episodes, whose seeds training never uses.
    trained = score(
        args.scenario, lambda env, o: int(model.predict(o, deterministic=True)[0]), args.episodes
    )
    random = score(args.scenario, lambda env, o: env.action_space.sample(), args.episodes)
    for name, (success, hours) in (("trained", trained), ("random", random)):
        print(
            f"{name:<8} reaches the source in {100 * success:.0f} % of episodes, "
            f"in {hours:.1f} h on average"
        )


if __name__ == "__main__":
    main()
