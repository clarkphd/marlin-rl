"""Subprocess worker: roll seeded evaluation episodes from a checkpoint.

Invoked by :mod:`marlin.dashboard.episodes` as

    python -m marlin.dashboard.rollout_worker <run_dir> <model> <step> <n>

Loads the run's archived effective config, rebuilds the environment,
rolls *n* deterministic episodes with the dashboard's fixed seed base
(the same protocol as the paper figure scripts), and writes the payload
to ``<run_dir>/dashboard_cache/rollout_<step>.json``.

Isolated in a subprocess so a broken config or a heavy import can never
take the dashboard server down, and so torch memory is released when the
rollout ends.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

EVAL_SEED_BASE = 30_000


def main() -> int:
    # Dashboard work must never compete with a live training run: drop to
    # the lowest scheduling priority and keep torch on a single thread.
    import os

    with contextlib.suppress(OSError):
        os.nice(19)

    run_dir = Path(sys.argv[1])
    model_path = Path(sys.argv[2])
    step = int(sys.argv[3])
    n_episodes = int(sys.argv[4])

    with open(run_dir / "env_config.effective.json", encoding="utf-8") as fh:
        payload = json.load(fh)
    cfg = payload.get("env_config", payload)

    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO

    import marlin  # noqa: F401  (registers Marlin-v3)

    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device="cpu")
    episodes = []
    for ep in range(n_episodes):
        env = gym.make("Marlin-v3", config=cfg)
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        inner = env.unwrapped
        src = [float(v) for v in inner.source.position[:3]]
        track = [[float(v) for v in inner.platform.position[:3]]]
        snr: list[float | None] = []
        rewards: list[float] = []
        done, info = False, {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            track.append([float(v) for v in inner.platform.position[:3]])
            s = info.get("snr")
            snr.append(None if s is None else float(s))
            rewards.append(float(r))
            done = term or trunc
        env.close()
        reason = info.get("reason", "")
        episodes.append(
            {
                "episode": ep,
                "seed": EVAL_SEED_BASE + ep,
                "source_m": src,
                "track_m": track,
                "snr_db": snr,
                "reward": rewards,
                "outcome": reason or "unknown",
                "success": reason == "reached_source",
                "total_reward": sum(rewards),
                "steps": len(rewards),
            }
        )

    out_dir = run_dir / "dashboard_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"rollout_{step:012d}.json"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"episodes": episodes, "step": step}, fh)
    tmp.replace(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
