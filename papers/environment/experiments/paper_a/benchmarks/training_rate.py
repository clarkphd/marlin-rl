"""Training-loop step rate of the ATL3 search task in each propagation setting.

The same PPO learner and eight-copy ``SubprocVecEnv`` as the training runs,
on the environment of the Range-independent run (read from the stored
configuration of its first seed, with the propagation setting replaced), for
a short budget per setting. The report is steps per second of wall-clock
over the timed part of the run, after one rollout of warm-up. The rates are
the basis of the projected training times quoted in the paper.

Reads the stored run (``runs.RESULTS``) for its environment configuration;
writes ``training_rates.json`` at the top level of the output directory, one
entry per setting (a setting measured again replaces its entry).

Heavy: it trains, on eight processes, for some minutes per setting, and the
rates are only meaningful on an otherwise idle machine.

    python -m experiments.paper_a run bench-training-rate [--steps 200000] [--rd-steps 20000]
"""

from __future__ import annotations

import argparse
import json
import time

from .. import paths
from ..runs import RESULTS, STAGE, seed_dirs, stored_env_config

SETTINGS = {
    "spherical": {"model": "spherical"},
    "range_independent": {"model": "pyram", "mode": "median"},
    "range_dependent": {"model": "pyram", "mode": "full"},
}


def _make_env_fn(cfg_dict: dict, seed: int):
    def _fn():
        from marlin.config.loader import load_config
        from marlin.env.marlin_env import MarlinEnv

        env = MarlinEnv(load_config(cfg_dict))
        env.reset(seed=seed)
        return env

    return _fn


def measure(setting: str, steps: int, n_envs: int = 8) -> dict:
    """Train for ``steps`` timed steps in one propagation setting and return the rate."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    cfg = stored_env_config(seed_dirs(RESULTS)[0], STAGE)
    cfg["propagation"] = {**cfg["propagation"], **SETTINGS[setting]}
    vec = SubprocVecEnv(
        [_make_env_fn(cfg, 1000 + i) for i in range(n_envs)], start_method="forkserver"
    )
    model = PPO(
        "MlpPolicy", vec, n_steps=4096, batch_size=256, verbose=0, device="cpu", seed=0
    )  # the values of the training runs
    warm = n_envs * 4096  # one rollout of warm-up (field builds, allocation)
    model.learn(total_timesteps=warm)
    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, reset_num_timesteps=False)
    dt = time.perf_counter() - t0
    done = model.num_timesteps - warm
    vec.close()
    return {
        "setting": setting,
        "steps": int(done),
        "wall_s": dt,
        "steps_per_s": done / dt,
        "n_envs": n_envs,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run bench-training-rate",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200_000,
        help="timed steps for the spherical and Range-independent settings",
    )
    parser.add_argument(
        "--rd-steps", type=int, default=20_000, help="timed steps for the Range-dependent setting"
    )
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    args = parser.parse_args(argv)
    out_path = paths.OUTPUT / "training_rates.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for setting in args.settings:
        n = args.rd_steps if setting == "range_dependent" else args.steps
        print(f"  {setting}: {n} timed steps ...", flush=True)
        r = measure(setting, n)
        r["measured_at"] = time.strftime("%Y-%m-%d %H:%M")
        out[setting] = r
        print(
            f"    {r['steps_per_s']:.0f} steps/s ({r['steps']} steps in {r['wall_s']:.0f} s)",
            flush=True,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
