#!/usr/bin/env python
"""Fresh-episode evaluation of a checkpoint on a site's held-out (or training) block.

Builds the v32 task environment (paper_b/env_config_atl3.json, Cached setting at
15 Hz, constant-depth starts) on one site's mismatch ocean at severity lambda,
drawing profiles from the named block, and evaluates a Stable-Baselines3 PPO
checkpoint on N seeded episodes with deterministic actions. Episode i resets
with seed_base + i, so every policy evaluated with the same seed_base, site,
block and lambda sees the same (profile, source, platform) triples: paired
comparisons across policies.

Writes <out>/<label>.json with the success rate, its Wilson 95 % interval, the
mean return, mean episode length, and the per-episode outcomes.

Usage:
  python experiments/paper_c/evaluate_heldout.py --model results/v32/atl3_cached_direct/seed_42/stage_0_atl3_cached_direct/model.zip \
      --site atl3 --block eval --scale 1.0 --n-episodes 300 --label direct_s42_atl3_eval_l100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "paper_b" / "configs"))
import sites  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("paper_c.eval")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


def site_ocean(site: str, block: str, scale: float, range_dependent: bool = False, observed: str = "median",
               lag_days_max: float | None = None, real_seabed: bool = False) -> dict:
    from build_v32_configs import atl3_ocean

    pool_key = {"train": "pool_train", "eval": "pool_eval", "full": "pool_full"}[block]
    if site == "atl3" and not range_dependent and not real_seabed and observed == "median":
        o = atl3_ocean(scale)
        o["ssp_mismatch"]["profile_cache"] = str(Path(sites.SITES["atl3"][pool_key]).resolve().relative_to(sites.REPO))
        return o
    return sites.ocean_block(site, scale, pool=pool_key, range_dependent=range_dependent, observed=observed,
                             lag_days_max=lag_days_max, real_seabed=real_seabed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="SB3 PPO checkpoint (model.zip)")
    ap.add_argument("--site", default="atl3", choices=sorted(sites.SITES))
    ap.add_argument("--block", default="eval", choices=["train", "eval", "full"])
    ap.add_argument("--scale", type=float, default=1.0, help="severity lambda")
    ap.add_argument("--n-episodes", type=int, default=300)
    ap.add_argument("--seed-base", type=int, default=100_000, help="episode i uses seed_base + i")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, default=HERE / "output" / "heldout")
    ap.add_argument("--record-episodes", type=int, default=0)
    ap.add_argument("--range-dependent", action="store_true",
                    help="Range-dependent setting: PE solved every step over the site's real GEBCO seabed")
    ap.add_argument("--observed", default="median", choices=["median", "true", "lagged", "forecast", "selected", "munk", "shuffled"],
                    help="the profile the policy observes: the pool median, the episode's true profile, or a dated estimate")
    ap.add_argument("--lag-max", type=float, default=None, help="oldest estimate in days for --observed lagged (youngest is 1 day)")
    ap.add_argument("--real-seabed", action="store_true", help="GEBCO seabed for the platform and the seabed observation even in the Range-independent setting")
    ap.add_argument("--freq", type=float, default=15.0, help="source frequency (Hz)")
    ap.add_argument("--source-level-db", type=float, default=None, help="override the source level (dB)")
    ap.add_argument("--env-config", default="env_config_atl3.json",
                    help="base environment under experiments/paper_b (env_config_atl3.json = the 51-D MARLIN "
                         "observation; env_config_atl3_envobs.json = the 83-D curriculum observation)")
    args = ap.parse_args()

    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config
    from marlin.training.curriculum import evaluate_success_rate

    ocean = site_ocean(args.site, args.block, args.scale, args.range_dependent, "true" if args.observed in ("munk", "shuffled") else args.observed, args.lag_max, args.real_seabed)
    cfg = load_config(str(sites.REPO / "experiments" / "paper_b" / args.env_config),
                      overrides=cached_pe(ocean, mode="full" if args.range_dependent else "median", freq_hz=args.freq, source_level_db=args.source_level_db))
    env = DummyVecEnv([lambda: Monitor(gym.make("Marlin-v3", config=cfg, render_mode=None))])
    model = PPO.load(args.model, device="cpu")
    probe = args.observed in ("munk", "shuffled")
    if probe:  # sensitivity probe: the policy is handed a profile unrelated to the truth
        from marlin.ocean.sound_speed import munk_ssp
        inner = env.envs[0].unwrapped
        ocean_obj = inner.ocean
        rng_probe = np.random.default_rng(args.seed_base + 7)
        if args.observed == "munk":
            fixed = munk_ssp(np.asarray(ocean_obj.z_vals, dtype=float))
            ocean_obj.get_conditioning_ssp = lambda: fixed.copy()
        else:
            def _shuffled():
                pool = ocean_obj._sampler.profiles
                return np.asarray(pool[rng_probe.integers(len(pool))], dtype=float).copy()
            ocean_obj.get_conditioning_ssp = _shuffled
    obs_tag = {"median": "obsmed", "true": "obstrue", "lagged": f"lag{int(args.lag_max or 0)}", "forecast": "fc", "selected": "sel", "munk": "probemunk", "shuffled": "probeshuf"}[args.observed]
    label = args.label or (f"{Path(args.model).parents[1].name}_{Path(args.model).parent.name}_{args.site}_{args.block}"
                           f"_l{int(round(args.scale * 100)):03d}_{'rd' if args.range_dependent else 'ri'}_{obs_tag}")

    inner = env.envs[0].unwrapped
    outcomes: list[dict] = []
    t0 = time.time()
    successes = 0
    for ep in range(args.n_episodes):
        env.seed(args.seed_base + ep)
        obs = env.reset()
        done, ep_reward, steps, info = False, 0.0, 0, {}
        draw = dict(inner.ocean.last_draw) if hasattr(inner.ocean, "last_draw") else None
        start = [float(v) for v in inner.platform.position[:3]]
        src = [float(v) for v in inner.source.position[:3]]
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = env.step(action)
            info = infos[0]; ep_reward += float(reward[0]); steps += 1; done = bool(dones[0])
        reason = info.get("terminal_info", info).get("reason", "")
        ok = reason == "reached_source"
        successes += int(ok)
        outcomes.append({"episode": ep, "seed": args.seed_base + ep, "success": ok, "reason": reason, "profile_draw": draw,
                         "return": ep_reward, "steps": steps, "start_m": start, "source_m": src,
                         "start_range_m": float(np.hypot(start[0] - src[0], start[1] - src[1]))})
        if (ep + 1) % 50 == 0:
            log.info("%d/%d episodes, success so far %.3f, %.1fs", ep + 1, args.n_episodes, successes / (ep + 1), time.time() - t0)
    env.close()

    n = len(outcomes)
    lo, hi = wilson(successes, n)
    rec = {
        "label": label, "model": str(args.model), "site": args.site, "block": args.block, "scale": args.scale,
        "setting": "range_dependent" if args.range_dependent else "range_independent", "env_config": args.env_config,
        "observed": args.observed, "lag_days_max": args.lag_max, "real_seabed": args.real_seabed, "freq_hz": args.freq, "source_level_db": args.source_level_db,
        "ocean": ocean, "n_episodes": n, "seed_base": args.seed_base, "successes": successes,
        "success_rate": successes / n, "wilson95": [lo, hi],
        "mean_return": float(np.mean([o["return"] for o in outcomes])),
        "mean_steps": float(np.mean([o["steps"] for o in outcomes])),
        "mean_steps_success": float(np.mean([o["steps"] for o in outcomes if o["success"]])) if successes else None,
        "elapsed_s": time.time() - t0, "episodes": outcomes,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{label}.json"
    path.write_text(json.dumps(rec, indent=1))
    print(f"{label}: success {successes}/{n} = {successes / n:.3f} [{lo:.3f}, {hi:.3f}], mean return {rec['mean_return']:.1f}, "
          f"mean steps {rec['mean_steps']:.0f}, {rec['elapsed_s']:.0f}s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
