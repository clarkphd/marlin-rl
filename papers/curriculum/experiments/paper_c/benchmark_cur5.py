#!/usr/bin/env python
"""Held-out benchmark of the restarted curriculum (10 Nov 2026): the Stage 4a environment of cur5_s4a.json
(range-dependent parabolic equation over the GEBCO seabed, 15 Hz, 190 dB, forecast-error estimate observed,
corrected environment: depth margins, depth-scaled pitch, action-size observation, shallow solver grid) with
the held-out 2025 profile pools, one site at a time, episode i reset with seed_base + i so every method meets
the same start, source and profile draw.

Methods: a PPO checkpoint (--model) or a search pattern (--method, see METHODS). Patterns that never read the
sonar run with the propagation stubbed (evaluate_tracks.py blind mode: loss 1000 dB, capture recomputed as the
first step with 3-D range below the capture radius), which skips the parabolic-equation solve. Patterns that
read the sonar, and policies, run the real propagation.

Usage:
  python benchmark_cur5.py --method lawnmower --sites all --episodes 100 --workers 6
  python benchmark_cur5.py --model path/to/model.zip --label cur5_s4a_seed42 --observed ch6 --workers 6
Output: output/benchmark_cur5/<label>__<observed>.json (per-episode records with tracks).
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import math
import os
import sys
import time
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = paths.SIM
OUT = HERE / "output" / "benchmark_cur5"
SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
SEED_BASE = 20_250_000          # site s, episode i: SEED_BASE + 1000 * s + i
MAX_STEPS = 865
SPACING_M = 5657.0              # spiral, expanding square and contact-investigation track spacing

# name: (baseline, params, reads the sonar, uses the true source position)
METHODS = {
    "random":            ("random", {}, False, False),
    "crw":               ("crw", {}, False, False),
    "random_search":     ("random_search", {}, False, False),
    "lawnmower":         ("lawnmower_fixed", {}, False, False),
    "spiral":            ("spiral", {"track_spacing_m": SPACING_M, "centre_on_domain": True}, False, False),
    "expanding_square":  ("expanding_square", {"track_spacing_m": SPACING_M}, False, False),
    "sector_search":     ("sector_search", {}, False, False),
    "gradient":          ("gradient", {}, True, False),
    "lawnmower_gradient": ("lawnmower_gradient_fixed", {}, True, False),
    "contact_investigation": ("contact_investigation_fixed", {"track_spacing_m": SPACING_M}, True, False),
    "oracle":            ("oracle", {}, False, True),
}
SEEDED = {"random", "crw", "random_search", "gradient"}


def site_config(site: str, observed: str):
    from marlin.config.loader import _deep_merge, load_config
    from marlin.config.schema import MarlinConfig

    base = load_config(REPO / "experiments/paper_b/env_config_prog_v2.json").model_dump()
    st = json.loads((REPO / "experiments/paper_b/configs/cur5_s4a.json").read_text())["curriculum"]["stages"][4]
    assert st["name"].startswith("S4a"), st["name"]
    over = deepcopy(st["env_overrides"])
    blocks = [b for b in over["ocean"]["sites"] if f"/{site}_train" in b["ssp_mismatch"]["profile_cache"]]
    assert len(blocks) == 1, (site, len(blocks))
    mm = blocks[0]["ssp_mismatch"]
    mm["profile_cache"] = mm["profile_cache"].replace("_train_tb.npz", "_eval_tb.npz")
    # the estimate of a range-dependent episode is a whole reanalysis volume (observed_profile "volume"): the held-out
    # sets, with the reference dates restricted by volume_rms_tolerance as in training
    assert mm["observed_profile"] == "volume" and "_volume_train_" in mm["volume_selection_file"], mm
    mm["volume_selection_file"] = mm["volume_selection_file"].replace("_volume_train_", "_volume_eval_")
    for k in ("profile_cache", "volume_selection_file", "field_3d_cache"):
        assert (REPO / mm[k]).exists(), mm[k]
    if observed == "true":
        mm["observed_profile"] = "true"
    over["ocean"]["sites"] = blocks
    cfg = _deep_merge(deepcopy(base), over)
    return MarlinConfig(**cfg)


def make_method(name: str, env, ep_seed: int, radius: float):
    sys.path.insert(0, str(REPO / "experiments" / "paper_c"))
    import evaluate_tracks as et
    from marlin.baselines.policies import BasePolicy, GradientPolicy

    baseline, params, _, _ = METHODS[name]
    seed = ep_seed if name in SEEDED else None
    if baseline == "lawnmower_gradient_fixed":
        sweep = et.make_baseline("lawnmower_fixed", env, {}, None, radius)

        class LawnmowerGradientFixed(BasePolicy):
            """Fixed lawnmower until three detections (sensor threshold) are in the recent history, then gradient climb."""

            def __init__(self, env):
                super().__init__(env)
                self._sweep, self._climb, self._mode = sweep, GradientPolicy(env, seed=ep_seed), "sweep"

            def act(self, obs):
                if self._mode == "sweep":
                    hist = self.unwrapped_env.platform.info_history
                    if sum(1 for h in hist if h.get("detected", False)) >= 3:
                        self._mode = "climb"
                    else:
                        return self._sweep.act(obs)
                return self._climb.act(obs)

        return LawnmowerGradientFixed(env)
    return et.make_baseline(baseline, env, params, seed, radius)


def run_chunk(job: dict) -> list[dict]:
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))
    import gymnasium as gym
    import numpy as np
    import torch
    import marlin  # noqa: F401
    from marlin.acoustics import PLResult

    torch.set_num_threads(1)
    site, method, model_path, observed = job["site"], job["method"], job["model"], job["observed"]
    cfg = site_config(site, observed)
    radius = float(cfg.termination.min_range_m)
    blind = method is not None and not METHODS[method][2]
    if blind:
        cfg = cfg.model_copy(update={"termination": cfg.termination.model_copy(update={"min_range_m": 0.0})})
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    if blind:
        def _blind_pl():
            return PLResult(pl_grid=np.empty((0, 0)), pl_at_receiver=1000.0, ranges=np.array([0.0, 0.0]), depths=np.array([0.0]),
                            frequency=float(inner.source.frequency), source_depth=float(inner.source.depth),
                            receiver_depth=float(inner.platform.depth), model_name="blind_stub")
        inner._run_propagation = _blind_pl
        inner._cached_prop = None
    model = None
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        assert tuple(model.observation_space.shape) == tuple(env.observation_space.shape), (model.observation_space.shape, env.observation_space.shape)
    s_idx = SITES.index(site)
    out = []
    for ep in job["episodes"]:
        t0 = time.time()
        seed = SEED_BASE + 1000 * s_idx + ep
        obs, _ = env.reset(seed=seed)
        start = [float(v) for v in inner.platform.position[:3]]
        src = [float(v) for v in inner.source.position[:3]]
        draw = dict(inner.ocean.last_draw) if hasattr(inner.ocean, "last_draw") else None
        pol = None
        if model is None:
            pol = make_method(method, env, seed, radius)
            pol.reset()
        pos, snr = [start], []
        ok, reason, steps = False, "", 0
        while steps < MAX_STEPS:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
                action = int(np.asarray(action).reshape(-1)[0])
            else:
                action = int(pol.act(obs))
            obs, _, term, trunc, info = env.step(action)
            steps += 1
            p = [float(v) for v in inner.platform.position[:3]]
            pos.append(p)
            snr.append(float(info.get("snr", float("nan"))))
            if blind:
                if snr[-1] > -100.0:
                    raise RuntimeError(f"{method}: propagation stub inactive (SNR {snr[-1]:.1f} dB)")
                if math.dist(p, src) < radius:
                    ok, reason = True, "reached_source"
                    break
            if term or trunc:
                reason = info.get("reason", "")
                ok = reason == "reached_source"
                break
        d0 = float(np.hypot(start[0] - src[0], start[1] - src[1]))
        s = np.asarray(snr)
        det = np.flatnonzero(s > 10.0)
        out.append({"site": site, "episode": ep, "seed": seed, "success": bool(ok), "reason": reason, "steps": steps,
                    "start_m": start, "source_m": src, "start_range_m": d0, "profile_draw": draw,
                    "first_detection_step": int(det[0]) + 1 if len(det) else None, "n_detected": int(len(det)),
                    "x_size": float(inner.ocean.x_size), "y_size": float(inner.ocean.y_size),
                    "elapsed_s": time.time() - t0,
                    "pos": [[round(v, 1) for v in q] for q in pos], "snr": None if blind else [round(v, 2) for v in snr]})
        print(f"{job['label']} {site} ep {ep}: {'captured' if ok else reason or 'timeout'} in {steps} steps, {time.time() - t0:.1f}s",
              flush=True)
    env.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--method", choices=sorted(METHODS))
    g.add_argument("--model")
    ap.add_argument("--label", default=None)
    ap.add_argument("--observed", choices=["ch6", "true"], default="ch6", help="ch6: forecast-error estimate (the benchmark); true: the true profile")
    ap.add_argument("--sites", default="all")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.model:
        a.model = str(Path(a.model).resolve())
    sites = SITES if a.sites == "all" else a.sites.split(",")
    label = a.label or a.method
    assert label, "--label is required with --model"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{label}__{a.observed}.json"
    done = {}
    if path.exists():
        for r in json.loads(path.read_text())["episodes"]:
            done[(r["site"], r["episode"])] = r
    jobs = []
    for site in sites:
        todo = [e for e in range(a.episodes) if (site, e) not in done]
        jobs += [{"site": site, "method": a.method, "model": a.model, "observed": a.observed, "label": label,
                  "episodes": todo[i: i + a.chunk]} for i in range(0, len(todo), a.chunk)]
    t0 = time.time()

    def save():
        recs = sorted(done.values(), key=lambda r: (SITES.index(r["site"]), r["episode"]))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"label": label, "method": a.method, "model": a.model, "observed": a.observed,
                                   "environment": "cur5_s4a.json stage 4 with held-out pools (_eval_tb, _ch6_volume_eval_my)",
                                   "blind_stub": bool(a.method and not METHODS[a.method][2]),
                                   "seed_base": SEED_BASE, "max_steps": MAX_STEPS, "params": METHODS[a.method][1] if a.method else None,
                                   "episodes": recs}))
        tmp.replace(path)

    if jobs:
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for recs in pool.imap_unordered(run_chunk, jobs):
                for r in recs:
                    done[(r["site"], r["episode"])] = r
                save()
    save()
    n = len(done)
    k = sum(r["success"] for r in done.values())
    print(f"{label} ({a.observed}): {k}/{n} captured, {time.time() - t0:.0f}s, wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
