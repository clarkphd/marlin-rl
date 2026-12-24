#!/usr/bin/env python
"""Mismatch and input tests of the trained policies on the held-out benchmark (20 Nov 2026).

Same environment, sites, episodes and seeds as benchmark_cur5.py (unchanged), so every condition meets the same water,
start and source, and conditions are compared episode by episode. Only what the policy observes changes.

Conditions (--condition)
  nominal      the benchmark: the estimate is a member of the selected set of the reference date
  truth        the water itself is observed (the local column of the field of the reference date)
  nearest      the stored real reanalysis field closest to the water of the reference date
  sigma:<x>    a stored real reanalysis field whose difference from the water has rms u = x, u = (c_obs - c_true) /
               sigma_c(z) over the domain (one of the 20 fields nearest to x, drawn with a generator of its own)
  farthest     the stored real reanalysis field farthest from the water of the reference date
  median       the median profile of the site record at every position (no information about the day)
  zero_ssp     nominal, with the sound-speed inputs of the policy set to zero (the Stage 0 value)
  zero_env     nominal, with the bathymetry, sound-speed and date-time inputs set to zero
  battery_full nominal, with the battery input held at 1.0 (it is otherwise constant until the last 24 h, step 692)

Every estimate is a GLORYS12 reanalysis volume as stored for the held-out sets (<site>_ch6_volume_eval_my.npy), used
unmodified; nothing is scaled. rms u of every stored field against every reference date is computed as in
build_ch6_selected_volume.py (native levels, columns with water, sigma_c of the set) and kept in
output/benchmark_cur5_mismatch/levels_<site>.npz (--build-levels). The field of the reference date itself is never used
as an estimate. Each record keeps the level of its episode (profile_draw.level_rms_u).

Usage
  python benchmark_cur5_mismatch.py --build-levels
  python benchmark_cur5_mismatch.py --model M.zip --label cur5_s3_seed45_final --condition sigma:2 --workers 6
Output: output/benchmark_cur5_mismatch/<label>__<condition>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import benchmark_cur5 as B

HERE = Path(__file__).resolve().parent
REPO, SITES, SEED_BASE, MAX_STEPS = B.REPO, B.SITES, B.SEED_BASE, B.MAX_STEPS
OUT = HERE / "output" / "benchmark_cur5_mismatch"
CACHE = REPO / "experiments" / "paper_c" / "cache"
N_NEAR = 20            # sigma:<x>: the estimate is drawn among this many stored fields nearest to the level
ZERO = {"zero_ssp": ("sound_speed_profile",), "zero_env": ("bathymetry", "sound_speed_profile", "date_time")}
#: battery_full: nominal, with the battery input held at 1.0 for the whole episode (the input is scaled over the last 24 h of
#: the 120 h battery, so it first changes at step 692; this tests whether that change alters the behaviour)
HOLD = {"battery_full": ("battery", 1.0)}


def cond_tag(cond: str) -> str:
    return cond.replace(":", "").replace(".", "p")


def build_levels(site: str) -> Path:
    """rms u of every stored estimate field against the water of every held-out reference date (n_truth, n_stored)."""
    import numpy as np

    out = OUT / f"levels_{site}.npz"
    d = np.load(CACHE / f"{site}_ch6_volume_eval_my.npz", allow_pickle=False)
    rec = np.load(CACHE / f"{site}_ch6_volume_eval_my.npy", mmap_mode="r")
    f3 = np.load(CACHE / f"{site}_field3d.npz", allow_pickle=False)
    mask, dn = d["water_mask"], d["depth_native"].astype(np.float64)
    scale = np.broadcast_to(d["sigma_c_native"], mask.shape)[mask]
    cf = np.asarray(rec, dtype=np.float64).reshape(rec.shape[0], -1)[:, mask.ravel()]
    index = {str(x)[:10]: k for k, x in enumerate(f3["dates"])}
    zs = f3["depths"].astype(np.float64)
    truth_dates = [str(x)[:10] for x in d["truth_dates"]]
    used_dates = [str(x)[:10] for x in d["used_dates"]]
    s = np.zeros((len(truth_dates), rec.shape[0]), dtype=np.float32)
    for i, date in enumerate(truth_dates):
        fa = f3["c"][index[date]].astype(np.float64)
        tr = np.empty(mask.shape)
        for a in range(mask.shape[0]):
            for b in range(mask.shape[1]):
                tr[a, b] = np.interp(dn, zs, fa[a, b])
        s[i] = np.sqrt((((cf - tr[mask][None, :]) / scale[None, :]) ** 2).mean(axis=1))
    members = np.take_along_axis(s, d["sel"].astype(np.intp), axis=1)
    check = np.sqrt((members.astype(np.float64) ** 2).mean(axis=1))
    assert np.allclose(check, d["stat_rms_u"], atol=2e-3), (site, float(np.abs(check - d["stat_rms_u"]).max()))
    same = np.array([[u == t for u in used_dates] for t in truth_dates])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rms_u=s, same_date=same, truth_dates=np.array(truth_dates), used_dates=np.array(used_dates),
                        sigma_target=float(json.loads(str(d["attrs_json"]))["sigma_target"]))
    print(f"{site}: {s.shape[1]} stored fields, {s.shape[0]} reference dates, set rms u reproduced to "
          f"{float(np.abs(check - d['stat_rms_u']).max()):.1e}; nearest {np.where(same, np.inf, s).min(axis=1).mean():.2f}, "
          f"farthest {np.where(same, -np.inf, s).max(axis=1).min():.1f} to {np.where(same, -np.inf, s).max(axis=1).max():.1f}", flush=True)
    return out


def patch_estimate(ocean, cond: str, site_name: str) -> None:
    """After the benchmark draw of an episode, replace what is observed; the water and the geometry are untouched."""
    import numpy as np

    lv = np.load(OUT / f"levels_{site_name}.npz", allow_pickle=False)
    rms_u, same, used = lv["rms_u"], lv["same_date"], [str(x) for x in lv["used_dates"]]
    assert len(ocean._sites) == 1
    site = ocean._sites[0]
    orig = site.resample_ssp

    def resample(seed=None):
        orig(seed)
        d = site.last_draw
        assert d.get("observed") == "volume" and site._observed_field is not None, d
        i = int(d["reference_index"])
        c = site.sound_speeds
        extra = {"condition": cond, "benchmark_member_rms_u": float(rms_u[i, int(d["estimate_index"])])}
        row = None
        if cond == "truth":
            field, extra["level_rms_u"] = c, 0.0
        elif cond == "median":
            field = np.broadcast_to(np.asarray(site._median_profile, dtype=np.float64), c.shape).copy()
        else:
            s = np.where(same[i], np.nan, rms_u[i].astype(np.float64))
            if cond == "nearest":
                row = int(np.nanargmin(s))
            elif cond == "farthest":
                row = int(np.nanargmax(s))
            else:
                x = float(cond.split(":")[1])
                near = np.argsort(np.where(np.isnan(s), np.inf, np.abs(s - x)))[:N_NEAR]
                # the multisite ocean passes the profile stream of the episode (a SeedSequence): one integer from it
                ep_seed = int(seed.generate_state(1)[0]) if isinstance(seed, np.random.SeedSequence) else int(seed)
                row = int(near[np.random.default_rng([20261120, ep_seed, int(round(100 * x))]).integers(0, near.size)])
                extra["level_target"] = x
            field = site._volume.field(row)
            extra.update({"level_rms_u": float(s[row]), "estimate_index": row, "candidate_date": used[row]})
        err = field - c
        site._observed_field = field
        site._conditioning_profile = field.mean(axis=(0, 1))
        site.last_draw = {**d, **extra, "realised_mean": float(err.mean()), "realised_rms": float(np.sqrt(np.mean(err**2)))}

    site.resample_ssp = resample


def run_chunk(job: dict) -> list[dict]:
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))
    import gymnasium as gym
    import numpy as np
    import torch
    import marlin  # noqa: F401
    from marlin.observation.vector_obs import FlatObservation
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    site, cond = job["site"], job["condition"]
    cfg = B.site_config(site, "ch6")
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    zero_cols: list[int] = []
    hold_cols: list[int] = []
    if cond in ZERO:
        lay = FlatObservation(cfg.observation).layout()
        assert lay[-1][2] == env.observation_space.shape[0], (lay, env.observation_space.shape)
        zero_cols = [j for name, a, b in lay if name in ZERO[cond] for j in range(a, b)]
        assert zero_cols, (cond, lay)
    elif cond in HOLD:
        lay = FlatObservation(cfg.observation).layout()
        assert lay[-1][2] == env.observation_space.shape[0], (lay, env.observation_space.shape)
        hold_cols = [j for name, a, b in lay if name == HOLD[cond][0] for j in range(a, b)]
        assert len(hold_cols) == 1, (cond, lay)
    elif cond != "nominal":
        patch_estimate(inner.ocean, cond, site)
    model = PPO.load(job["model"], device="cpu")
    assert tuple(model.observation_space.shape) == tuple(env.observation_space.shape)
    s_idx = SITES.index(site)
    out = []
    for ep in job["episodes"]:
        t0 = time.time()
        seed = SEED_BASE + 1000 * s_idx + ep
        obs, _ = env.reset(seed=seed)
        start = [float(v) for v in inner.platform.position[:3]]
        src = [float(v) for v in inner.source.position[:3]]
        draw = dict(inner.ocean._sites[0].last_draw)
        pos, snr = [start], []
        ok, reason, steps = False, "", 0
        obs0 = np.asarray(obs, dtype=np.float64).copy()
        while steps < MAX_STEPS:
            if zero_cols:
                obs = np.array(obs, copy=True)
                obs[zero_cols] = 0.0
            if hold_cols:
                obs = np.array(obs, copy=True)
                obs[hold_cols] = HOLD[cond][1]
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(int(np.asarray(action).reshape(-1)[0]))
            steps += 1
            pos.append([float(v) for v in inner.platform.position[:3]])
            snr.append(float(info.get("snr", float("nan"))))
            if term or trunc:
                reason = info.get("reason", "")
                ok = reason == "reached_source"
                break
        det = np.flatnonzero(np.asarray(snr) > 10.0)
        rec = {"site": site, "episode": ep, "seed": seed, "success": bool(ok), "reason": reason, "steps": steps,
               "start_m": start, "source_m": src, "start_range_m": float(np.hypot(start[0] - src[0], start[1] - src[1])),
               "profile_draw": draw, "first_detection_step": int(det[0]) + 1 if len(det) else None, "n_detected": int(len(det)),
               "elapsed_s": time.time() - t0,
               "pos4": [[round(v) for v in q] for q in pos[::4]]}   # every fourth position, to the metre
        if cond in ("nominal", *HOLD):   # the signal-to-noise ratio of every step, as in the benchmark records
            rec["snr"] = [round(v, 2) for v in snr]
        if job.get("debug"):
            lay = FlatObservation(cfg.observation).layout()
            a, b = next((a, b) for name, a, b in lay if name == "sound_speed_profile")
            rec["debug_obs_ssp"] = [round(float(v), 4) for v in obs0[a:b][:24]]
            rec["debug_layout"] = lay
        out.append(rec)
        print(f"{job['label']} {cond} {site} ep {ep}: {'captured' if ok else reason or 'timeout'} in {steps} steps, "
              f"level {draw.get('level_rms_u', draw.get('benchmark_member_rms_u', float('nan'))):.2f}, {time.time() - t0:.1f}s", flush=True)
    env.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-levels", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--condition", default="nominal")
    ap.add_argument("--sites", default="all")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    sites = SITES if a.sites == "all" else a.sites.split(",")
    if a.build_levels:
        for s in sites:
            build_levels(s)
        return 0
    cond = a.condition
    assert a.model and a.label, "--model and --label"
    assert cond in ("nominal", "truth", "nearest", "farthest", "median", *ZERO, *HOLD) or cond.startswith("sigma:"), cond
    for s in sites:
        assert (OUT / f"levels_{s}.npz").exists(), f"run --build-levels first ({s})"
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.label}__{cond_tag(cond)}.json"
    done = {}
    if path.exists():
        for r in json.loads(path.read_text())["episodes"]:
            done[(r["site"], r["episode"])] = r
    base = {"model": str(Path(a.model).resolve()), "label": a.label, "condition": cond, "debug": a.debug}
    jobs = []
    for site in sites:
        todo = [e for e in range(a.episodes) if (site, e) not in done]
        jobs += [{**base, "site": site, "episodes": todo[i: i + a.chunk]} for i in range(0, len(todo), a.chunk)]
    t0 = time.time()

    def save():
        recs = sorted(done.values(), key=lambda r: (SITES.index(r["site"]), r["episode"]))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"label": a.label, "model": base["model"], "condition": cond, "observed": "ch6",
                                   "environment": "cur5_s4a.json stage 4 with held-out pools (_eval_tb, _ch6_volume_eval_my); "
                                                  "estimates are stored reanalysis fields, unmodified",
                                   "seed_base": SEED_BASE, "max_steps": MAX_STEPS, "episodes": recs}))
        tmp.replace(path)

    if jobs:
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for recs in pool.imap_unordered(run_chunk, jobs):
                for r in recs:
                    done[(r["site"], r["episode"])] = r
                save()
    save()
    n, k = len(done), sum(r["success"] for r in done.values())
    print(f"{a.label} {cond}: {k}/{n} captured, {time.time() - t0:.0f}s, wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
