#!/usr/bin/env python
"""Extensions of the held-out benchmark (benchmark_cur5.py, unchanged): site-specific policies, the classifier-routed
ensemble of them, and a stress test with the sound speed scaled away from the training record (15 Nov 2026).

Same environment, sites, episode seeds and record format as benchmark_cur5.py, so a 900-episode result written to
output/benchmark_cur5/<label>__ch6.json is drawn by figures/fig_cur5_benchmark.py beside the nine-site policies.

Policies
  --model ZIP                      one policy at every site (as benchmark_cur5.py)
  --experts DIR --route own        DIR/<site>.zip, each policy at its own site (the site is given)
  --experts DIR --route CLS.npz    the site classifier reads the first observation of the episode and the policy of
                                   the classified site runs the whole episode; "routed_to" is recorded

Sound speed away from the training record (applied after the draw of the episode, in this script only)
  --est-scale k     c_obs' = c_true + k (c_obs - c_true): the error of the estimate scaled by k (k = 1: the benchmark)
  --water-scale m   c_true' = c_median + m (c_true - c_median): the departure of the water from the median profile of
                    the training record scaled by m, the error of the estimate carried along (m = 1: the benchmark)
  The realised root-mean-square departures (m s^-1) of each episode are recorded. A large m is a stress test: the
  scaled water is not an ocean state of the record.

Helpers
  --build-experts EXP --seed S --dest DIR   copy the latest checkpoint (by modification time; model.zip of a completed
                                            stage) of EXP_<site>/seed_S for the nine sites to DIR, with sources.json
      --at-stage-steps N                    with --build-experts: copy instead the saved checkpoint nearest to N steps into
                                            the last stage of each run (matched training steps); the stage steps of every
                                            checkpoint are written to sources.json. Without it nothing changes.
  --collect NPZ                             observations of the training-set environments (random actions) for the classifier
  --fit NPZ --classifier CLS.npz            fit the site classifier (146 inputs, 64 hidden units, 9 sites)

Usage
  python benchmark_cur5_ext.py --experts output/benchmark_cur5/experts/s3x0_seed42 --route output/benchmark_cur5/site_classifier.npz \
      --label cur5_s3x0cls_seed42 --workers 6
  python benchmark_cur5_ext.py --model output/benchmark_cur5/models/cur5_s3_seed45.zip --label cur5_s3_seed45 --est-scale 4 --episodes 30
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import glob
import json
import os
import shutil
import sys
import time
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

import benchmark_cur5 as B

HERE = Path(__file__).resolve().parent
REPO, SITES, SEED_BASE, MAX_STEPS = B.REPO, B.SITES, B.SEED_BASE, B.MAX_STEPS
OUT_OOD = HERE / "output" / "benchmark_cur5_ood"
T7 = paths.LIVE_RECORD
COLLECT_SEED_BASE = 7_000_000     # training-set episodes of the classifier data: no overlap with the benchmark seeds


def train_config(site: str):
    """The Stage 4a block of one site with the training sets (the classifier is fitted on these, never on the held-out sets)."""
    from marlin.config.loader import _deep_merge, load_config
    from marlin.config.schema import MarlinConfig

    base = load_config(REPO / "experiments/paper_b/env_config_prog_v2.json").model_dump()
    st = json.loads((REPO / "experiments/paper_b/configs/cur5_s4a.json").read_text())["curriculum"]["stages"][4]
    over = deepcopy(st["env_overrides"])
    blocks = [b for b in over["ocean"]["sites"] if f"/{site}_train" in b["ssp_mismatch"]["profile_cache"]]
    assert len(blocks) == 1, (site, len(blocks))
    over["ocean"]["sites"] = blocks
    return MarlinConfig(**_deep_merge(deepcopy(base), over))


def patch_ood(ocean, est_scale: float, water_scale: float) -> None:
    """Scale the estimate error and the departure of the water from the median profile after every draw of an episode."""
    import numpy as np

    def rms(a) -> float:
        return float(np.sqrt(np.mean(np.square(a))))

    for site in ocean._sites:
        orig = site.resample_ssp

        def resample(seed=None, site=site, orig=orig):
            orig(seed)
            c, o = site.sound_speeds, site._observed_field
            assert o is not None and o.shape == c.shape, "the stress test needs the field estimate (observed_profile = volume)"
            med = np.asarray(site._median_profile, dtype=np.float64)
            err = o - c
            c2 = med + water_scale * (c - med)
            o2 = c2 + est_scale * err
            site.sound_speeds, site._observed_field = c2, o2
            site._conditioning_profile = o2.mean(axis=(0, 1))
            site.last_draw = {**site.last_draw, "ood_est_scale": est_scale, "ood_water_scale": water_scale,
                              "ood_est_rms": rms(o2 - c2), "ood_water_rms": rms(c2 - med),
                              "benchmark_est_rms": rms(err), "benchmark_water_rms": rms(c - med),
                              "c_min": float(c2.min()), "c_max": float(c2.max())}
            site._build_interpolators()
            site.bump_field_version()

        site.resample_ssp = resample


class Classifier:
    def __init__(self, path: str):
        import numpy as np
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}

    def site(self, obs) -> str:
        import numpy as np
        z = self.z
        h = np.maximum(((np.asarray(obs, dtype=np.float64) - z["mu"]) / z["sd"]) @ z["W1"] + z["b1"], 0.0)
        return SITES[int(np.argmax(h @ z["W2"] + z["b2"]))]


def run_chunk(job: dict) -> list[dict]:
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))
    import gymnasium as gym
    import numpy as np
    import torch
    import marlin  # noqa: F401
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    site = job["site"]
    collect = job.get("collect", False)
    cfg = train_config(site) if collect else B.site_config(site, "ch6")
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    ood = job["est_scale"] != 1.0 or job["water_scale"] != 1.0
    if ood:
        patch_ood(inner.ocean, job["est_scale"], job["water_scale"])
    s_idx = SITES.index(site)
    out = []
    if collect:
        rng = np.random.default_rng(COLLECT_SEED_BASE + s_idx)
        for ep in job["episodes"]:
            obs, _ = env.reset(seed=COLLECT_SEED_BASE + 1000 * s_idx + ep)
            out.append({"site": site, "episode": ep, "step": 0, "obs": [float(v) for v in obs]})
            for k in range(1, 4):
                obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
                if term or trunc:
                    break
                out.append({"site": site, "episode": ep, "step": k, "obs": [float(v) for v in obs]})
        env.close()
        return out

    models, clf = {}, None

    def model_of(name: str):
        if name not in models:
            path = job["model"] if job["model"] else str(Path(job["experts"]) / f"{name}.zip")
            models[name] = PPO.load(path, device="cpu")
            assert tuple(models[name].observation_space.shape) == tuple(env.observation_space.shape)
        return models[name]

    if job["route"] not in (None, "own"):
        clf = Classifier(job["route"])
    for ep in job["episodes"]:
        t0 = time.time()
        seed = SEED_BASE + 1000 * s_idx + ep
        obs, _ = env.reset(seed=seed)
        start = [float(v) for v in inner.platform.position[:3]]
        src = [float(v) for v in inner.source.position[:3]]
        draw = dict(inner.ocean._sites[0].last_draw)
        routed = clf.site(obs) if clf is not None else site
        model = model_of("all" if job["model"] else routed)
        pos, snr = [start], []
        ok, reason, steps = False, "", 0
        while steps < MAX_STEPS:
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
               "x_size": float(inner.ocean.x_size), "y_size": float(inner.ocean.y_size), "elapsed_s": time.time() - t0}
        if job["experts"]:
            rec["routed_to"] = routed
        if not ood:      # the stress-test records carry no tracks
            rec["pos"] = [[round(v, 1) for v in q] for q in pos]
            rec["snr"] = [round(v, 2) for v in snr]
        out.append(rec)
        print(f"{job['label']} {site} ep {ep}: {'captured' if ok else reason or 'timeout'} in {steps} steps"
              f"{'' if routed == site else ' (routed to ' + routed + ')'}, {time.time() - t0:.1f}s", flush=True)
    env.close()
    return out


def build_experts_at(exp: str, seed: int, dest: Path, at_stage_steps: int) -> int:
    """As build_experts, with the saved checkpoint nearest to at_stage_steps steps into the last stage of each run."""
    import re

    dest.mkdir(parents=True, exist_ok=True)
    src = {}
    for site in SITES:
        dirs = sorted(glob.glob(str(T7 / f"*/results_cur5/{exp}_{site}/seed_{seed}/stage_*")), key=os.path.getmtime)
        assert dirs, f"no synced stage directory for {exp}_{site} seed {seed}"
        last = max(int(Path(p).name.split("_")[1]) for p in dirs)
        # the last stage of the run; a synced copy of the run on another node that holds no checkpoints is passed over
        cand = [Path(p) for p in dirs if int(Path(p).name.split("_")[1]) == last and any(Path(p).glob("checkpoints/ckpt_*_steps.zip"))]
        assert cand, f"no checkpoints in the last stage of {exp}_{site} seed {seed}"
        d = cand[-1]                                                                    # the latest modified
        state = json.loads((d / "stage_state.json").read_text())
        start = int(state["stage_start_timesteps"])

        def steps(p: Path) -> int:
            return int(re.search(r"ckpt_(\d+)_steps", p.name).group(1))

        cks = sorted(d.glob("checkpoints/ckpt_*_steps.zip"), key=lambda p: (abs(steps(p) - start - at_stage_steps), steps(p)))
        f = cks[0]
        assert steps(f) > start, (f, start)
        shutil.copy2(f, dest / f"{site}.zip")
        src[site] = {"source": str(f), "stage": d.name, "completed": bool(state.get("completed")),
                     "stage_start_timesteps": start, "global_step": steps(f), "stage_step": steps(f) - start,
                     "requested_stage_step": at_stage_steps, "stage_steps_used_by_the_run": state.get("timesteps_used"),
                     "stage_directories_with_checkpoints": [str(c) for c in cand]}
        print(f"  {site:14s} {steps(f) - start:>10d} stage steps  {f}")
    (dest / "sources.json").write_text(json.dumps({"experiment": exp, "seed": seed, "copied": time.strftime("%FT%TZ", time.gmtime()),
                                                   "at_stage_steps": at_stage_steps, "sites": src}, indent=1))
    return 0


def build_experts(exp: str, seed: int, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    src = {}
    for site in SITES:
        dirs = sorted(glob.glob(str(T7 / f"*/results_cur5/{exp}_{site}/seed_{seed}/stage_*")), key=os.path.getmtime)
        assert dirs, f"no synced stage directory for {exp}_{site} seed {seed}"
        d = Path(sorted(dirs, key=lambda p: int(Path(p).name.split("_")[1]))[-1])       # the last stage of the run
        state = json.loads((d / "stage_state.json").read_text()) if (d / "stage_state.json").exists() else {}
        if (d / "model.zip").exists() and state.get("completed"):
            f = d / "model.zip"
        else:
            cks = sorted(d.glob("checkpoints/ckpt_*_steps.zip"), key=os.path.getmtime)
            assert cks, f"no checkpoint in {d}"
            f = cks[-1]
        shutil.copy2(f, dest / f"{site}.zip")
        prog = json.loads((d / "progress.json").read_text()) if (d / "progress.json").exists() else {}
        src[site] = {"source": str(f), "stage": d.name, "completed": bool(state.get("completed")),
                     "global_step": prog.get("global_step"), "stage_step": prog.get("stage_step")}
        print(f"  {site:14s} {f}")
    (dest / "sources.json").write_text(json.dumps({"experiment": exp, "seed": seed, "copied": time.strftime("%FT%TZ", time.gmtime()),
                                                   "sites": src}, indent=1))
    return 0


def fit(npz: str, out: str) -> int:
    import numpy as np
    import torch

    z = np.load(npz)
    X, y, ep = z["X"].astype(np.float64), z["y"], z["episode"]
    test = ep % 5 == 0                                   # every fifth training-set episode is kept out of the fit
    mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-6
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, len(SITES)))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    tr = torch.tensor(~test)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(Xt[tr]), yt[tr]).backward()
        opt.step()
    with torch.no_grad():
        pred = net(Xt).argmax(1).numpy()
    acc_tr, acc_te = float((pred[~test] == y[~test]).mean()), float((pred[test] == y[test]).mean())
    np.savez(out, mu=mu, sd=sd, W1=net[0].weight.detach().numpy().T.astype(np.float64), b1=net[0].bias.detach().numpy().astype(np.float64),
             W2=net[2].weight.detach().numpy().T.astype(np.float64), b2=net[2].bias.detach().numpy().astype(np.float64))
    Path(out).with_suffix(".json").write_text(json.dumps({
        "data": npz, "observations": int(len(y)), "fit_accuracy": acc_tr, "kept_out_accuracy": acc_te, "kept_out_observations": int(test.sum()),
        "network": "146 inputs, 64 hidden units (ReLU), 9 sites; Adam, learning rate 3e-3, 300 full-batch epochs; inputs standardised",
        "source": "training-set Stage 4a environments of cur5_s4a.json, first observation and three steps of random actions"}, indent=1))
    print(f"site classifier: fit accuracy {acc_tr:.3f}, kept-out training-set accuracy {acc_te:.3f} ({int(test.sum())} observations); wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--experts")
    ap.add_argument("--route", default=None, help="own, or the site classifier (.npz)")
    ap.add_argument("--label")
    ap.add_argument("--est-scale", type=float, default=1.0)
    ap.add_argument("--water-scale", type=float, default=1.0)
    ap.add_argument("--sites", default="all")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--build-experts")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dest")
    ap.add_argument("--at-stage-steps", type=int, default=None, help="with --build-experts: the checkpoint nearest to this many stage steps")
    ap.add_argument("--collect")
    ap.add_argument("--fit")
    ap.add_argument("--classifier")
    a = ap.parse_args()
    if a.build_experts and a.at_stage_steps is not None:
        return build_experts_at(a.build_experts, a.seed, Path(a.dest), a.at_stage_steps)
    if a.build_experts:
        return build_experts(a.build_experts, a.seed, Path(a.dest))
    if a.fit:
        return fit(a.fit, a.classifier)
    sites = SITES if a.sites == "all" else a.sites.split(",")
    base = {"model": str(Path(a.model).resolve()) if a.model else None, "experts": str(Path(a.experts).resolve()) if a.experts else None,
            "route": a.route if a.route in (None, "own") else str(Path(a.route).resolve()), "label": a.label or "collect",
            "est_scale": a.est_scale, "water_scale": a.water_scale}
    if a.collect:
        import numpy as np
        jobs = [{**base, "site": s, "collect": True, "episodes": list(range(i, min(i + a.chunk, a.episodes)))}
                for s in sites for i in range(0, a.episodes, a.chunk)]
        rows = []
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for recs in pool.imap_unordered(run_chunk, jobs):
                rows += recs
        np.savez(a.collect, X=np.asarray([r["obs"] for r in rows]), y=np.asarray([SITES.index(r["site"]) for r in rows]),
                 episode=np.asarray([r["episode"] for r in rows]), step=np.asarray([r["step"] for r in rows]))
        print(f"collected {len(rows)} observations, wrote {a.collect}")
        return 0
    assert bool(a.model) != bool(a.experts) and a.label, "one of --model and --experts, and --label"
    assert not a.experts or a.route, "--experts needs --route"
    ood = a.est_scale != 1.0 or a.water_scale != 1.0
    out = Path(a.out) if a.out else (OUT_OOD if ood else B.OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"{a.label}__est{a.est_scale:g}_water{a.water_scale:g}.json" if ood else f"{a.label}__ch6.json")
    done = {}
    if path.exists():
        for r in json.loads(path.read_text())["episodes"]:
            done[(r["site"], r["episode"])] = r
    jobs = []
    for site in sites:
        todo = [e for e in range(a.episodes) if (site, e) not in done]
        jobs += [{**base, "site": site, "episodes": todo[i: i + a.chunk]} for i in range(0, len(todo), a.chunk)]
    t0 = time.time()

    def save():
        recs = sorted(done.values(), key=lambda r: (SITES.index(r["site"]), r["episode"]))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"label": a.label, "method": None, "model": base["model"], "experts": base["experts"], "route": base["route"],
                                   "observed": "ch6", "est_scale": a.est_scale, "water_scale": a.water_scale,
                                   "environment": "cur5_s4a.json stage 4 with held-out pools (_eval_tb, _ch6_volume_eval_my)",
                                   "blind_stub": False, "seed_base": SEED_BASE, "max_steps": MAX_STEPS, "params": None, "episodes": recs}))
        tmp.replace(path)

    if jobs:
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for recs in pool.imap_unordered(run_chunk, jobs):
                for r in recs:
                    done[(r["site"], r["episode"])] = r
                save()
    save()
    n, k = len(done), sum(r["success"] for r in done.values())
    wrong = sum(r.get("routed_to", r["site"]) != r["site"] for r in done.values())
    print(f"{a.label}: {k}/{n} captured, {wrong} routed to another site, {time.time() - t0:.0f}s, wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
