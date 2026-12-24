#!/usr/bin/env python
"""Success against the realised mismatch of each evaluation episode.

For every evaluation cell named, each episode's true profile and observed estimate (recorded as pool indices in
``profile_draw``) give the realised deviation sigma_200 (std over the upper 200 m of true minus estimate) and, from
the cached propagation-loss fields of the site's held-out pool at the chosen frequency and source level, the fraction
of the field on which detection flips between the two profiles. Episodes are binned on both and success per bin is
reported with Wilson intervals, per cell and pooled over the cells of a group (e.g. all ages of one policy).

  robustness_curve.py --site celtic_sea --freq 50 --source-level-db 170 --labels s44_SHLAG_celtic_sea_50hz_sl170_lag90 ...
      [--group NAME=label1,label2 ...] [--out output/robustness_<site>_<freq>hz.json]

The held-out fields are solved once per (site, frequency) and cached as cache/pl_fields_<site>_eval_<freq>hz.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_b" / "configs"))
import sites  # noqa: E402

GEOM = {"atl3": (500.0, 100.0), "ne_pacific": (500.0, 100.0), "indian_ocean": (500.0, 100.0),
        "celtic_sea": (60.0, 30.0), "nw_australia": (50.0, 25.0), "grand_banks": (35.0, 17.0)}
SIG_BINS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 100.0]
FLIP_BINS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def eval_fields(site: str, freq: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = sites.CACHE / f"pl_fields_{site}_eval_{freq:g}hz.npz"
    if path.exists():
        f = np.load(path); return f["fields"], f["ranges"], f["depths"]
    from pl_calibration import build_env, solve_fields
    pool = np.load(sites.SITES[site]["pool_eval"])
    env, _ = build_env(site)
    sd, rd = GEOM[site]
    fields, ranges, depths, t = solve_fields(env, pool["profiles"], freq, (30000.0, 30000.0), sd, rd)
    np.savez(path, fields=fields, ranges=ranges, depths=depths, t_solve_mean_s=t)
    print(f"solved {len(fields)} held-out fields for {site} at {freq:g} Hz, {t:.3f} s each -> {path}")
    return fields, ranges, depths


def binned(sig: np.ndarray, ok: np.ndarray, edges: list[float]) -> list[dict]:
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sig >= lo) & (sig < hi)
        n, k = int(m.sum()), int(ok[m].sum())
        out.append({"lo": lo, "hi": hi, "n": n, "k": k, "success": (k / n if n else None), "wilson95": list(wilson(k, n)) if n else None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=sorted(GEOM))
    ap.add_argument("--freq", type=float, default=15.0)
    ap.add_argument("--source-level-db", type=float, default=190.0)
    ap.add_argument("--noise-level-db", type=float, default=90.0)
    ap.add_argument("--detection-threshold-db", type=float, default=10.0)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--group", action="append", default=[], help="NAME=label1,label2,... pooled")
    ap.add_argument("--heldout-dir", type=Path, default=HERE / "output" / "heldout")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    pool = np.load(sites.SITES[args.site]["pool_eval"])
    prof, depths = pool["profiles"], pool["depths"]
    up = depths <= 200.0
    fields, ranges, zpe = eval_fields(args.site, args.freq)
    pl_detect = args.source_level_db - args.noise_level_db - args.detection_threshold_db
    det = fields < pl_detect
    rmask = ranges >= 1000.0
    per_label = {}
    for lab in args.labels:
        p = args.heldout_dir / f"{lab}.json"
        if not p.exists():
            print("missing", lab); continue
        d = json.loads(p.read_text())
        sig, flip, ok = [], [], []
        for e in d["episodes"]:
            dr = e.get("profile_draw") or {}
            ti, ei = dr.get("true_index"), dr.get("estimate_index")
            if ti is None:
                continue
            if dr.get("observed") == "true" or ei is None and dr.get("observed") in ("true", None):
                ei = ti
            if ei is None:  # median observed: the estimate is the training median, not a pool profile
                est = pool["median"] if "median" in pool.files else None
                s_ = float(np.std((prof[ti] - est)[up])) if est is not None else float("nan")
                fl = float("nan")
            else:
                s_ = float(np.std((prof[ti] - prof[ei])[up]))
                fl = float(np.mean(det[ti][rmask] != det[ei][rmask]))
            sig.append(s_); flip.append(fl); ok.append(bool(e["success"]))
        sig, flip, ok = np.asarray(sig), np.asarray(flip), np.asarray(ok)
        per_label[lab] = {"n": int(ok.size), "success": float(ok.mean()) if ok.size else None, "sigma200_mean": float(np.nanmean(sig)) if sig.size else None,
                          "flip_mean": float(np.nanmean(flip)) if flip.size else None, "by_sigma200": binned(sig, ok, SIG_BINS),
                          "by_flip": binned(np.nan_to_num(flip, nan=-1.0), ok, FLIP_BINS), "episodes": {"sigma200": sig.round(3).tolist(), "flip": np.round(flip, 4).tolist(), "success": ok.tolist()}}
        print(f"{lab}: n={ok.size} success={ok.mean() if ok.size else float('nan'):.3f} sigma200 mean={np.nanmean(sig) if sig.size else float('nan'):.2f} flip mean={np.nanmean(flip) if flip.size else float('nan'):.3f}")
        for b in per_label[lab]["by_flip"]:
            if b["n"]:
                print(f"    flip {b['lo']:.2f}-{b['hi']:.2f}: {b['k']}/{b['n']} = {b['success']:.2f}")
    groups = {}
    for g in args.group:
        name, labs = g.split("=", 1)
        labs = [l for l in labs.split(",") if l in per_label]
        sig = np.concatenate([np.asarray(per_label[l]["episodes"]["sigma200"]) for l in labs]) if labs else np.array([])
        flip = np.concatenate([np.asarray(per_label[l]["episodes"]["flip"], dtype=float) for l in labs]) if labs else np.array([])
        ok = np.concatenate([np.asarray(per_label[l]["episodes"]["success"]) for l in labs]) if labs else np.array([], dtype=bool)
        groups[name] = {"labels": labs, "n": int(ok.size), "by_sigma200": binned(sig, ok, SIG_BINS), "by_flip": binned(np.nan_to_num(flip, nan=-1.0), ok, FLIP_BINS)}
        print(f"group {name}: n={ok.size}")
        for b in groups[name]["by_flip"]:
            if b["n"]:
                print(f"    flip {b['lo']:.2f}-{b['hi']:.2f}: {b['k']}/{b['n']} = {b['success']:.2f}  [{b['wilson95'][0]:.2f}, {b['wilson95'][1]:.2f}]")
    out = args.out or (HERE / "output" / f"robustness_{args.site}_{args.freq:g}hz_sl{args.source_level_db:g}.json")
    out.write_text(json.dumps({"site": args.site, "freq_hz": args.freq, "source_level_db": args.source_level_db, "pl_detect_db": pl_detect,
                               "sigma_bins": SIG_BINS, "flip_bins": FLIP_BINS, "labels": per_label, "groups": groups}, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
