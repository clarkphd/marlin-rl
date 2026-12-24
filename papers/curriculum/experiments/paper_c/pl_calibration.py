#!/usr/bin/env python
"""Acoustic significance calibration (sigma_PL) at the task geometry.

Solves the Cached-setting 15 Hz PE field once per profile of a site's ensemble
block at a fixed source position (the S1 fixed source, 30 km, 30 km, 500 m, so the
radial runs to the far corner at 42 km) on the same environment the training
stages use (paper_b env_config_atl3.json + the site's mismatch-ocean block, flat
seabed). Every pair of profiles then gives a field difference |dPL| on the PE
grid and a profile difference sigma_dc = std_z[c_i(z) - c_j(z)].

Reported (output/pl_calibration_<site>_<block>.json):
  * per pair: sigma_dc (full 5720 m column, water column, upper 200 m), field mean,
    field median, 90th percentile and maximum of |dPL| for ranges >= r_min;
  * exceedance P(field-mean |dPL| > threshold) in sigma_dc bins with Wilson 95 % bands;
  * sigma_PL: the sigma_dc at which the exceedance crosses one half, from a logistic
    fit over all pairs, with a profile-level bootstrap interval (resampling profiles,
    not pairs, because pairs share profiles), and from a random subsample of
    --n-pairs pairs (the protocol of RUN_PLAN.md) with a pair bootstrap.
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
log = logging.getLogger("paper_c.pl")


def build_env(site: str, scale: float = 1.0):
    from build_v32_configs import atl3_ocean, cached_pe
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    ocean = atl3_ocean(scale) if site == "atl3" else sites.ocean_block(site, scale)
    cfg = load_config(str(sites.REPO / "experiments" / "paper_b" / "env_config_atl3.json"), overrides=cached_pe(ocean))
    return MarlinEnv(cfg), ocean


def solve_fields(env, profiles: np.ndarray, freq: float, source_xy, source_depth: float, receiver_depth: float):
    oc = env.ocean
    fields, t_solve = [], []
    for k, prof in enumerate(profiles):
        oc._set_range_independent_field(prof)
        oc._build_interpolators()
        oc.bump_field_version()
        t0 = time.time()
        res = env._cached_prop.precompute(freq, tuple(source_xy), source_depth, receiver_depth)
        t_solve.append(time.time() - t0)
        fields.append(np.asarray(res.pl_grid, dtype=np.float32))
        if k % 20 == 0:
            log.info("field %d/%d  %.2fs", k + 1, len(profiles), t_solve[-1])
    return np.stack(fields), np.asarray(res.ranges, dtype=float), np.asarray(res.depths, dtype=float), float(np.mean(t_solve))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


def logistic_fit(x: np.ndarray, y: np.ndarray, n_iter: int = 50) -> tuple[float, float]:
    """IRLS for P(y=1) = sigmoid(b0 + b1 x). Returns (b0, b1)."""
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(n_iter):
        eta = X @ b
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        w = p * (1 - p) + 1e-9
        z = eta + (y - p) / w
        try:
            b_new = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ z)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(b_new - b)) < 1e-8:
            b = b_new
            break
        b = b_new
    return float(b[0]), float(b[1])


def sigma50(x: np.ndarray, y: np.ndarray) -> float:
    """sigma at which the logistic fit crosses one half; nan when y is constant or the fit is degenerate."""
    if y.sum() == 0 or y.sum() == y.size:
        return float("nan")
    b0, b1 = logistic_fit(x, y)
    s = -b0 / b1 if b1 > 0 else float("nan")
    return float(s) if np.isfinite(s) and x.min() - 5 < s < x.max() + 5 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="atl3", choices=sorted(sites.SITES))
    ap.add_argument("--block", default="train", choices=["train", "eval", "full"])
    ap.add_argument("--freq", type=float, default=15.0)
    ap.add_argument("--source-xy", type=float, nargs=2, default=[30000.0, 30000.0])
    ap.add_argument("--source-depth", type=float, default=500.0)
    ap.add_argument("--receiver-depth", type=float, default=100.0)
    ap.add_argument("--r-min", type=float, default=1000.0, help="exclude the near field below this range (m)")
    ap.add_argument("--threshold-db", type=float, default=6.0)
    ap.add_argument("--bin-width", type=float, default=0.25)
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--platform-depth", type=float, default=100.0, help="constant platform depth of the v32 task (m)")
    ap.add_argument("--source-level-db", type=float, default=190.0)
    ap.add_argument("--noise-level-db", type=float, default=90.0)
    ap.add_argument("--detection-threshold-db", type=float, default=10.0)
    args = ap.parse_args()

    site = sites.SITES[args.site]
    pool_path = Path(site[{"train": "pool_train", "eval": "pool_eval", "full": "pool_full"}[args.block]])
    d = np.load(pool_path)
    profiles, depths_c = d["profiles"], d["depths"]
    n = profiles.shape[0]
    log.info("site %s block %s: %d profiles from %s", args.site, args.block, n, pool_path)

    env, ocean_cfg = build_env(args.site, 1.0)
    water_depth = float(ocean_cfg["bathymetry"]["depth_m"])
    fields_path = sites.CACHE / f"pl_fields_{args.site}_{args.block}_{args.freq:g}hz.npz"
    if fields_path.exists():
        f = np.load(fields_path)
        fields, ranges, depths_pe, t_mean = f["fields"], f["ranges"], f["depths"], float(f["t_solve_mean_s"])
        log.info("loaded %s", fields_path)
    else:
        t0 = time.time()
        fields, ranges, depths_pe, t_mean = solve_fields(env, profiles, args.freq, args.source_xy, args.source_depth, args.receiver_depth)
        np.savez(fields_path, fields=fields, ranges=ranges, depths=depths_pe, t_solve_mean_s=t_mean,
                 source_xy=np.array(args.source_xy), source_depth=args.source_depth, freq=args.freq)
        log.info("solved %d fields in %.1fs (mean %.3fs), wrote %s", n, time.time() - t0, t_mean, fields_path)
    env.close()

    rmask = ranges >= args.r_min
    zmask = depths_pe <= water_depth
    F = fields[:, rmask][:, :, zmask].astype(np.float64)
    iu, ju = np.triu_indices(n, k=1)
    n_pairs_all = iu.size
    log.info("%d pairs on a %d x %d grid (r >= %.0f m, z <= %.0f m)", n_pairs_all, F.shape[1], F.shape[2], args.r_min, water_depth)

    dev_full = profiles[iu] - profiles[ju]
    sig_full = dev_full.std(axis=1)
    sig_water = dev_full[:, depths_c <= water_depth].std(axis=1)
    sig_200 = dev_full[:, depths_c <= 200.0].std(axis=1)
    rms_full = np.sqrt((dev_full**2).mean(axis=1))

    zp = depths_pe[zmask]
    iz_plat = int(np.argmin(np.abs(zp - args.platform_depth)))
    pl_detect = args.source_level_db - args.noise_level_db - args.detection_threshold_db  # PL at which SNR = threshold
    mean_d = np.empty(n_pairs_all); med_d = np.empty(n_pairs_all); p90_d = np.empty(n_pairs_all); max_d = np.empty(n_pairs_all)
    line_d = np.empty(n_pairs_all); line_max = np.empty(n_pairs_all); frac6 = np.empty(n_pairs_all); flip = np.empty(n_pairs_all)
    line_flip = np.empty(n_pairs_all)
    det = F < pl_detect
    chunk = 200
    for s in range(0, n_pairs_all, chunk):
        sl = slice(s, min(s + chunk, n_pairs_all))
        A, B = F[iu[sl]], F[ju[sl]]
        dd3 = np.abs(A - B)
        dd = dd3.reshape(sl.stop - sl.start, -1)
        mean_d[sl] = dd.mean(axis=1); med_d[sl] = np.median(dd, axis=1)
        p90_d[sl] = np.percentile(dd, 90, axis=1); max_d[sl] = dd.max(axis=1)
        frac6[sl] = (dd > args.threshold_db).mean(axis=1)
        line_d[sl] = dd3[:, :, iz_plat].mean(axis=1); line_max[sl] = dd3[:, :, iz_plat].max(axis=1)
        fl = det[iu[sl]] ^ det[ju[sl]]
        flip[sl] = fl.reshape(sl.stop - sl.start, -1).mean(axis=1)
        line_flip[sl] = fl[:, :, iz_plat].mean(axis=1)
    exceed = mean_d > args.threshold_db
    np.savez(sites.CACHE / f"pl_pairs_{args.site}_{args.block}_{args.freq:g}hz.npz", i=iu, j=ju, sigma_dc_full=sig_full,
             sigma_dc_water=sig_water, sigma_dc_200=sig_200, rms_dc_full=rms_full, mean_dpl=mean_d, median_dpl=med_d,
             p90_dpl=p90_d, max_dpl=max_d, line_mean_dpl=line_d, line_max_dpl=line_max, frac_cells_over_threshold=frac6,
             detection_flip_fraction=flip, line_detection_flip_fraction=line_flip)

    rng = np.random.default_rng(args.seed)

    def summary(x: np.ndarray, label: str, exceed: np.ndarray = exceed) -> dict:
        edges = np.arange(0.0, x.max() + args.bin_width, args.bin_width)
        bins = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x >= a) & (x < b)
            k, nn = int(exceed[m].sum()), int(m.sum())
            lo, hi = wilson(k, nn)
            bins.append({"lo": float(a), "hi": float(b), "n": nn, "n_exceed": k, "frac": (k / nn if nn else None),
                         "wilson95": [lo, hi], "median_mean_dpl_db": (float(np.median(mean_d[m])) if nn else None)})
        fr = np.array([b["frac"] if b["frac"] is not None else np.nan for b in bins])
        mid = np.array([0.5 * (b["lo"] + b["hi"]) for b in bins])
        cross = next((float(np.interp(0.5, [fr[i - 1], fr[i]], [mid[i - 1], mid[i]])) for i in range(1, len(fr))
                      if np.isfinite(fr[i - 1]) and np.isfinite(fr[i]) and fr[i - 1] < 0.5 <= fr[i]), None)
        # all pairs: logistic fit with a profile-level bootstrap
        s50_all = sigma50(x, exceed.astype(float))
        boots = []
        for _ in range(args.n_boot):
            keep = np.zeros(n, bool); keep[rng.integers(0, n, n)] = True
            m = keep[iu] & keep[ju]
            if m.sum() > 20 and 0 < exceed[m].mean() < 1:
                boots.append(sigma50(x[m], exceed[m].astype(float)))
        boots = np.array([b for b in boots if np.isfinite(b)])
        if exceed.sum() == 0:
            return {"sigma_definition": label, "sigma_dc_range_m_s": [float(x.min()), float(x.max())], "bins": bins,
                    "binned_crossing_m_s": None, "all_pairs": {"n_pairs": int(n_pairs_all), "sigma50_m_s": None,
                    "note": "no pair exceeds the threshold: sigma50 lies beyond the ensemble's sigma_dc range"}}
        # protocol subsample: n_pairs random pairs, pair bootstrap
        sub = rng.choice(n_pairs_all, size=min(args.n_pairs, n_pairs_all), replace=False)
        s50_sub = sigma50(x[sub], exceed[sub].astype(float))
        bsub = []
        for _ in range(args.n_boot):
            r = rng.choice(sub, size=sub.size, replace=True)
            if 0 < exceed[r].mean() < 1:
                bsub.append(sigma50(x[r], exceed[r].astype(float)))
        bsub = np.array([b for b in bsub if np.isfinite(b)])
        return {
            "sigma_definition": label,
            "sigma_dc_range_m_s": [float(x.min()), float(x.max())],
            "bins": bins,
            "binned_crossing_m_s": cross,
            "all_pairs": {"n_pairs": int(n_pairs_all), "sigma50_m_s": s50_all,
                          "profile_bootstrap95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots.size else None,
                          "n_boot_ok": int(boots.size)},
            "subsample": {"n_pairs": int(sub.size), "sigma50_m_s": s50_sub,
                          "pair_bootstrap95": [float(np.percentile(bsub, 2.5)), float(np.percentile(bsub, 97.5))] if bsub.size else None,
                          "n_boot_ok": int(bsub.size)},
        }

    out = {
        "site": args.site, "block": args.block, "pool": str(pool_path), "n_profiles": int(n),
        "geometry": {"freq_hz": args.freq, "source_xy_m": args.source_xy, "source_depth_m": args.source_depth,
                     "radial_length_m": float(ranges[-1]), "dr_m": float(ranges[1] - ranges[0]), "dz_m": float(depths_pe[1] - depths_pe[0]),
                     "water_depth_m": water_depth, "r_min_m": args.r_min, "grid_cells_used": int(F.shape[1] * F.shape[2]),
                     "mean_solve_s": t_mean},
        "threshold_db": args.threshold_db,
        "field_difference_db": {
            "exceedance_fraction_all_pairs": float(exceed.mean()),
            "median_over_pairs_of_field_median_dpl": float(np.median(med_d)),
            "median_over_pairs_of_field_mean_dpl": float(np.median(mean_d)),
            "iqr_field_median_dpl": [float(np.percentile(med_d, 25)), float(np.percentile(med_d, 75))],
            "max_local_dpl_any_pair": float(max_d.max()),
            "median_over_pairs_of_max_dpl": float(np.median(max_d)),
            "median_over_pairs_of_p90_dpl": float(np.median(p90_d)),
        },
        "ensemble_spread_m_s": {"full_column_about_median": float(np.std(profiles - np.median(profiles, axis=0))),
                                "pairwise_sigma_dc_full_median": float(np.median(sig_full)),
                                "pairwise_sigma_dc_200_median": float(np.median(sig_200))},
        "task_relevant_differences": {
            "platform_depth_m": float(zp[iz_plat]), "pl_detect_db": pl_detect,
            "line_mean_dpl_at_platform_depth": {"median": float(np.median(line_d)), "p90": float(np.percentile(line_d, 90)), "max": float(line_d.max()),
                                                "frac_pairs_over_threshold": float(np.mean(line_d > args.threshold_db))},
            "line_max_dpl_at_platform_depth": {"median": float(np.median(line_max)), "p90": float(np.percentile(line_max, 90))},
            "fraction_of_cells_over_threshold": {"median": float(np.median(frac6)), "p90": float(np.percentile(frac6, 90)), "max": float(frac6.max())},
            "detection_flip_fraction_field": {"median": float(np.median(flip)), "p90": float(np.percentile(flip, 90)), "max": float(flip.max())},
            "detection_flip_fraction_platform_line": {"median": float(np.median(line_flip)), "p90": float(np.percentile(line_flip, 90)), "max": float(line_flip.max())},
            "detectable_fraction_of_field_per_profile": {"median": float(np.median(det.mean(axis=(1, 2)))), "min": float(det.mean(axis=(1, 2)).min()), "max": float(det.mean(axis=(1, 2)).max())},
        },
        "by_sigma_full_column": summary(sig_full, "std over 0-5720 m of c_i - c_j"),
        "by_sigma_upper_200m_line_mean_criterion": summary(sig_200, "std over 0-200 m; exceed = line-mean |dPL| at platform depth > threshold", line_d > args.threshold_db),
        "by_sigma_upper_200m_cellfrac_criterion": summary(sig_200, "std over 0-200 m; exceed = more than 10 % of cells change by > threshold", frac6 > 0.10),
        "by_sigma_upper_200m_flip_criterion": summary(sig_200, "std over 0-200 m; exceed = detection status flips on > 5 % of the field", flip > 0.05),
        "by_sigma_water_column": summary(sig_water, f"std over 0-{water_depth:.0f} m of c_i - c_j"),
        "by_sigma_upper_200m": summary(sig_200, "std over 0-200 m of c_i - c_j"),
    }
    (HERE / "output").mkdir(exist_ok=True)
    path = HERE / "output" / f"pl_calibration_{args.site}_{args.block}_{args.freq:g}hz.json"
    path.write_text(json.dumps(out, indent=2))

    fd = out["field_difference_db"]
    print(f"\n{args.site}/{args.block} {args.freq:g} Hz, {n} profiles, {n_pairs_all} pairs, solve {t_mean:.3f}s")
    print(f"  exceedance P(mean|dPL| > {args.threshold_db:g} dB) over all pairs: {fd['exceedance_fraction_all_pairs']:.3f}")
    print(f"  field-median |dPL|: median over pairs {fd['median_over_pairs_of_field_median_dpl']:.2f} dB, "
          f"IQR {fd['iqr_field_median_dpl'][0]:.2f}-{fd['iqr_field_median_dpl'][1]:.2f}; max local |dPL| {fd['max_local_dpl_any_pair']:.1f} dB")
    tr = out["task_relevant_differences"]
    print(f"  platform line ({tr['platform_depth_m']:.0f} m): line-mean |dPL| median {tr['line_mean_dpl_at_platform_depth']['median']:.2f} dB, p90 {tr['line_mean_dpl_at_platform_depth']['p90']:.2f}, "
          f"max {tr['line_mean_dpl_at_platform_depth']['max']:.2f}; pairs over {args.threshold_db:g} dB: {tr['line_mean_dpl_at_platform_depth']['frac_pairs_over_threshold']:.3f}")
    print(f"  cells changed by > {args.threshold_db:g} dB: median {tr['fraction_of_cells_over_threshold']['median']:.3f} p90 {tr['fraction_of_cells_over_threshold']['p90']:.3f} max {tr['fraction_of_cells_over_threshold']['max']:.3f}")
    print(f"  detection flips (PL {tr['pl_detect_db']:.0f} dB): field median {tr['detection_flip_fraction_field']['median']:.3f} p90 {tr['detection_flip_fraction_field']['p90']:.3f} max {tr['detection_flip_fraction_field']['max']:.3f}; "
          f"platform line median {tr['detection_flip_fraction_platform_line']['median']:.3f} p90 {tr['detection_flip_fraction_platform_line']['p90']:.3f}; detectable fraction per profile {tr['detectable_fraction_of_field_per_profile']['min']:.3f}-{tr['detectable_fraction_of_field_per_profile']['max']:.3f}")
    for key in ("by_sigma_full_column", "by_sigma_water_column", "by_sigma_upper_200m", "by_sigma_upper_200m_line_mean_criterion",
                "by_sigma_upper_200m_cellfrac_criterion", "by_sigma_upper_200m_flip_criterion"):
        r = out[key]
        ap_ = r["all_pairs"]
        if ap_.get("sigma50_m_s") is None:
            print(f"  [{r['sigma_definition']}] sigma_dc range {r['sigma_dc_range_m_s'][0]:.2f}-{r['sigma_dc_range_m_s'][1]:.2f}; {ap_.get('note')}")
            continue
        print(f"  [{r['sigma_definition']}] sigma_dc range {r['sigma_dc_range_m_s'][0]:.2f}-{r['sigma_dc_range_m_s'][1]:.2f}; "
              f"sigma50 all-pairs {ap_['sigma50_m_s']} CI {ap_['profile_bootstrap95']}; "
              f"subsample({r['subsample']['n_pairs']}) {r['subsample']['sigma50_m_s']} CI {r['subsample']['pair_bootstrap95']}; "
              f"binned crossing {r['binned_crossing_m_s']}")
        for b in r["bins"]:
            if b["n"]:
                print(f"     {b['lo']:.2f}-{b['hi']:.2f}: n={b['n']:5d} exceed={b['frac']:.2f} [{b['wilson95'][0]:.2f},{b['wilson95'][1]:.2f}] median mean|dPL|={b['median_mean_dpl_db']:.2f} dB")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
