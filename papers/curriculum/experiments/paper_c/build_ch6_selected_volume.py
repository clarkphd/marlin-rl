#!/usr/bin/env python
"""Selected sets of estimate volumes for the range-dependent stages of Paper C (13 Nov 2026).

The water of a range-dependent episode is the 3-D CMEMS analysis field of a reference date (``<site>_field3d.npz``,
build_site_field3d.py). The estimate is the whole GLORYS12 reanalysis volume of another day, unmodified
(``<site>_ch6_volume_my.npz``, build_ch6_volume_my.py). For every reference date this script selects K days such that
the standardised difference u = (c_obs - c_true) / sigma_c(z), taken over every column and every native level with
water in the domain, follows N(0, 1) (``ch6_selection.select_histogram_matched``, as the profile sets of
build_ch6_selected.py: pre-filter rms(u) <= alpha, at most ``--n-candidates`` kept, overflow bins, polish).

Candidate days (the time-only rule of the profile sets): every day of the record before the first date of the training
block, and the days of the reference date's own block, without the reference date itself.

Outputs in experiments/paper_c/cache/ (copy both to the training worktree's cache):
  <site>_ch6_volume_<block>_my.npy   float32 (n_used, n_lat, n_lon, n_native): the selected volumes on the columns of
                                     the field file, every level filled as build_site_field3d.column_field fills the
                                     water (below a column's seabed the mean of the level over the columns of the
                                     region with water; below the deepest water the deepest value; land: the nearest
                                     water column). Read memory-mapped by MismatchOcean.
  <site>_ch6_volume_<block>_my.npz   sel (n_truth, K) rows of the .npy, truth_dates, used_dates, depth_native, lat, lon,
                                     per reference date the kept count and the statistics of u, attrs_json.

Usage: python experiments/paper_c/build_ch6_selected_volume.py --site atl3 [--block train eval]
"""
from __future__ import annotations

import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import paths  # noqa: E402

import argparse
import json
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
import sites  # noqa: E402

from marlin.ocean import ch6_selection as ch6  # noqa: E402

SEED = 20261113
SIGMA_FILE = HERE / "output" / "sigma_target_ch6.json"
#: the water of the range-dependent stages as installed for training
FIELD_DIR = HERE / "cache"
ALPHA = 2.5
POLISH = {"overflow": True, "polish_iters": 100000, "polish_tol": 1.0}


def stream(site: str, block: str, i: int, k: int) -> np.random.Generator:
    """Independent generator per (site, block, reference date, purpose): 0 candidate subsample, 1 selection."""
    return np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(site.encode()), 0 if block == "train" else 1, i, k]))


def fill_volume(c: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """(lat, lon, level) with NaN where the model has no water -> every level defined (see the module docstring)."""
    from scipy.ndimage import distance_transform_edt

    wet = np.isfinite(c)
    sel = inner if wet[inner].any() else np.ones(inner.shape, dtype=bool)
    n_wet = wet[sel].sum(axis=0)
    level_mean = np.where(wet[sel], c[sel], 0.0).sum(axis=0) / np.maximum(n_wet, 1)
    level_mean[n_wet == 0] = np.nan  # no water at this level
    ok = np.isfinite(level_mean)
    if int(ok.sum()) < 2:
        raise RuntimeError("fewer than two levels with water in the region")
    k = np.arange(level_mean.size)
    level_mean = np.interp(k, k[ok], level_mean[ok])  # held at the deepest level with water
    out = np.where(wet, c, level_mean[None, None, :])
    valid_col = wet.sum(axis=2) >= 2
    if not valid_col.all():
        _, (ii, jj) = distance_transform_edt(~valid_col, return_indices=True)
        out = out[ii, jj]
    return out.astype(np.float32)


def build(site: str, block: str, K: int, n_candidates: int, force: bool) -> dict | None:
    out_npz = HERE / "cache" / f"{site}_ch6_volume_{block}_my.npz"
    out_npy = HERE / "cache" / f"{site}_ch6_volume_{block}_my.npy"
    if out_npz.exists() and not force:
        print(f"[{site} {block}] {out_npz.name} exists, skipped", flush=True)
        return None
    vol_path = HERE / "cache" / f"{site}_ch6_volume_my.npz"
    f3_path = FIELD_DIR / f"{site}_field3d.npz"
    vol = np.load(vol_path, allow_pickle=False)
    f3 = np.load(f3_path, allow_pickle=False)
    sig = json.loads(SIGMA_FILE.read_text())[site]
    times = vol["times"].astype("datetime64[D]")
    depth = vol["depth"].astype(np.float64)
    ia = [int(np.argmin(np.abs(vol["lat"] - v))) for v in f3["lat"]]
    ja = [int(np.argmin(np.abs(vol["lon"] - v))) for v in f3["lon"]]
    offset = max(float(np.abs(vol["lat"][ia] - f3["lat"]).max()), float(np.abs(vol["lon"][ja] - f3["lon"]).max()))
    if offset > 1e-3:
        raise SystemExit(f"{site}: the record grid is {offset:.4f} deg from the field's columns")
    C = vol["c"][:, ia][:, :, ja]  # (day, lat, lon, level) on the columns of the field
    ny, nx, nz = C.shape[1:]
    mask = np.isfinite(C).all(axis=0)  # water on every day of the record
    Cf = C.reshape(C.shape[0], -1)[:, mask.ravel()]
    sc = np.interp(depth, np.asarray(sig["sigma_c_profile_m_s"]["depth_m"], float),
                   np.asarray(sig["sigma_c_profile_m_s"]["sigma_c"], float))
    scale = np.broadcast_to(sc, mask.shape)[mask]
    col_of = np.broadcast_to(np.arange(ny * nx).reshape(ny, nx, 1), mask.shape)[mask]
    cols = np.unique(col_of)
    region = sites.SITES[site]["region"]
    lat, lon = f3["lat"].astype(np.float64), f3["lon"].astype(np.float64)
    inner = ((lat >= region["lat_min"]) & (lat <= region["lat_max"]))[:, None] & \
            ((lon >= region["lon_min"]) & (lon <= region["lon_max"]))[None, :]

    pool_train = np.load(sites.SITES[site]["pool_train"], allow_pickle=False)
    pool = np.load(sites.SITES[site][f"pool_{block}"], allow_pickle=False)
    dates = [str(x)[:10] for x in pool["dates"]]
    f3_index = {str(x)[:10]: k for k, x in enumerate(f3["dates"])}
    zs = f3["depths"].astype(np.float64)
    F = f3["c"]
    t_hist = int(np.searchsorted(times, np.datetime64(str(pool_train["dates"][0])[:10])))
    t_lo = int(np.searchsorted(times, np.datetime64(dates[0])))
    t_hi = int(np.searchsorted(times, np.datetime64(dates[-1]), side="right")) - 1
    tt = np.arange(times.size)
    allowed = tt[(tt < t_hist) | ((tt >= t_lo) & (tt <= t_hi))]

    n = len(dates)
    sel_t = np.zeros((n, K), dtype=np.int64)
    stats = {k: np.zeros(n) for k in ("kept", "rms_u", "mean_u", "std_u", "col_rms_min", "col_rms_max",
                                      "std_volume_mean_u", "l1", "nearest_rms", "same_day_rms_u")}
    fallback = np.zeros(n, dtype=bool)
    prefilter_fallback = np.zeros(n, dtype=bool)
    t_start = time.time()
    for i, d in enumerate(dates):
        fa = F[f3_index[d]].astype(np.float64)  # (lat, lon, simulator depth): the water of the reference date
        tr = np.empty(mask.shape)
        for a in range(ny):
            for b in range(nx):
                tr[a, b] = np.interp(depth, zs, fa[a, b])
        truth = tr[mask]
        t0 = int(np.searchsorted(times, np.datetime64(d)))
        in_record = t0 < times.size and times[t0] == np.datetime64(d)
        al = allowed[allowed != t0] if in_record else allowed
        u = (Cf[al].astype(np.float64) - truth[None, :]) / scale[None, :]
        stat = np.sqrt((u**2).mean(axis=1))
        keep = np.flatnonzero(stat <= ALPHA)
        stats["kept"][i] = keep.size
        if keep.size < 2:  # no day within alpha: the nearest days stand in, and the set is flagged
            prefilter_fallback[i] = True
            keep = np.argsort(stat)[:max(K, 2)]
        if keep.size > n_candidates:
            keep = np.sort(stream(site, block, i, 0).choice(keep, size=n_candidates, replace=False))
        res = ch6.select_histogram_matched(u[keep], 1.0, K=K, rng=stream(site, block, i, 1), **POLISH)
        idx = keep[np.asarray(res.indices)]
        us = u[idx]
        sel_t[i] = al[idx]
        fallback[i] = bool(res.replacement_fallback)
        col_rms = np.array([np.sqrt((us[:, col_of == k] ** 2).mean()) for k in cols])
        stats["rms_u"][i] = np.sqrt((us**2).mean())
        stats["mean_u"][i] = us.mean()
        stats["std_u"][i] = us.std()
        stats["col_rms_min"][i], stats["col_rms_max"][i] = col_rms.min(), col_rms.max()
        stats["std_volume_mean_u"][i] = us.mean(axis=1).std()
        stats["l1"][i] = float(res.l1)
        stats["nearest_rms"][i] = stat.min()
        stats["same_day_rms_u"][i] = (np.sqrt((((Cf[t0].astype(np.float64) - truth) / scale) ** 2).mean())
                                      if in_record else np.nan)
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f"  [{site} {block}] {i + 1}/{n} reference dates, {time.time() - t_start:.0f} s", flush=True)

    used = np.unique(sel_t)
    row = {int(t): r for r, t in enumerate(used)}
    sel = np.vectorize(row.get)(sel_t).astype(np.int32)
    rec = np.stack([fill_volume(C[int(t)], inner) for t in used])
    if not np.isfinite(rec).all():
        raise SystemExit(f"{site} {block}: a filled volume is not finite")
    tmp = out_npy.with_suffix(".tmp.npy")
    np.save(tmp, rec)
    tmp.replace(out_npy)
    lag = (times[sel_t] - np.array(dates, dtype="datetime64[D]")[:, None]).astype(np.float64)
    ok3 = np.abs(stats["rms_u"] - 1.0) <= 0.03
    attrs = {
        "site": site, "block": block, "K": K, "alpha": ALPHA, "n_candidates": n_candidates, "seed": SEED,
        "sigma_target": float(sig["sigma_target_m_s"]), "selection": POLISH,
        "water": str(f3_path), "record": str(vol_path), "record_meta": json.loads(str(vol["meta_json"])),
        "candidate_rule": "days before the first training-block date and days of the block of the reference date",
        "first_training_date": str(pool_train["dates"][0])[:10], "block_dates": [dates[0], dates[-1]],
        "values_per_volume": int(mask.sum()), "columns": [int(ny), int(nx)], "columns_with_water": int(cols.size),
        "rms_u_all": float(np.sqrt((stats["rms_u"] ** 2).mean())), "mean_u_all": float(stats["mean_u"].mean()),
        "dates_within_3pct": int(ok3.sum()), "dates": int(n), "replacement_fallback": int(fallback.sum()),
        "prefilter_fallback": int(prefilter_fallback.sum()),
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    np.savez_compressed(
        out_npz, sel=sel, truth_dates=np.array(dates), used_dates=np.array([str(x) for x in times[used]]),
        depth_native=depth, lat=lat, lon=lon, water_mask=mask, sigma_c_native=sc, lag_days=lag.astype(np.float32),
        fallback=fallback, prefilter_fallback=prefilter_fallback, attrs_json=np.array(json.dumps(attrs)),
        **{f"stat_{k}": v for k, v in stats.items()},
    )
    print(f"[{site} {block}] {n} reference dates x K={K}, {used.size} volumes stored ({rec.nbytes / 1e6:.0f} MB), "
          f"kept {int(stats['kept'].min())} to {int(stats['kept'].max())}, rms u {stats['rms_u'].min():.3f} to "
          f"{stats['rms_u'].max():.3f}, within 3 % on {int(ok3.sum())} of {n}, mean u {stats['mean_u'].min():+.2f} to "
          f"{stats['mean_u'].max():+.2f}, fallback {int(fallback.sum())}, {time.time() - t_start:.0f} s", flush=True)
    return attrs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, nargs="+", choices=sorted(sites.SITES))
    ap.add_argument("--block", nargs="+", default=["train", "eval"], choices=["train", "eval"])
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--n-candidates", type=int, default=3000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for site in args.site:
        for block in args.block:
            build(site, block, args.K, args.n_candidates, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
