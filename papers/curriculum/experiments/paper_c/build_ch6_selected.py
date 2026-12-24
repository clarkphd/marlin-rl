#!/usr/bin/env python
"""Per-truth thesis chapter 6 selected sets for one Paper C site and block.

For every date of the site's training (``--block train``) or held-out (``--block eval``)
pool (sites.py, ``*_train_tb.npz`` / ``*_eval_tb.npz``), the truth is the 00:00 UTC
column at the nearest wet model cell to the site centre on its native CMEMS levels
(<site>_ch6_spacetime.npz). For each truth, ``marlin.ocean.ch6_selection``:

  * draws the chapter's candidate pool (dt bins -600..+600 d in 3 d steps truncated to the
    truth's own block, dx 0-60 km in 3 km steps, random bearing, the 1 deg box, nearest
    cell, interpolation onto the truth's native levels, np.std pre-filter at alpha *
    sigma_target, 3000 survivors in at most 50 rounds; land, the truth's own column and
    repeats excluded);
  * selects K = 200 candidates without replacement whose pooled per-depth mismatches
    match N(0, sigma_target^2) over 40 bins on +-4 sigma (greedy L1, strict swaps, 25
    restarts), with replacement when fewer than K candidates survive (flagged);
  * draws K random candidates without the pre-filter, the chapter's random baseline.

``--variant`` (default ``exact``, the chapter) switches on the corrections of
ch6_selection: A = overflow bins in the L1 objective, B = no extension below a
candidate's own column, C = RMS (offset-aware) pre-filter; ``AB``, ``ABC``, ``C`` etc.
``corrected`` (the construction used by the mismatch stages, 4 Nov 2026) is ABC on the
standardised mismatch u = (c_k - c_true) / sigma_c(z), with the published sigma_c of the site
on the truth's native levels (output/sigma_target_ch6.json): the RMS pre-filter keeps a
candidate with rms_z(u) <= 2.5, the histogram matches N(0, 1), and a second-moment polish
(at most 100000 swaps, L1 within twice its minimum) brings the set's mean u^2 to 1.
Its acceptance is the per-set rms(u) within 3 % of 1.
``--K`` takes one or more set sizes, each selected from the same pool with the same
selection stream (so ``--K 200 20`` equals two separate runs).

sigma_target is the site's ``sigma_target_m_s`` of output/sigma_target_ch6.json.

Writes experiments/paper_c/cache/<site>_ch6_selected_<block><tag>.npz, read by the environment
(``ssp_mismatch.observed_profile = "ch6"``, ``ch6_selection_file``), and
experiments/paper_c/output/<site>_ch6_selection_report<tag>.json (one section per block),
where <tag> is ``_<variant>`` unless exact, then ``_K<k>`` unless K = 200. An existing
output is never overwritten without ``--overwrite``.

Usage:
  python experiments/paper_c/build_ch6_selected.py --site celtic_sea --block train
  python experiments/paper_c/build_ch6_selected.py --site celtic_sea --block train --variant ABC --K 200 20
"""

from __future__ import annotations

import argparse
import json
import subprocess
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

SEED = 20261103
SIGMA_FILE = HERE / "output" / "sigma_target_ch6.json"
#: variant -> (overflow bins in the L1 objective, extension below the candidate column, pre-filter)
VARIANTS = {
    "corrected": {"overflow": True, "extend_below": False, "prefilter": "rms", "standardise": True, "alpha": 2.5,
                  "polish_iters": 100000, "polish_tol": 1.0},
    # the corrected selection with candidates from the truth cell only: other dates, same place (10 Nov 2026)
    "timeonly": {"overflow": True, "extend_below": False, "prefilter": "rms", "standardise": True, "alpha": 2.5,
                 "polish_iters": 100000, "polish_tol": 1.0, "dx_max": 0.0, "dt_step": 1.0},
    # time only, on the 1993-2025 reanalysis record of the truth cell (build_ch6_timeseries.py): the truth column and
    # the candidates are that cell on two dates; candidate dates are every day before the training block and the days of
    # the truth's own block
    "timeonly_my": {"overflow": True, "extend_below": False, "prefilter": "rms", "standardise": True, "alpha": 2.5,
                    "polish_iters": 100000, "polish_tol": 1.0, "record": "timeseries"},
    "exact": {"overflow": False, "extend_below": True, "prefilter": "std"},
    "A": {"overflow": True, "extend_below": True, "prefilter": "std"},
    "B": {"overflow": False, "extend_below": False, "prefilter": "std"},
    "C": {"overflow": False, "extend_below": True, "prefilter": "rms"},
    "AB": {"overflow": True, "extend_below": False, "prefilter": "std"},
    "AC": {"overflow": True, "extend_below": True, "prefilter": "rms"},
    "BC": {"overflow": False, "extend_below": False, "prefilter": "rms"},
    "ABC": {"overflow": True, "extend_below": False, "prefilter": "rms"},
}


def tag(variant: str, K: int) -> str:
    return ("" if variant == "exact" else f"_{variant}") + ("" if K == 200 else f"_K{K}")


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def stream(site: str, block: str, i: int, k: int) -> np.random.Generator:
    """Independent generator per (site, block, truth, purpose): 0 pool, 1 selection, 2 random baseline."""
    return np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(site.encode()), 0 if block == "train" else 1, i, k]))


def trapezoid_weights(z: np.ndarray) -> np.ndarray:
    """Layer-thickness (trapezoid) weights of the levels, normalised to sum 1."""
    w = np.zeros_like(z)
    dz = np.diff(z)
    w[:-1] += 0.5 * dz
    w[1:] += 0.5 * dz
    return w / w.sum()


def set_stats(delta: np.ndarray, w: np.ndarray) -> dict:
    """Pooled stats of a (K, D) mismatch set over its defined values: plain, and weighted by layer thickness."""
    ok = np.isfinite(delta)
    flat = delta[ok]
    W = np.broadcast_to(w[None, :], delta.shape)[ok]
    mw = float(np.sum(W * flat) / np.sum(W))
    return {
        "mean": float(flat.mean()), "std": float(flat.std()), "rms": float(np.sqrt(np.mean(flat**2))),
        "w_mean": mw, "w_std": float(np.sqrt(np.sum(W * (flat - mw) ** 2) / np.sum(W))),
    }


def u_stats(u: np.ndarray, w: np.ndarray) -> dict:
    """Mean, RMS and thickness-weighted RMS of a (K, D) set of standardised mismatches over its defined values."""
    ok = np.isfinite(u)
    flat = u[ok]
    W = np.broadcast_to(w[None, :], u.shape)[ok]
    return {"mean": float(flat.mean()), "rms": float(np.sqrt(np.mean(flat**2))),
            "w_rms": float(np.sqrt(np.sum(W * flat**2) / np.sum(W))), "beyond4": float(np.mean(np.abs(flat) > 4.0))}


def band_rms(delta: np.ndarray, sc: np.ndarray, z: np.ndarray) -> dict:
    """RMS of the mismatch over a depth band as a ratio to the RMS of sigma_c there (0-200, 200-1000, > 1000 m)."""
    out = {}
    for name, m in (("0-200", z <= 200.0), ("200-1000", (z > 200.0) & (z <= 1000.0)), (">1000", z > 1000.0)):
        if m.any() and np.isfinite(delta[:, m]).any():
            out[name] = float(np.sqrt(np.nanmean(delta[:, m] ** 2)) / np.sqrt(np.mean(sc[m] ** 2)))
    return out


def row_std(delta: np.ndarray) -> np.ndarray:
    """Per-profile std over the defined levels."""
    if np.isfinite(delta).all():
        return np.std(delta, axis=1)
    return np.array([np.std(r[np.isfinite(r)]) for r in delta])


def to_sim(depth_sim: np.ndarray, depth_native: np.ndarray, prof: np.ndarray) -> np.ndarray:
    """A native-level column on the simulator grid, interpolated through its defined levels."""
    ok = np.isfinite(prof)
    if ok.all():
        return np.interp(depth_sim, depth_native, prof)
    return np.interp(depth_sim, depth_native[ok], prof[ok])


def time_candidate_pool(rec, t0: int, cell: tuple[int, int], truth: np.ndarray, allowed: np.ndarray,
                        rng: np.random.Generator, *, alpha: float, n_candidates: int, scale: np.ndarray) -> "ch6.CandidatePool":
    """Every allowed date of the truth cell as a candidate (no draw), pre-filtered on the RMS of u.

    ``allowed`` holds record time indices. The truth's own date is left out. A candidate is kept if
    sqrt(mean_z(((c_k - c_true)/sigma_c)^2)) <= alpha; if more than ``n_candidates`` survive, that many are
    drawn from them without replacement.
    """
    n_lev = truth.size
    t = np.asarray(allowed, dtype=np.int64)
    t = t[t != int(t0)]
    prof = np.asarray(rec.c[t, cell[0], cell[1], :n_lev], dtype=np.float64)
    ok = np.all(np.isfinite(prof), axis=1)
    t, prof = t[ok], prof[ok]
    stat = np.sqrt(np.mean(((prof - truth[None, :]) / scale[None, :]) ** 2, axis=1))
    keep = np.flatnonzero(stat <= alpha)
    n_kept = int(keep.size)
    if keep.size > n_candidates:
        keep = np.sort(rng.choice(keep, size=n_candidates, replace=False))
    t, prof = t[keep], prof[keep]
    dt = (rec.times[t] - rec.times[int(t0)]).astype("timedelta64[D]").astype(np.float64)
    keys = np.stack([t, np.full_like(t, cell[0]), np.full_like(t, cell[1])], axis=1) if t.size else np.zeros((0, 3), dtype=np.int64)
    return ch6.CandidatePool(keys=keys.astype(np.int64), dt_days=dt, dx_km=np.zeros(t.size), profiles=prof,
                             n_raw=int(ok.sum()), n_filtered=int(t.size), rounds=1, n_valid_bins=int(allowed.size),
                             counters={"dates_allowed": int(allowed.size), "kept_before_cap": n_kept})


class Accumulator:
    """Selected sets of one K over all truths."""

    def __init__(self, K: int, n_truth: int, n_lev: int) -> None:
        self.K = K
        self.index: dict[tuple[int, int, int], int] = {}
        self.native: list[np.ndarray] = []
        self.keys: list[tuple[int, int, int]] = []
        self.sel = np.zeros((n_truth, K), dtype=np.int32)
        self.sel_dt = np.zeros((n_truth, K), dtype=np.float32)
        self.sel_dx = np.zeros((n_truth, K), dtype=np.float32)
        self.per_std = np.zeros((n_truth, K), dtype=np.float32)
        self.rand_per_std = np.zeros((n_truth, K), dtype=np.float32)
        self.rows: list[dict] = []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--block", required=True, choices=["train", "eval"])
    ap.add_argument("--K", type=int, nargs="+", default=[200])
    ap.add_argument("--variant", default="exact", choices=sorted(VARIANTS))
    ap.add_argument("--alpha", type=float, default=None, help="pre-filter factor (default: the variant's, else 1.5)")
    ap.add_argument("--n-candidates", type=int, default=ch6.N_CANDIDATES)
    ap.add_argument("--max-rounds", type=int, default=ch6.MAX_ROUNDS)
    ap.add_argument("--sigma-key", default="sigma_target_m_s", help="key of sigma_target_ch6.json used as sigma_target")
    ap.add_argument("--limit", type=int, default=None, help="only the first N truths (testing)")
    ap.add_argument("--out-dir", default=None, help="directory for the npz (default experiments/paper_c/cache)")
    ap.add_argument("--report-dir", default=None, help="directory for the report (default experiments/paper_c/output)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output")
    ap.add_argument("--from-record-start", action="store_true",
                    help="candidate dates from the start of the record to the end of the block (held-out block: earlier dates allowed)")
    args = ap.parse_args()
    site, block, variant = args.site, args.block, args.variant
    opts = VARIANTS[variant]
    standardise = bool(opts.get("standardise", False))
    alpha = float(args.alpha if args.alpha is not None else opts.get("alpha", ch6.ALPHA))
    Ks = [int(k) for k in args.K]
    out_dir = Path(args.out_dir) if args.out_dir else HERE / "cache"
    rep_dir = Path(args.report_dir) if args.report_dir else HERE / "output"
    outs = {K: out_dir / f"{site}_ch6_selected_{block}{tag(variant, K)}.npz" for K in Ks}
    existing = [str(p) for p in outs.values() if p.exists()]
    if existing and not args.overwrite:
        print(f"[{site}/{block}/{variant}] exists, not overwritten: {existing}")
        return 0
    t_start = time.time()

    timeseries = opts.get("record") == "timeseries"
    rec_path = HERE / "cache" / f"{site}_ch6_{'timeseries' if timeseries else 'spacetime'}.npz"
    rec = ch6.SpaceTimeRecord.load(rec_path)
    sig_table = json.loads(SIGMA_FILE.read_text())
    sigma = float(sig_table[site][args.sigma_key])
    pool_path = Path(sites.SITES[site]["pool_train" if block == "train" else "pool_eval"])
    pool = np.load(pool_path, allow_pickle=False)
    truth_dates = [str(x) for x in pool["dates"]]
    depth_sim = np.asarray(pool["depths"], dtype=np.float64)
    if args.limit:
        truth_dates = truth_dates[: args.limit]
    all_block = [str(x) for x in pool["dates"]]
    t_min, t_max = rec.time_index(all_block[0]), rec.time_index(all_block[-1])
    if t_min is None or t_max is None:
        raise SystemExit(f"block {all_block[0]}..{all_block[-1]} not inside the record {rec.times[0]}..{rec.times[-1]}")
    if args.from_record_start:
        t_min = 0

    iy, ix = rec.nearest_wet_cell(*rec.centre, min_levels=2)
    n_lev = int(rec.n_valid[iy, ix])
    allowed = None
    if timeseries:
        # the levels valid in both records, and the candidate dates: before the training block, or in the truth's block
        n_lev = min(n_lev, int(rec.meta["n_valid_levels_analysis_forecast"]))
        train_first = str(np.load(sites.SITES[site]["pool_train"], allow_pickle=False)["dates"][0])
        t_hist = rec.time_index(train_first)
        t_all = np.arange(rec.times.size)
        allowed = t_all[(t_all < t_hist) | ((t_all >= t_min) & (t_all <= t_max))]
    depth_native = rec.depth[:n_lev].copy()
    w = trapezoid_weights(depth_native)
    sim_wet = depth_sim <= depth_native[-1] + 1e-9
    # the published sigma_c(z) of the site (box mean, native levels) on the truth cell's levels
    sc_prof = sig_table[site]["sigma_c_profile_m_s"]
    sc_native = np.interp(depth_native, np.asarray(sc_prof["depth_m"], dtype=np.float64), np.asarray(sc_prof["sigma_c"], dtype=np.float64))
    sel_sigma = 1.0 if standardise else sigma
    edges = ch6.histogram_edges(sel_sigma)
    print(f"[{site}/{block}/{variant}] sigma_target {sigma:.4f} m/s ({args.sigma_key}), options {opts}, K {Ks}, "
          f"truth cell ({iy},{ix}) {rec.lat[iy]:.4f},{rec.lon[ix]:.4f}, D={n_lev} native levels to "
          f"{depth_native[-1]:.1f} m, {len(truth_dates)} truths, block {all_block[0]}..{all_block[-1]}", flush=True)

    n_truth = len(truth_dates)
    acc = {K: Accumulator(K, n_truth, n_lev) for K in Ks}
    truth_native = np.zeros((n_truth, n_lev), dtype=np.float32)
    pool_kw = {"t_min": t_min, "t_max": t_max, "max_rounds": args.max_rounds,
               "extend_below": opts["extend_below"], "prefilter": opts["prefilter"],
               "scale": sc_native if standardise else None,
               **{k: float(opts[k]) for k in ("dx_max", "dt_step") if k in opts}}
    sel_kw = {"overflow": opts["overflow"], "polish_iters": int(opts.get("polish_iters", 0)),
              "polish_tol": float(opts.get("polish_tol", 0.5))}
    for i, date in enumerate(truth_dates):
        t0 = rec.time_index(date)
        if t0 is None:
            raise SystemExit(f"truth date {date} not in the record")
        col = np.asarray(rec.c[t0, iy, ix, :n_lev], dtype=np.float64)
        if not np.all(np.isfinite(col)):
            raise SystemExit(f"truth {date}: non-finite native level at the truth cell")
        truth_native[i] = col.astype(np.float32)
        truth = truth_native[i].astype(np.float64)  # the stored (float32) truth is the reference

        def draw(purpose: int, a: float, n: int):
            if timeseries:
                return time_candidate_pool(rec, t0, (iy, ix), truth, allowed, stream(site, block, i, purpose),
                                           alpha=a, n_candidates=n, scale=sc_native)
            return ch6.draw_candidate_pool(rec, t0, (iy, ix), truth, depth_native, sigma, stream(site, block, i, purpose),
                                           alpha=a, n_candidates=n, **pool_kw)

        cp = draw(0, alpha, args.n_candidates)
        prefilter_fallback = False
        if cp.n_filtered == 0:
            prefilter_fallback = True
            cp = draw(3, np.inf, max(Ks))
        # the pool keeps float64 interpolants; the stored candidates are float32 like the record
        prof32 = cp.profiles.astype(np.float32)
        delta = prof32.astype(np.float64) - truth[None, :]
        u_all = delta / sc_native[None, :]
        for K, a in acc.items():
            res = ch6.select_histogram_matched(u_all if standardise else delta, sel_sigma, K=K,
                                               rng=stream(site, block, i, 1), **sel_kw)
            for slot, r in enumerate(res.indices):
                key = tuple(int(v) for v in cp.keys[r])
                j = a.index.get(key)
                if j is None:
                    j = len(a.native)
                    a.index[key] = j
                    a.native.append(prof32[r])
                    a.keys.append(key)
                a.sel[i, slot] = j
                a.sel_dt[i, slot] = cp.dt_days[r]
                a.sel_dx[i, slot] = cp.dx_km[r]
            dsel = delta[res.indices]
            a.per_std[i] = row_std(dsel)
            st_native = set_stats(dsel, w)
            st_u = u_stats(dsel / sc_native[None, :], w)
            fin = (dsel / sc_native[None, :] if standardise else dsel)
            fin = fin[np.isfinite(fin)]
            # the same set on the simulator grid (np.interp through the defined native levels)
            sim_t = np.interp(depth_sim, depth_native, truth)
            sim_d = np.array([to_sim(depth_sim, depth_native, prof32[r].astype(np.float64)) for r in res.indices]) - sim_t[None, :]
            # random baseline: K draws from the same offsets without the pre-filter
            rp = draw(2, np.inf, K)
            drand = rp.profiles[:K].astype(np.float32).astype(np.float64) - truth[None, :]
            a.rand_per_std[i, : drand.shape[0]] = row_std(drand)
            st_rand = set_stats(drand, w)
            st_rand_u = u_stats(drand / sc_native[None, :], w)
            a.rows.append({
                "i": i, "date": date, "t_index": int(t0),
                "n_valid_bins": cp.n_valid_bins, "rounds": cp.rounds, "n_raw": cp.n_raw, "n_filtered": cp.n_filtered,
                "counters": cp.counters, "replacement_fallback": bool(res.replacement_fallback),
                "prefilter_fallback": prefilter_fallback,
                "l1": res.l1, "l1_min_restart": int(min(res.l1_per_restart)), "l1_max_restart": int(max(res.l1_per_restart)),
                "swaps_accepted": res.swaps_accepted,
                "n_out_of_range": int(np.sum((fin < edges[0]) | (fin > edges[-1]))),
                "n_undefined": int(dsel.size - fin.size),
                "n_unique_selected": int(np.unique(res.indices).size),
                "native": st_native, "u": st_u, "bands": band_rms(dsel, sc_native, depth_native),
                "random_u": st_rand_u, "polish_swaps": res.polish_swaps, "l1_before_polish": res.l1_before_polish,
                "native_per_profile_std_median": float(np.median(a.per_std[i])),
                "native_per_profile_std_p90": float(np.percentile(a.per_std[i], 90)),
                "sim_wet": {"mean": float(sim_d[:, sim_wet].mean()), "std": float(sim_d[:, sim_wet].std())},
                "sim_full": {"mean": float(sim_d.mean()), "std": float(sim_d.std())},
                "random": st_rand, "random_n": int(drand.shape[0]),
                "dt_abs_median_days": float(np.median(np.abs(a.sel_dt[i]))), "dx_median_km": float(np.median(a.sel_dx[i])),
            })
            if (i % 20 == 0 or i == n_truth - 1) and K == Ks[0]:
                print(f"  {i + 1:3d}/{n_truth} {date} raw {cp.n_raw} kept {cp.n_filtered} K {K} L1 {res.l1}/{K * n_lev} "
                      f"pooled std {st_native['std']:.3f} ({st_native['std'] / sigma:.3f} sigma) mean {st_native['mean']:+.3f} "
                      f"rms(u) {st_u['rms']:.3f} | random {st_rand['std']:.3f} | {time.time() - t_start:.0f}s", flush=True)

    for K, a in acc.items():
        cand_native_a = np.array(a.native, dtype=np.float32)
        ck = np.array(a.keys, dtype=np.int64)
        rows = a.rows
        attrs = {
            "site": site, "block": block, "variant": variant, "options": opts,
            "sigma_target": sigma, "sigma_key": args.sigma_key,
            "recipe": sig_table.get("_method"), "alpha": alpha, "K": K, "n_bins": ch6.N_BINS, "standardise": standardise,
            "selection_sigma": sel_sigma, "polish_iters": sel_kw["polish_iters"], "polish_tol": sel_kw["polish_tol"],
            "acceptance": ("per-set rms of u = (c_k - c_true)/sigma_c(z) within 3 % of 1" if standardise
                           else "per-set pooled std within 3 % of sigma_target (chapter 6)"),
            "half_width_sigma": ch6.HALF_WIDTH_SIGMA,
            ("bin_edges_u" if standardise else "bin_edges_m_s"): [float(v) for v in edges],
            "replacement": False, "accept": "strict", "swap_iters": ch6.SWAP_ITERS, "restarts": ch6.RESTARTS,
            "n_candidates": args.n_candidates, "max_rounds": args.max_rounds,
            "window": {"dt_max_days": ch6.DT_MAX_DAYS, "dt_step_days": ch6.DT_STEP_DAYS, "dx_max_km": ch6.DX_MAX_KM,
                       "dx_step_km": ch6.DX_STEP_KM, "block_first": all_block[0], "block_last": all_block[-1],
                       "box": list(rec.box), "truncated_to_block": not args.from_record_start, "from_record_start": bool(args.from_record_start),
                       "candidate_dates": ("every record day before the training block and the days of the truth's block, no draw"
                                           if timeseries else "drawn (dt, dx) bins")},
            "seeds": {"base": SEED, "stream": "SeedSequence([base, crc32(site), block (0 train, 1 eval), truth index, purpose (0 pool, 1 selection, 2 random baseline, 3 prefilter fallback)])"},
            "truth_cell": {"lat_index": iy, "lon_index": ix, "lat": float(rec.lat[iy]), "lon": float(rec.lon[ix])},
            "spacetime_file": str(rec_path.relative_to(REPO)), "pool_file": str(pool_path.relative_to(REPO)),
            "candidate_on_sim_grid": "np.interp(depth_sim, depth_native, cand_native) over the defined levels (edge extension), as the truth",
            "git_head": git_head(), "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        out = outs[K]
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            depth_native=depth_native, depth_sim=depth_sim, sigma_c_native=sc_native,
            truth_dates=np.array(truth_dates), truth_native=truth_native,
            truth_sim=np.array([np.interp(depth_sim, depth_native, t.astype(np.float64)) for t in truth_native]),
            truth_cell=np.array([iy, ix], dtype=np.int64), truth_latlon=np.array([rec.lat[iy], rec.lon[ix]]),
            cand_native=cand_native_a, cand_keys=ck,
            cand_dates=np.array([str(rec.times[k[0]]) for k in ck]),
            cand_latlon=np.array([[rec.lat[k[1]], rec.lon[k[2]]] for k in ck], dtype=np.float64).reshape(-1, 2),
            sel=a.sel, sel_dt_days=a.sel_dt, sel_dx_km=a.sel_dx,
            n_raw=np.array([r["n_raw"] for r in rows]), n_filtered=np.array([r["n_filtered"] for r in rows]),
            rounds=np.array([r["rounds"] for r in rows]), l1=np.array([r["l1"] for r in rows]),
            l1_target_total=np.array(K * n_lev),
            pooled_mean=np.array([r["native"]["mean"] for r in rows]), pooled_std=np.array([r["native"]["std"] for r in rows]),
            rms_u=np.array([r["u"]["rms"] for r in rows]),
            per_profile_std=a.per_std, random_per_profile_std=a.rand_per_std,
            replacement_fallback=np.array([r["replacement_fallback"] for r in rows]),
            prefilter_fallback=np.array([r["prefilter_fallback"] for r in rows]),
            attrs_json=np.array(json.dumps(attrs)),
        )
        ps = np.array([r["native"]["std"] for r in rows])
        ru = np.array([r["u"]["rms"] for r in rows])
        summary = {
            "n_truth": n_truth, "n_unique_candidates": int(cand_native_a.shape[0]), "D_native": n_lev,
            "pooled_std_over_sigma": {"median": float(np.median(ps / sigma)), "min": float(ps.min() / sigma), "max": float(ps.max() / sigma)},
            "rms_u": {"median": float(np.median(ru)), "min": float(ru.min()), "max": float(ru.max())},
            "within_3pct": int(np.sum(np.abs((ru if standardise else ps / sigma) - 1.0) <= 0.03)),
            "replacement_fallback": int(sum(r["replacement_fallback"] for r in rows)),
            "prefilter_fallback": int(sum(r["prefilter_fallback"] for r in rows)),
            "n_filtered": {"min": int(min(r["n_filtered"] for r in rows)), "median": float(np.median([r["n_filtered"] for r in rows]))},
            "seconds": round(time.time() - t_start, 1),
        }
        rep_path = rep_dir / f"{site}_ch6_selection_report{tag(variant, K)}.json"
        report = json.loads(rep_path.read_text()) if rep_path.exists() else {}
        report[block] = {"attrs": attrs, "summary": summary, "truths": rows,
                         "file": str(out.relative_to(REPO)) if out.is_relative_to(REPO) else str(out)}
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=1))
        print(f"[{site}/{block}/{variant}/K{K}] {summary}", flush=True)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) and {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
