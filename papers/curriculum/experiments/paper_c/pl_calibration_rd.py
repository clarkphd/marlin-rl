#!/usr/bin/env python
"""Acoustic significance in the full (Range-dependent) setting over the real seabed.

His remedies: a quieter source or larger domains, and the actual seabed.

This script builds the site's environment exactly as evaluate_heldout.py does
for a Range-dependent cell (sites.ocean_block + cached_pe(mode="full"), the
same env config, slice resolution and propagation backend), so the solves are
the ones the env makes in full mode. For a set of the training pool's
profiles, at several env-drawn source positions and evenly spaced bearings, it
solves the PE from the source to the domain edge. The PL field does not depend
on the source level, so one set of solves gives, for every detection limit
PL* = SL - NL - DT (a quieter source lowers PL*):

  * the detectable fraction of the field (water-column cells, and the lines at
    fixed platform depths);
  * the detection-flip fraction averaged over profile pairs at the same source
    and bearing: for a cell where a fraction p of the n profiles is detectable,
    the mean over unordered pairs of [D_i xor D_j] is 2 p (1 - p) n / (n - 1);
  * the mean |dPL| over sampled profile pairs;

each counted within radius R of the source, for several R (the domain-size question).

``--setting ri`` uses the flat seabed at the site's median depth (the
Range-independent setting's medium) on the same sources and bearings, so the two
outputs show what the actual seabed changes.

``--pairs forecast`` (31 Oct 2026) replaces the random pairs of training days by
the pairs the deployment condition makes: for each selected truth c_i the
estimate is c_i + s (c_j - c_i), j a random other training-pool profile and
s = sigma_target / sigma_rand, sigma_rand the pooled std of (c_a - c_b) over all
unordered pairs of the pool at its varying levels (across-date std > 1e-6), the
definition of the env's observed_profile "forecast"; sigma_target is the site's
value in output/sigma_target_sites.json. Truth and estimate are both solved on
every radial (2 n solves per radial instead of n), and the flip fraction and
mean |dPL| are between truth and estimate, not between random truths. The output
has the same structure, with the suffix _fcpairs and a "forecast" block (s,
sigma_rand, sigma_target, the realised std of the estimate error, the partners).
``--selftest`` checks that arithmetic on a synthetic pool without any PE solve.

  * ``dpl_distribution``: the distribution of the loss change |dPL| pooled over
    pairs, radials and cells (quantiles 50/75/90/95/99 and the max, the
    exceedance fractions P(|dPL| > 1, 3, 6, 10, 20 dB), the signed mean, i.e. the
    bias, and histograms at 1 dB and 0.1 dB over 0-40 dB), for the water column,
    for its upper 200 m (``--upper-depth``) and for the lines at the platform
    depths (``--line-depths``);
  * ``pl_cdf``: the distribution of the loss itself, the fraction of cells with
    PL <= L on the ``--pl-limits`` grid (and on a 0.5 dB grid) for the truth
    fields and for the estimate fields (forecast) or the second member of each
    pair (random), the Kolmogorov-Smirnov distance between the two, and the
    shift of the PL median and p10/p90.

Nothing is stacked over pairs: each pair adds to integer histograms (0.01 dB for
|dPL|, 0.1 dB for PL) from which the quantiles are read, so the deep columns cost
no more memory than before. The detection tables are unchanged.

``--pairs ch6`` (5 Nov 2026) pairs each truth with the corrected chapter-6 estimate the mismatch stages observe: the
truth's pool profile plus the deviation c_j - c_i of a member j drawn uniformly from the truth date's selected set
(<site>_ch6_selected_train_timeonly_my.npz in --ch6-dir), interpolated to the simulator grid through the member's
defined native levels and held below them (MismatchOcean._draw_ch6_pair, ch6_truth = 'pool'); suffix _ch6pairs.

Writes output/pl_calibration_rd_<site>_<freq>hz_<setting>[_fcpairs|_ch6pairs].json.

Memory: one environment, and per (source, bearing) only the n profiles' fields
for that radial are held at once (float32; 2 n under --pairs forecast).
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
import paths  # noqa: E402  (every location; see paths.py)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("paper_c.pl_rd")

#: Levels whose across-date std is at or below this are constant (the pool's padded bottom) and
#: do not enter sigma_rand (marlin.ocean.mismatch.PADDING_STD_M_S, the env's forecast mode).
VARYING_LEVEL_STD = 1e-6

SIGMA_TARGET_FILE = HERE / "output" / "sigma_target_sites.json"


def edge_point(x0: float, y0: float, theta: float, xs: float, ys: float, margin: float) -> tuple[float, float, float]:
    """Point where the ray from (x0, y0) at bearing theta leaves the box [margin, xs - margin] x [margin, ys - margin]."""
    c, s = np.cos(theta), np.sin(theta)
    ts = []
    if c > 1e-12:
        ts.append((xs - margin - x0) / c)
    elif c < -1e-12:
        ts.append((margin - x0) / c)
    if s > 1e-12:
        ts.append((ys - margin - y0) / s)
    elif s < -1e-12:
        ts.append((margin - y0) / s)
    t = max(0.0, min(ts))
    return x0 + t * c, y0 + t * s, t


# ── forecast pairs ───────────────────────────────────────────────────────────


def varying_levels(pool: np.ndarray) -> np.ndarray:
    """Mask of the pool's levels that vary between dates: the env's own rule (marlin.ocean.mismatch.varying_levels:
    across-date std > 1e-6, and the trailing run of levels identical to the deepest level on every date, the
    np.interp edge extension of the Paper C pools, excluded)."""
    from marlin.ocean.mismatch import varying_levels as env_varying_levels

    return env_varying_levels(np.asarray(pool, dtype=np.float64))


def sigma_rand(pool: np.ndarray) -> float:
    """Pooled std of (c_a - c_b) over all unordered pairs of the pool, over its varying levels: the env's own
    definition (marlin.ocean.mismatch.pooled_pair_std). Either state may be the truth, so the difference is
    symmetric about zero and its std is its root mean square, which over all pairs is
    sqrt(2 * mean over the varying levels of the unbiased across-date variance), exact without pair enumeration.
    The spread one training day has from another: the scale the forecast mode shrinks to sigma_target."""
    from marlin.ocean.mismatch import pooled_pair_std

    return float(pooled_pair_std(np.asarray(pool, dtype=np.float64)))


def pooled_rms(err: np.ndarray, varying: np.ndarray) -> float:
    """The std of an (n, levels) error array pooled over its varying levels, in sigma_rand's convention (the error is
    symmetric about zero, so its std is its root mean square; the env's per-episode ``realised_std``)."""
    e = np.asarray(err, dtype=np.float64)[:, varying]
    return float(np.sqrt(np.mean(e**2)))


def forecast_estimates(pool: np.ndarray, idx: np.ndarray, s: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """For each truth index in ``idx``, a random other pool profile j and the estimate c_i + s (c_j - c_i).

    Returns (partners, estimates) with estimates of shape (len(idx), levels).
    """
    pool = np.asarray(pool, dtype=np.float64)
    partners = np.empty(len(idx), dtype=int)
    estimates = np.empty((len(idx), pool.shape[1]), dtype=np.float64)
    for k, i in enumerate(idx):
        j = int(rng.integers(pool.shape[0] - 1))
        if j >= i:
            j += 1  # a uniform draw over the other profiles
        partners[k] = j
        estimates[k] = pool[i] + s * (pool[j] - pool[i])
    return partners, estimates


def load_sigma_target(site: str, path: Path) -> float:
    """The site's sigma_target (m/s) from sigma_target_sites.json (site -> value, or site -> {"sigma_target_m_s": value})."""
    data = json.loads(Path(path).read_text())
    if site not in data:
        raise KeyError(f"{path} has no entry for site {site!r} (sites: {sorted(data)})")
    v = data[site]
    sigma = float(v["sigma_target_m_s"]) if isinstance(v, dict) else float(v)
    if not sigma > 0:
        raise ValueError(f"sigma_target for {site} must be positive, got {sigma}")
    return sigma


# ── per-radial accumulation (shared by both pair modes and the selftest) ─────


def new_cell() -> dict:
    return {"cells": 0, "det": 0.0, "flip": 0.0, "dpl": 0.0, "dpl_n": 0}


def accumulate_dpl(acc: dict, L0: float, masks: dict, A: np.ndarray, B: np.ndarray, pairs: list) -> None:
    """Add sum |A[i] - B[j]| and the count of finite cells within each radius, one pair at a time (no pair stack:
    the deep columns are large). The sums live under the first PL limit's key."""
    for R, inR in masks.items():
        a = acc["field"].setdefault((R, float(L0)), new_cell())
        for i, j in pairs:
            d_ij = np.abs(A[i] - B[j])
            fin = np.isfinite(d_ij) & inR
            a["dpl"] += float(d_ij[fin].sum()); a["dpl_n"] += int(fin.sum())


def accumulate_limit(acc: dict, L: float, p: np.ndarray, flip: np.ndarray, masks: dict, line_ix: dict) -> None:
    """Add one PL limit's per-cell detectable fraction ``p`` and flip fraction ``flip`` within each radius, for the
    field and the lines at the fixed platform depths."""
    for R, inR in masks.items():
        a = acc["field"].setdefault((R, float(L)), new_cell())
        a["cells"] += int(inR.sum()); a["det"] += float(p[inR].sum()); a["flip"] += float(flip[inR].sum())
        for d, j in line_ix.items():
            ok = inR[:, j]
            if not ok.any():
                continue
            b = acc["lines"].setdefault((float(d), R, float(L)), {"cells": 0, "det": 0.0, "flip": 0.0})
            b["cells"] += int(ok.sum()); b["det"] += float(p[ok, j].sum()); b["flip"] += float(flip[ok, j].sum())


def accumulate_radial(acc: dict, G: np.ndarray, E: np.ndarray | None, limits: np.ndarray, masks: dict, line_ix: dict,
                      pair_sample: list | None) -> None:
    """One radial's statistics. ``G`` (n, nr, nd) are the truths' PL fields; with ``E`` None the pairs are the
    sampled random pairs of truths (flip = 2 p (1 - p) n / (n - 1) over unordered pairs); with ``E`` (n, nr, nd)
    the estimates' fields, the pairs are (truth k, estimate k) and flip is the fraction of the n pairs whose
    detection differs in the cell."""
    n = G.shape[0]
    if E is None:
        accumulate_dpl(acc, float(limits[0]), masks, G, G, pair_sample)
    else:
        accumulate_dpl(acc, float(limits[0]), masks, G, E, [(k, k) for k in range(n)])
    for L in limits:
        D = G <= L
        p = D.mean(axis=0)
        if E is None:
            flip = 2.0 * p * (1.0 - p) * n / (n - 1)
        else:
            flip = (D != (E <= L)).mean(axis=0)
        accumulate_limit(acc, L, p, flip, masks, line_ix)


# ── loss-change and loss distributions, independent of the source level (31 Oct 2026) ──

#: Internal |dPL| histogram: 0.01 dB bins over 0-200 dB, the last bin an overflow (never reached in practice).
DPL_BINS_PER_DB = 100
DPL_FINE_MAX_DB = 200.0
#: The stored |dPL| histograms span 0-40 dB at 1 dB and at 0.1 dB, with the count above 40 dB.
DPL_HIST_MAX_DB = 40.0
DPL_THRESHOLDS_DB = (1.0, 3.0, 6.0, 10.0, 20.0)
DPL_QUANTILES_PCT = (50, 75, 90, 95, 99)
#: Internal PL histogram: 0.1 dB bins over 0-400 dB, the last bin an overflow that also takes the undefined cells.
PL_BINS_PER_DB = 10
PL_FINE_MAX_DB = 400.0
PL_QUANTILES_PCT = (10, 50, 90)
#: The stored fine PL CDF grid (P(PL < x) at these x), besides the --pl-limits grid.
PL_FINE_GRID_DB = np.arange(20.0, 200.0 + 1e-9, 0.5)


def new_dist() -> dict:
    return {"n": 0, "pairs": 0, "signed": 0.0, "abs": 0.0, "max": 0.0,
            "exceed": np.zeros(len(DPL_THRESHOLDS_DB), dtype=np.int64),
            "fine": np.zeros(int(round(DPL_FINE_MAX_DB * DPL_BINS_PER_DB)) + 1, dtype=np.int64)}


def add_dist(acc: dict, s: np.ndarray) -> None:
    """Add one pair's signed loss changes ``s`` (second minus first member, finite cells of one subset) to the
    pooled |dPL| statistics: count, signed and absolute sums, max, exceedance counts and the 0.01 dB histogram."""
    d = np.abs(s)
    acc["n"] += int(d.size)
    acc["pairs"] += 1
    if d.size == 0:
        return
    acc["signed"] += float(s.sum())
    acc["abs"] += float(d.sum())
    acc["max"] = max(acc["max"], float(d.max()))
    for t, thr in enumerate(DPL_THRESHOLDS_DB):
        acc["exceed"][t] += int(np.count_nonzero(d > thr))
    k = np.minimum(np.floor(d * DPL_BINS_PER_DB).astype(np.int64), acc["fine"].size - 1)
    acc["fine"] += np.bincount(k, minlength=acc["fine"].size)


def new_pl(limits: np.ndarray) -> dict:
    return {"n": 0, "pairs": 0, "grid": np.zeros(limits.size + 1, dtype=np.int64),
            "fine": np.zeros(int(round(PL_FINE_MAX_DB * PL_BINS_PER_DB)) + 1, dtype=np.int64)}


def add_pl(acc: dict, v: np.ndarray, limits: np.ndarray) -> None:
    """Add one member's PL values ``v`` (all cells of the subset; undefined cells are +inf and count as above every
    level, as in the detection tables) to the pooled PL distribution: exact counts of PL <= L on the limits grid
    (right-closed bins, so cumsum(grid)[i] is the number of cells with PL <= limits[i]) and the 0.1 dB histogram."""
    acc["n"] += int(v.size)
    acc["pairs"] += 1
    if v.size == 0:
        return
    acc["grid"] += np.bincount(np.digitize(v, limits, right=True), minlength=limits.size + 1)
    kf = np.full(v.shape, acc["fine"].size - 1, dtype=np.int64)
    fin = np.isfinite(v)
    kf[fin] = np.minimum(np.floor(np.maximum(v[fin], 0.0) * PL_BINS_PER_DB).astype(np.int64), acc["fine"].size - 1)
    acc["fine"] += np.bincount(kf, minlength=acc["fine"].size)


def accumulate_distribution(dist: dict, pl: dict, A: np.ndarray, B: np.ndarray, pairs: list, limits: np.ndarray, masks: dict,
                            line_ix: dict, upper: np.ndarray) -> None:
    """One radial's contribution to the source-level-independent statistics, one pair at a time (no pair stack).

    For each pair (i, j) the signed change is B[j] - A[i] (estimate minus truth under forecast pairs; the later
    training day minus the earlier under random pairs) over the finite cells; ``dist`` pools it per radius for the
    water column ("field"), the upper water column ``upper`` (a depth mask, "upper") and the lines at the platform
    depths ("line", d). ``pl`` pools the first members' PL ("truth") and the second members' ("estimate") per radius
    over all cells of the water column within the radius.
    """
    for i, j in pairs:
        a = A[i].astype(np.float64)
        b = B[j].astype(np.float64)
        s = b - a
        fin = np.isfinite(s)
        for R, inR in masks.items():
            sel = fin & inR
            add_dist(dist.setdefault((R, "field"), new_dist()), s[sel])
            add_dist(dist.setdefault((R, "upper"), new_dist()), s[sel & upper[None, :]])
            for d, jj in line_ix.items():
                ok = sel[:, jj]
                if ok.any():
                    add_dist(dist.setdefault((R, "line", float(d)), new_dist()), s[ok, jj])
            add_pl(pl.setdefault((R, "truth"), new_pl(limits)), a[inR], limits)
            add_pl(pl.setdefault((R, "estimate"), new_pl(limits)), b[inR], limits)


def hist_quantile(counts: np.ndarray, q_pct: float, step: float) -> float | None:
    """The q-th percentile read from a histogram with bins [k step, (k + 1) step) and an overflow last bin: the bin
    holding the order statistic of rank ceil(q n / 100) (the inverted-CDF quantile), linearly interpolated within
    it, so it is within one bin of the exact value; None if the quantile lies in the overflow bin or n is zero."""
    n = int(counts.sum())
    if n == 0:
        return None
    target = q_pct / 100.0 * n
    cum = np.cumsum(counts)
    k = int(np.searchsorted(cum, target, side="left"))
    if k >= counts.size - 1:
        return None
    prev = int(cum[k - 1]) if k > 0 else 0
    return float((k + (target - prev) / counts[k]) * step)


def dist_summary(acc: dict) -> dict:
    """The stored form of one pooled |dPL| accumulator."""
    n = acc["n"]
    fine = acc["fine"]
    per = DPL_BINS_PER_DB
    nb1 = int(round(DPL_HIST_MAX_DB))
    h1 = fine[:nb1 * per].reshape(nb1, per).sum(axis=1)
    nb01 = int(round(DPL_HIST_MAX_DB * 10))
    h01 = fine[:nb01 * (per // 10)].reshape(nb01, per // 10).sum(axis=1)
    above = int(fine[nb1 * per:].sum())
    return {
        "cells": int(n), "pairs": int(acc["pairs"]),
        "mean_abs_dpl_db": acc["abs"] / n if n else None,
        "mean_signed_dpl_db": acc["signed"] / n if n else None,
        "max_abs_dpl_db": acc["max"] if n else None,
        "quantiles_db": {str(q): hist_quantile(fine, q, 1.0 / per) for q in DPL_QUANTILES_PCT},
        "exceedance": {f"{thr:g}": (int(acc["exceed"][t]) / n if n else None) for t, thr in enumerate(DPL_THRESHOLDS_DB)},
        "hist_1db_counts": h1.tolist(), "hist_0p1db_counts": h01.tolist(), "hist_above_counts": above,
    }


def pl_summary(t: dict, e: dict, limits: np.ndarray) -> dict:
    """The stored form of the pooled PL distributions of the first ("truth") and second ("estimate") members."""
    n_t, n_e = t["n"], e["n"]
    Ft = np.cumsum(t["grid"])[:limits.size] / n_t
    Fe = np.cumsum(e["grid"])[:limits.size] / n_e
    ft = np.cumsum(t["fine"]) / n_t  # P(PL < (k + 1) step), the overflow bin last (== 1)
    fe = np.cumsum(e["fine"]) / n_e
    diff = np.abs(ft - fe)
    k_ks = int(np.argmax(diff))
    step = 1.0 / PL_BINS_PER_DB
    kg = np.rint(PL_FINE_GRID_DB * PL_BINS_PER_DB).astype(int) - 1  # ft[k] is P(PL < (k + 1) step)
    qt = {str(q): hist_quantile(t["fine"], q, step) for q in PL_QUANTILES_PCT}
    qe = {str(q): hist_quantile(e["fine"], q, step) for q in PL_QUANTILES_PCT}
    return {
        "cells": int(n_t), "pairs": int(t["pairs"]),
        "cdf_truth": Ft.tolist(), "cdf_estimate": Fe.tolist(),
        "fine_cdf_truth": ft[kg].tolist(), "fine_cdf_estimate": fe[kg].tolist(),
        "ks_distance": float(diff[k_ks]), "ks_at_db": float((k_ks + 1) * step),
        "ks_distance_on_pl_grid": float(np.max(np.abs(Ft - Fe))),
        "pl_quantiles_truth_db": qt, "pl_quantiles_estimate_db": qe,
        "pl_quantile_shift_db": {q: (None if qt[q] is None or qe[q] is None else qe[q] - qt[q]) for q in qt},
        "fraction_undefined_or_above_range_truth": float(t["fine"][-1] / n_t),
        "fraction_undefined_or_above_range_estimate": float(e["fine"][-1] / n_e),
    }


def distribution_tables(dist: dict, pl: dict, limits: np.ndarray, line_depths: list, upper_depth: float, forecast: bool) -> tuple[dict, dict]:
    """The ``dpl_distribution`` and ``pl_cdf`` output blocks."""
    second = "the forecast-mode estimate of the truth" if forecast else "the later training day of the pair (the second member)"
    radii = sorted({k[0] for k in dist})
    by_radius = []
    for R in radii:
        row = {"radius_m": R, "field": dist_summary(dist[(R, "field")]), "upper": dist_summary(dist[(R, "upper")]), "lines": {}}
        for d in line_depths:
            key = (R, "line", float(d))
            if key in dist:
                row["lines"][str(float(d))] = dist_summary(dist[key])
        by_radius.append(row)
    dpl_block = {
        "note": "The distribution of the loss change between the members of each pair, pooled over the pairs, the radials and the "
                "water-column cells with range >= r_min within the radius, independent of any source level or detection threshold. "
                f"The signed change is {second} minus the truth (first member); |dPL| is its magnitude. Quantiles are read from a "
                f"{1.0 / DPL_BINS_PER_DB:g} dB histogram (exact to within one bin); the exceedance fractions, means and max are exact. "
                "'field': the water column; 'upper': its upper part down to upper_depth_m; 'lines': the fixed platform depths. The "
                f"histograms span 0-{DPL_HIST_MAX_DB:g} dB with hist_above_counts the number of cells beyond.",
        "quantiles_pct": list(DPL_QUANTILES_PCT), "thresholds_db": list(DPL_THRESHOLDS_DB), "fine_step_db": 1.0 / DPL_BINS_PER_DB,
        "hist_1db_edges_db": [float(k) for k in range(int(round(DPL_HIST_MAX_DB)) + 1)],
        "hist_0p1db_edges_db": [round(k / 10.0, 1) for k in range(int(round(DPL_HIST_MAX_DB * 10)) + 1)],
        "upper_depth_m": float(upper_depth), "line_depths_m": [float(d) for d in line_depths],
        "by_radius": by_radius,
    }
    pl_block = {
        "note": "The distribution of the propagation loss itself over the water-column cells within the radius, pooled over the pairs "
                f"and radials: cdf_truth[i] is the fraction of cells with PL <= pl_grid_db[i] over the truth (first) members, cdf_estimate "
                f"the same over {second}; undefined cells count as above every level (the detection tables' convention). fine_cdf_* is "
                f"P(PL < x) on fine_grid_db from a {1.0 / PL_BINS_PER_DB:g} dB histogram; ks_distance is the Kolmogorov-Smirnov distance "
                "between the two CDFs on that histogram's bins (ks_at_db where it is attained), ks_distance_on_pl_grid the same on the "
                "pl-limits grid; the PL quantiles are read from the histogram and None when beyond its range.",
        "pl_grid_db": [float(L) for L in limits], "fine_grid_db": PL_FINE_GRID_DB.tolist(), "fine_step_db": 1.0 / PL_BINS_PER_DB,
        "quantiles_pct": list(PL_QUANTILES_PCT),
        "by_radius": [dict(radius_m=R, **pl_summary(pl[(R, "truth")], pl[(R, "estimate")], limits)) for R in radii],
    }
    return dpl_block, pl_block


# ── selftest ─────────────────────────────────────────────────────────────────


def selftest() -> int:
    """Check the forecast-pair arithmetic and the radial accumulation on synthetic data, without PE."""
    rng = np.random.default_rng(7)
    n_pool, n_var, n_const = 60, 20, 6
    # A pool with a trend and noise at the varying levels, constant padding below (plus one level of
    # sub-threshold noise, which must count as constant).
    trend = np.linspace(-3.0, 3.0, n_pool)[:, None] * np.linspace(1.0, 0.2, n_var)[None, :]
    pool = np.concatenate([1500.0 + trend + rng.normal(0.0, 2.0, (n_pool, n_var)),
                           np.full((n_pool, n_const), 1520.0),
                           1530.0 + rng.normal(0.0, 1e-8, (n_pool, 1))], axis=1)
    varying = varying_levels(pool)
    assert varying.sum() == n_var and not varying[n_var:].any(), "constant and sub-threshold levels must be excluded"
    # The Paper C pools' padding is np.interp's edge extension (each date's bottom value carried down), which the
    # env's rule excludes as the trailing run identical to the deepest level.
    padded = np.concatenate([pool[:, :n_var], np.repeat(pool[:, n_var - 1:n_var], 5, axis=1)], axis=1)
    vp = varying_levels(padded)
    assert not vp[n_var:].any() and vp[:n_var - 1].all(), "edge-extension padding must be excluded"

    # sigma_rand against a brute-force loop over unordered pairs: the pooled RMS of c_a - c_b (symmetric about
    # zero, so its std), and the closed form sqrt(2 mean var_{n-1}).
    diffs = [pool[a, varying] - pool[b, varying] for a in range(n_pool) for b in range(a + 1, n_pool)]
    brute = float(np.sqrt(np.mean(np.concatenate(diffs) ** 2)))
    closed = float(np.sqrt(2.0 * np.mean(pool[:, varying].var(axis=0, ddof=1))))
    sr = sigma_rand(pool)
    assert abs(sr - brute) < 1e-9 and abs(sr - closed) < 1e-9, (sr, brute, closed)
    print(f"sigma_rand {sr:.6f} m/s == brute-force RMS {brute:.6f} over {len(diffs)} unordered pairs ({n_var} varying levels) "
          f"== closed form sqrt(2 mean var) {closed:.6f}")

    # The estimate: c_i + s (c_j - c_i), partner j another profile, equal to the truth on the constant levels.
    sigma_target = 0.4 * sr
    s = sigma_target / sr
    idx = np.arange(0, n_pool, 2)
    partners, est = forecast_estimates(pool, idx, s, rng)
    assert np.all(partners != idx) and np.all((partners >= 0) & (partners < n_pool))
    expect = pool[idx] + s * (pool[partners] - pool[idx])
    assert np.allclose(est, expect, atol=0.0, rtol=0.0), "estimate must be c_i + s (c_j - c_i) exactly"
    const = slice(n_var, n_var + n_const)
    assert np.array_equal(est[:, const], pool[idx][:, const]), "constant levels carry no error"
    assert np.abs(est - pool[idx])[:, ~varying].max() < VARYING_LEVEL_STD, "sub-threshold levels carry at most sub-threshold error"
    err_std = pooled_rms(est - pool[idx], varying)
    print(f"s = sigma_target / sigma_rand = {sigma_target:.4f} / {sr:.4f} = {s:.4f}; realised error std {err_std:.4f} "
          f"over {len(idx)} truths (ratio to sigma_target {err_std / sigma_target:.3f})")
    assert 0.6 < err_std / sigma_target < 1.4, "the realised error std should be near sigma_target"
    # With every unordered pair as (truth, partner) the realised std is exactly s sigma_rand = sigma_target.
    a, b = np.triu_indices(n_pool, k=1)
    full_std = pooled_rms((pool[a] + s * (pool[b] - pool[a])) - pool[a], varying)
    assert abs(full_std - sigma_target) < 1e-9, (full_std, sigma_target)
    print(f"over all unordered pairs the realised std is s sigma_rand = sigma_target exactly: {full_std:.6f}")

    # Radial accumulation: random synthetic PL fields, brute-force per-cell statistics.
    n, nr, nd = 5, 12, 7
    G = rng.uniform(60.0, 100.0, (n, nr, nd)).astype(np.float32)
    E = (G + rng.normal(0.0, 6.0, (n, nr, nd))).astype(np.float32)
    E[1, 3, 2] = np.inf; G[2, 5, 1] = np.inf  # a few undefined cells
    ranges = np.arange(nr) * 1000.0
    water = np.ones((nr, nd), dtype=bool); water[:, -1] = False
    masks = {5000.0: water & (ranges <= 5000.0)[:, None], 11000.0: water & (ranges <= 11000.0)[:, None]}
    limits = np.array([70.0, 80.0, 90.0])
    line_ix = {25.0: 1, 100.0: 4}
    # forecast pairs
    acc = {"field": {}, "lines": {}}
    accumulate_radial(acc, G, E, limits, masks, line_ix, None)
    for (R, L), v in acc["field"].items():
        inR = masks[R]
        det = np.mean([((G[k] <= L)[inR]).mean() for k in range(n)])
        flip = np.mean([(((G[k] <= L) != (E[k] <= L))[inR]).mean() for k in range(n)])
        assert v["cells"] == int(inR.sum())
        assert abs(v["det"] / v["cells"] - det) < 1e-9 and abs(v["flip"] / v["cells"] - flip) < 1e-9, (R, L)
        if L == limits[0]:
            d = np.abs(G - E); fin = np.isfinite(d) & inR[None]
            assert abs(v["dpl"] / v["dpl_n"] - d[fin].mean()) < 1e-6
    for (d, R, L), v in acc["lines"].items():
        ok = masks[R][:, line_ix[d]]
        flip = np.mean([(((G[k, :, line_ix[d]] <= L) != (E[k, :, line_ix[d]] <= L))[ok]).mean() for k in range(n)])
        assert abs(v["flip"] / v["cells"] - flip) < 1e-9
    print(f"forecast pairs: field and line statistics match brute force for {len(acc['field'])} (R, PL*) cells")
    # random pairs: the closed form 2 p (1 - p) n / (n - 1) is the mean over unordered pairs of [D_i xor D_j]
    pair_sample = [(i, j) for i in range(n) for j in range(i + 1, n)]
    acc = {"field": {}, "lines": {}}
    accumulate_radial(acc, G, None, limits, masks, line_ix, pair_sample)
    for (R, L), v in acc["field"].items():
        inR = masks[R]
        xor = np.mean([(((G[i] <= L) != (G[j] <= L))[inR]).mean() for i, j in pair_sample])
        assert abs(v["flip"] / v["cells"] - xor) < 1e-9, (R, L, v["flip"] / v["cells"], xor)
        if L == limits[0]:
            d = np.stack([np.abs(G[i] - G[j]) for i, j in pair_sample]); fin = np.isfinite(d) & inR[None]
            assert abs(v["dpl"] / v["dpl_n"] - d[fin].mean()) < 1e-6
    print("random pairs: 2 p (1 - p) n / (n - 1) equals the mean xor over unordered pairs; mean |dPL| matches")

    # Loss-change and loss distributions against brute force on the same synthetic fields, both pair modes. The
    # synthetic fields are uniform on 60-100 dB with a 6 dB error, so the |dPL| quantiles, the exceedances at 1-20 dB
    # and the PL CDFs all take non-trivial values; a brute-force pool over the pairs is small here.
    depths = np.arange(nd) * 12.5
    upper = depths <= 30.0
    assert upper.sum() == 3
    fine_edges_pl = (np.arange(int(round(PL_FINE_MAX_DB * PL_BINS_PER_DB))) + 1) / PL_BINS_PER_DB
    n_checked = 0
    for mode, (A, B, prs) in {"forecast": (G, E, [(k, k) for k in range(n)]), "random": (G, G, pair_sample)}.items():
        dist, pl = {}, {}
        accumulate_distribution(dist, pl, A, B, prs, limits, masks, line_ix, upper)
        acc = {"field": {}, "lines": {}}
        accumulate_radial(acc, A, None if mode == "random" else B, limits, masks, line_ix, prs)
        for R, inR in masks.items():
            subsets = {("field",): inR, ("upper",): inR & upper[None, :]}
            for d, jj in line_ix.items():
                m = np.zeros_like(inR); m[:, jj] = inR[:, jj]
                subsets[("line", float(d))] = m
            for key, m in subsets.items():
                pooled = np.concatenate([(B[j].astype(np.float64) - A[i])[m & np.isfinite(B[j] - A[i])] for i, j in prs])
                summ = dist_summary(dist[(R,) + key])
                ad = np.abs(pooled)
                assert summ["cells"] == ad.size and summ["pairs"] == len(prs), (mode, R, key)
                assert abs(summ["mean_abs_dpl_db"] - ad.mean()) < 1e-9 and abs(summ["mean_signed_dpl_db"] - pooled.mean()) < 1e-9
                assert summ["max_abs_dpl_db"] == ad.max()
                for thr in DPL_THRESHOLDS_DB:
                    assert summ["exceedance"][f"{thr:g}"] == np.mean(ad > thr), (mode, R, key, thr)
                for q in DPL_QUANTILES_PCT:
                    exact = float(np.percentile(ad, q, method="inverted_cdf"))
                    assert abs(summ["quantiles_db"][str(q)] - exact) <= 1.0 / DPL_BINS_PER_DB + 1e-9, (mode, R, key, q, summ["quantiles_db"][str(q)], exact)
                h1, _ = np.histogram(ad, bins=np.arange(0.0, DPL_HIST_MAX_DB + 1.0, 1.0))
                h01, _ = np.histogram(ad, bins=np.arange(int(round(DPL_HIST_MAX_DB * 10)) + 1) / 10.0)
                assert summ["hist_1db_counts"] == h1.tolist() and summ["hist_0p1db_counts"] == h01.tolist(), (mode, R, key)
                assert summ["hist_above_counts"] == int(np.count_nonzero(ad >= DPL_HIST_MAX_DB))
                assert sum(summ["hist_1db_counts"]) + summ["hist_above_counts"] == ad.size
                n_checked += 1
            # the field's mean |dPL| is the detection table's mean_abs_dpl_db (float32 sums there)
            v = acc["field"][(R, float(limits[0]))]
            assert abs(dist_summary(dist[(R, "field")])["mean_abs_dpl_db"] - v["dpl"] / v["dpl_n"]) < 1e-4
            vt = np.concatenate([A[i][inR] for i, j in prs]).astype(np.float64)
            ve = np.concatenate([B[j][inR] for i, j in prs]).astype(np.float64)
            row = pl_summary(pl[(R, "truth")], pl[(R, "estimate")], limits)
            assert row["cells"] == vt.size == ve.size and row["pairs"] == len(prs)
            for i, L in enumerate(limits):
                assert abs(row["cdf_truth"][i] - np.mean(vt <= L)) < 1e-12 and abs(row["cdf_estimate"][i] - np.mean(ve <= L)) < 1e-12
                if mode == "forecast":  # the truth CDF is the detection table's detectable fraction
                    v = acc["field"][(R, float(L))]
                    assert abs(row["cdf_truth"][i] - v["det"] / v["cells"]) < 1e-9, (R, L)
            Ft = (vt[:, None] < fine_edges_pl[None, :]).mean(axis=0)
            Fe = (ve[:, None] < fine_edges_pl[None, :]).mean(axis=0)
            assert np.allclose(row["fine_cdf_truth"], [np.mean(vt < x) for x in PL_FINE_GRID_DB], atol=1e-12)
            assert np.allclose(row["fine_cdf_estimate"], [np.mean(ve < x) for x in PL_FINE_GRID_DB], atol=1e-12)
            ks = np.abs(Ft - Fe)
            assert abs(row["ks_distance"] - ks.max()) < 1e-12 and abs(row["ks_at_db"] - fine_edges_pl[int(np.argmax(ks))]) < 1e-9
            assert abs(row["ks_distance_on_pl_grid"] - np.max(np.abs(np.array(row["cdf_truth"]) - np.array(row["cdf_estimate"])))) < 1e-12
            for q in PL_QUANTILES_PCT:
                for vals, qs in ((vt, row["pl_quantiles_truth_db"]), (ve, row["pl_quantiles_estimate_db"])):
                    exact = float(np.percentile(vals, q, method="inverted_cdf"))
                    assert abs(qs[str(q)] - exact) <= 1.0 / PL_BINS_PER_DB + 1e-9, (mode, R, q, qs[str(q)], exact)
                assert abs(row["pl_quantile_shift_db"][str(q)] - (row["pl_quantiles_estimate_db"][str(q)] - row["pl_quantiles_truth_db"][str(q)])) < 1e-12
            assert abs(row["fraction_undefined_or_above_range_truth"] - np.mean(~np.isfinite(vt))) < 1e-12
        dpl_block, pl_block = distribution_tables(dist, pl, limits, sorted(line_ix), 30.0, mode == "forecast")
        assert [r["radius_m"] for r in dpl_block["by_radius"]] == sorted(masks) and len(pl_block["by_radius"]) == len(masks)
        assert len(dpl_block["hist_1db_edges_db"]) == len(dpl_block["by_radius"][0]["field"]["hist_1db_counts"]) + 1
        assert len(dpl_block["hist_0p1db_edges_db"]) == len(dpl_block["by_radius"][0]["field"]["hist_0p1db_counts"]) + 1
        assert len(pl_block["pl_grid_db"]) == len(pl_block["by_radius"][0]["cdf_truth"]) and len(pl_block["fine_grid_db"]) == len(pl_block["by_radius"][0]["fine_cdf_truth"])
        json.dumps({"dpl_distribution": dpl_block, "pl_cdf": pl_block})  # serialisable
        r70 = pl_block["by_radius"][-1]
        f70 = dpl_block["by_radius"][-1]["field"]
        print(f"{mode} pairs: |dPL| quantiles, exceedances, bias, max and histograms match brute force for {n_checked} (R, subset) pools; "
              f"PL CDFs, KS distance ({r70['ks_distance']:.4f} at {r70['ks_at_db']:.1f} dB) and quantile shifts match; "
              f"field median |dPL| {f70['quantiles_db']['50']:.2f} dB, p90 {f70['quantiles_db']['90']:.2f}, P(>6 dB) {f70['exceedance']['6']:.3f}")
    # The histogram quantile against a known exact case: 0.01 dB bins, interpolated.
    acc_q = new_dist()
    add_dist(acc_q, np.array([0.5, 1.5, 2.5, 3.5]))
    assert abs(hist_quantile(acc_q["fine"], 50, 0.01) - 1.5) <= 0.01 + 1e-9 and abs(hist_quantile(acc_q["fine"], 100, 0.01) - 3.5) <= 0.01 + 1e-9
    assert hist_quantile(np.array([0, 0, 5]), 50, 0.01) is None and hist_quantile(np.zeros(3, dtype=int), 50, 0.01) is None
    print("selftest passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default=None, choices=sorted(sites.SITES), help="required unless --selftest")
    ap.add_argument("--setting", default="rd", choices=["rd", "ri"], help="rd: real GEBCO seabed; ri: flat seabed at the median depth")
    ap.add_argument("--freq", type=float, default=15.0)
    ap.add_argument("--env-config", default="env_config_atl3_envobs_v2.json")
    ap.add_argument("--n-profiles", type=int, default=24, help="training-pool profiles, evenly spaced in date")
    ap.add_argument("--n-sources", type=int, default=3, help="source positions drawn by the env's own reset")
    ap.add_argument("--n-bearings", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--line-depths", type=float, nargs="+", default=[25.0, 100.0], help="platform depths for the line statistics (clipped to the water)")
    ap.add_argument("--upper-depth", type=float, default=200.0, help="the upper water column (m) for the |dPL| distribution's 'upper' subset")
    ap.add_argument("--pl-limits", type=float, nargs=3, default=[50.0, 110.0, 2.0], metavar=("LO", "HI", "STEP"))
    ap.add_argument("--radii-km", type=float, nargs="+", default=[10.0, 20.0, 30.0, 45.0, 70.0])
    ap.add_argument("--r-min", type=float, default=1000.0, help="exclude the near field (m)")
    ap.add_argument("--edge-margin", type=float, default=200.0, help="stop the radial this far inside the domain edge (m)")
    ap.add_argument("--n-pair-sample", type=int, default=60)
    ap.add_argument("--ch6-dir", default=str(paths.CACHE),
                    help="directory of <site>_ch6_selected_train_timeonly_my.npz, for --pairs ch6")
    ap.add_argument("--pairs", default="random", choices=["random", "forecast", "ch6"],
                    help="random: pairs of training days (the original statistic); forecast: each truth against its forecast-mode "
                         "estimate c_i + s (c_j - c_i), s = sigma_target / sigma_rand")
    ap.add_argument("--sigma-target-file", default=str(SIGMA_TARGET_FILE), help="site -> sigma_target (m/s), for --pairs forecast")
    ap.add_argument("--max-solves", type=int, default=0, help="stop after this many solves (0 = all), for a timing test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true", help="check the forecast-pair arithmetic on a synthetic pool (no PE) and exit")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.site is None:
        ap.error("--site is required")
    forecast = args.pairs in ("forecast", "ch6")  # a truth against its own estimate

    import gymnasium as gym

    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config

    rd = args.setting == "rd"
    # Both settings load the real seabed (full mode requires it). The ri setting then reduces every
    # slice with the Range-independent mode's own routine (flat seabed at the domain's median water
    # depth, the most common sediment class), so it solves exactly the medium that mode solves.
    ocean_cfg = sites.ocean_block(args.site, 1.0, pool="pool_train", range_dependent=True, observed="true", real_seabed=True)
    cfg = load_config(str(sites.REPO / "experiments" / "paper_b" / args.env_config),
                      overrides=cached_pe(ocean_cfg, mode="full", freq_hz=args.freq))
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    env.reset(seed=args.seed)
    ocean, prop = inner.ocean, inner.propagation
    res_m = float(cfg.propagation.slice_resolution_m)
    flatten = None
    if not rd:
        from marlin.acoustics.cached import CachedPropagation
        flatten = CachedPropagation(prop, ocean, res_m)._range_independent_slice
    sl_db = float(inner.source.source_level)
    log.info("site %s setting %s freq %.0f Hz: domain %.1f x %.1f km, propagation %s, slice resolution %.0f m, source level %.0f dB",
             args.site, args.setting, args.freq, ocean.x_size / 1e3, ocean.y_size / 1e3, type(prop).__name__, res_m, sl_db)

    pool = np.asarray(ocean._sampler.profiles, dtype=np.float64)
    idx = np.unique(np.linspace(0, len(pool) - 1, args.n_profiles).round().astype(int))
    n = len(idx)

    sources = []
    for k in range(args.n_sources):
        env.reset(seed=args.seed + 1 + k)
        p = inner.source.position
        sources.append((float(p[0]), float(p[1]), float(inner.source.depth)))
    bearings = np.arange(args.n_bearings) * 2.0 * np.pi / args.n_bearings + np.pi / args.n_bearings

    limits = np.arange(args.pl_limits[0], args.pl_limits[1] + 1e-9, args.pl_limits[2])
    radii = np.asarray(args.radii_km) * 1e3
    rng = np.random.default_rng(args.seed)
    pair_sample, estimates, fc = None, None, None
    if args.pairs == "ch6":
        d6 = np.load(Path(args.ch6_dir) / f"{args.site}_ch6_selected_train_timeonly_my.npz", allow_pickle=False)
        tdates = [str(x)[:10] for x in d6["truth_dates"]]
        pdates = [str(x)[:10] for x in np.load(sites.SITES[args.site]["pool_train"], allow_pickle=False)["dates"]]
        if len(pdates) != len(pool):
            raise SystemExit("the environment's pool is not the site's training pool")
        z_sim, z_nat = np.asarray(ocean.z_vals, dtype=np.float64), np.asarray(d6["depth_native"], dtype=np.float64)
        sc = np.asarray(d6["sigma_c_native"], dtype=np.float64)
        estimates, members, rms_u = [], [], []
        for k in idx:
            i = tdates.index(pdates[k])
            j = int(d6["sel"][i, int(rng.integers(0, d6["sel"].shape[1]))])
            dev = d6["cand_native"][j].astype(np.float64) - d6["truth_native"][i].astype(np.float64)
            ok = np.isfinite(dev)
            estimates.append(pool[k] + np.interp(z_sim, z_nat[ok], dev[ok]))
            members.append(j)
            rms_u.append(float(np.sqrt(np.mean((dev[ok] / sc[ok]) ** 2))))
        estimates = np.asarray(estimates)
        varying = varying_levels(pool)
        err = estimates - pool[idx]
        fc = {"construction": "corrected chapter-6 selection, candidates from the 1993-2025 site-centre record (ch6_truth pool)", "ch6_file": str(Path(args.ch6_dir) / f"{args.site}_ch6_selected_train_timeonly_my.npz"),
              "members": members, "rms_u_per_truth": rms_u, "realised_std_m_s": pooled_rms(err, varying),
              "realised_std_per_truth_m_s": [pooled_rms(err[k:k + 1], varying) for k in range(n)], "n_varying_levels": int(varying.sum())}
        log.info("ch6 pairs: %d truths, realised error std %.4f m/s, median rms(u) %.3f", n, fc["realised_std_m_s"], float(np.median(rms_u)))
    elif forecast:
        sigma_target = load_sigma_target(args.site, Path(args.sigma_target_file))
        sr = sigma_rand(pool)
        s = sigma_target / sr
        partners, estimates = forecast_estimates(pool, idx, s, rng)
        varying = varying_levels(pool)
        err = estimates - pool[idx]
        err_std = pooled_rms(err, varying)
        fc = {"sigma_target_m_s": sigma_target, "sigma_rand_m_s": sr, "s": s, "realised_std_m_s": err_std,
              "realised_std_per_truth_m_s": [pooled_rms(err[k:k + 1], varying) for k in range(n)],
              "n_varying_levels": int(varying.sum()), "n_pool": int(len(pool)), "partners": [int(j) for j in partners],
              "sigma_target_file": str(args.sigma_target_file),
              "note": "estimate_k = c_i + s (c_j - c_i), i = profiles[k], j = partners[k] (a random other pool profile); sigma_rand = "
                      "pooled std of c_a - c_b over all unordered pool pairs at the varying levels (across-date std > 1e-6, padding "
                      "excluded; marlin.ocean.mismatch.pooled_pair_std); realised_std = the std of the estimate error pooled over "
                      "the selected truths and the varying levels (the error is symmetric about zero, so its RMS, the env's "
                      "last_draw['realised_std'] convention); flip_fraction and mean_abs_dpl_db are between truth and estimate"}
        log.info("forecast pairs: sigma_target %.4f m/s, sigma_rand %.4f m/s over %d of %d levels, s %.4f; realised error std %.4f over %d truths",
                 sigma_target, sr, int(varying.sum()), varying.size, s, err_std, n)
    else:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        pair_sample = [pairs[t] for t in rng.choice(len(pairs), size=min(args.n_pair_sample, len(pairs)), replace=False)]

    def set_profile(profile: np.ndarray) -> None:
        ocean._set_range_independent_field(profile)
        ocean._build_interpolators()
        ocean.bump_field_version()

    # Accumulators over (source, bearing): weighted sums so the result is a per-cell average over all radials.
    acc = {"field": {}, "lines": {}}
    dist, pl_acc = {}, {}  # the source-level-independent distributions (31 Oct 2026)
    dist_pairs = [(k, k) for k in range(n)] if forecast else pair_sample
    radial_meta = []
    t0, n_solves = time.time(), 0
    stop = False
    for si, (sx, sy, sz) in enumerate(sources):
        for theta in bearings:
            ex, ey, length = edge_point(sx, sy, float(theta), ocean.x_size, ocean.y_size, args.edge_margin)
            if length < 2.0 * args.r_min:
                continue
            grids, grids_est, seabed, ranges, depths = [], [], None, None, None

            def solve(profile: np.ndarray) -> np.ndarray:
                nonlocal n_solves, ranges, depths, seabed
                set_profile(profile)
                sl = ocean.get_slice((sx, sy), (ex, ey), resolution=res_m, source_depth=sz, receiver_depth=args.line_depths[0])
                if flatten is not None:
                    sl = flatten(sl)
                r = prop.run(sl, args.freq, sz, args.line_depths[0])
                n_solves += 1
                g = np.asarray(r.pl_grid, dtype=np.float32)
                if ranges is None:
                    ranges, depths = np.asarray(r.ranges, dtype=float), np.asarray(r.depths, dtype=float)
                    if r.bathymetry_section is not None:
                        b = np.asarray(r.bathymetry_section, dtype=float)
                        seabed = np.interp(ranges, np.linspace(0.0, length, b.size), b) if b.size != ranges.size else b
                if g.shape != (ranges.size, depths.size):
                    g = g.T if g.T.shape == (ranges.size, depths.size) else g
                return g

            for k, i in enumerate(idx):
                grids.append(solve(pool[i]))
                if forecast:
                    grids_est.append(solve(estimates[k]))
                if args.max_solves and n_solves >= args.max_solves:
                    stop = True
                    break
            if stop:
                log.info("timing test: %d solves in %.1f s (%.2f s/solve); grid %s", n_solves, time.time() - t0,
                         (time.time() - t0) / n_solves, grids[0].shape)
                env.close()
                return 0
            G = np.stack(grids)  # (n, nr, nd)
            G = np.where(np.isfinite(G), G, np.float32(np.inf))
            E = None
            if forecast:
                E = np.stack(grids_est)
                E = np.where(np.isfinite(E), E, np.float32(np.inf))
            water = np.ones(G.shape[1:], dtype=bool)
            if seabed is not None:
                water = depths[None, :] <= seabed[:, None]
            water &= (ranges >= args.r_min)[:, None]
            radial_meta.append({"source": si, "bearing_deg": float(np.degrees(theta)), "length_m": float(length),
                                "seabed_min_m": None if seabed is None else float(np.min(seabed)),
                                "seabed_max_m": None if seabed is None else float(np.max(seabed))})
            line_ix = {d: int(np.argmin(np.abs(depths - d))) for d in args.line_depths}
            masks = {float(R): water & (ranges <= R)[:, None] for R in radii}
            masks = {R: m for R, m in masks.items() if m.any()}
            accumulate_radial(acc, G, E, limits, masks, line_ix, pair_sample)
            accumulate_distribution(dist, pl_acc, G, E if forecast else G, dist_pairs, limits, masks, line_ix, depths <= args.upper_depth)
            log.info("source %d bearing %.0f deg: %.1f km, seabed %s m; %d solves, %.0f s elapsed", si, np.degrees(theta), length / 1e3,
                     "flat" if seabed is None else f"{np.min(seabed):.0f}-{np.max(seabed):.0f}", n_solves, time.time() - t0)
    env.close()

    def table(d: dict, keys: tuple) -> list[dict]:
        out = []
        for k, v in sorted(d.items()):
            row = dict(zip(keys, k))
            row.update({"cells": v["cells"], "detectable_fraction": v["det"] / v["cells"], "flip_fraction": v["flip"] / v["cells"]})
            if "dpl" in v and v.get("dpl_n"):
                row["mean_abs_dpl_db"] = v["dpl"] / v["dpl_n"]
            out.append(row)
        return out

    field = table(acc["field"], ("radius_m", "pl_limit_db"))
    lines = table(acc["lines"], ("line_depth_m", "radius_m", "pl_limit_db"))
    best = {}
    for R in sorted({r["radius_m"] for r in field}):
        rows = [r for r in field if r["radius_m"] == R]
        top = max(rows, key=lambda r: r["flip_fraction"])
        best[str(int(R))] = {"pl_limit_db": top["pl_limit_db"], "flip_fraction": top["flip_fraction"],
                             "detectable_fraction": top["detectable_fraction"],
                             "source_level_db_at_env_noise": top["pl_limit_db"] + 90.0 + 10.0}
    out = {
        "site": args.site, "setting": args.setting, "freq_hz": args.freq, "env_config": args.env_config,
        "env_source_level_db": sl_db, "env_pl_limit_db": sl_db - 90.0 - 10.0,
        "note": "pl_limit = SL - NL - DT; the env's NL is 90 dB and DT 10 dB, so SL = pl_limit + 100 dB",
        "domain_km": [ocean.x_size / 1e3, ocean.y_size / 1e3], "slice_resolution_m": res_m,
        "profiles": [int(i) for i in idx], "n_profiles": n, "sources_m": sources, "bearings_deg": [float(np.degrees(b)) for b in bearings],
        "radials": radial_meta, "n_solves": n_solves, "elapsed_s": time.time() - t0,
        "field": field, "lines": lines, "max_flip_by_radius": best,
    }
    suffix = ""
    if forecast:
        out["pairs"] = args.pairs
        out["forecast"] = fc
        suffix = "_ch6pairs" if args.pairs == "ch6" else "_fcpairs"
    out["dpl_distribution"], out["pl_cdf"] = distribution_tables(dist, pl_acc, limits, args.line_depths, args.upper_depth, forecast)
    if forecast:  # the pooled truth CDF is the detection table's detectable fraction: the two blocks agree on the same cells
        for row in out["pl_cdf"]["by_radius"]:
            det = {r["pl_limit_db"]: r["detectable_fraction"] for r in field if r["radius_m"] == row["radius_m"]}
            gap = max(abs(row["cdf_truth"][i] - det[float(L)]) for i, L in enumerate(limits))
            if gap > 1e-9:
                log.warning("R %.0f km: truth PL CDF and detectable fraction differ by up to %.2e", row["radius_m"] / 1e3, gap)
    path = Path(args.out) if args.out else HERE / "output" / f"pl_calibration_rd_{args.site}_{int(args.freq)}hz_{args.setting}{suffix}.json"
    path.write_text(json.dumps(out, indent=1))
    log.info("wrote %s (%d solves, %.0f s)", path, n_solves, time.time() - t0)
    for R, b in best.items():
        log.info("R %s km: max flip %.3f at PL* %.0f dB (SL %.0f dB), detectable %.2f", int(R) // 1000, b["flip_fraction"],
                 b["pl_limit_db"], b["source_level_db_at_env_noise"], b["detectable_fraction"])
    for drow, prow in zip(out["dpl_distribution"]["by_radius"], out["pl_cdf"]["by_radius"]):
        f = drow["field"]
        q, ex = f["quantiles_db"], f["exceedance"]
        log.info("R %.0f km: |dPL| median %.2f dB, p90 %.2f, p99 %.2f, max %.1f; P(>3) %.3f P(>6) %.3f P(>10) %.3f; bias %+.3f dB; "
                 "PL CDF: KS %.4f at %.1f dB, median shift %s dB", drow["radius_m"] / 1e3, q["50"], q["90"], q["99"], f["max_abs_dpl_db"],
                 ex["3"], ex["6"], ex["10"], f["mean_signed_dpl_db"], prow["ks_distance"], prow["ks_at_db"],
                 "n/a" if prow["pl_quantile_shift_db"]["50"] is None else f"{prow['pl_quantile_shift_db']['50']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
