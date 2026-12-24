"""The selection of the 200 estimated sound speed fields of one reference date (Paper C, Fig. "sampling").

The former panel (c) (the error level of each field) and the three example fields of (a) are no longer drawn. One
statistic in both panels and both sets: the 5th to 95th percentile, named in the legend. Words replace the symbols
of the legends (+-sigma_c(z) -> "Published forecast error, one standard deviation"; N(0, 1) -> "Target Gaussian
distribution"; L1 and sqrt<u^2> -> "Histogram distance" and "Root mean square"). (b) uses the colours of (a)
(candidates grey, selected blue), shows the one-standard-deviation lines of (a) at u = -1 and +1, and carries a
second axis in sound speed: u times the mean of sigma_c(z) over all water cells (each value of u has equal weight in
the histogram, so this is the scale that the histogram itself averages over). The conversion is exact only at depths
where sigma_c(z) equals that mean (2.05 m/s at ATL3; sigma_c ranges from 0.87 to 3.09 m/s over depth), which the
axis label and the caption state. The data, the checks and the macro file are unchanged:
numbers_paper_figsampling.tex is written byte for byte as before (the macros of the former panel (c) and of the
example fields are still computed and written).

Revision of 26 Nov 2026: the label of the second axis of (b) says that the forecast error it uses is the mean ("at
the mean published forecast error of 2.1 m/s", was "at a forecast error of 2.1 m/s"), the name the legend of both
panels gives the dashed lines, so the axis reads against (a), where that error changes with depth. Data, checks and
macros are unchanged.

One site and one reference date of the held-out sets: ATL3, 24 August 2025 (index 22 of the 45 held-out dates, the
middle of the block). The figure draws what was run, from the stored sets and the record of every model day:

(a) Sound speed difference c_k - c_true against depth at the centre column of the domain (0 N, 10 W): one light-grey
    band (5th to 95th percentile of the candidate fields at each model level), one translucent blue band with thin
    edges (5th to 95th percentile of the 200 selected fields) with its median line, and +-sigma_c(z), the published
    forecast error stored with the set (sigma_c_native).
(b) Share of the values u = (c_k - c_true) / sigma_c(z) in the 42 bins of the selection (40 bins of width 0.2 on
    [-4, 4] and the two open bins beyond), over every column and level with water: the candidate fields (grey fill),
    the 200 selected fields (translucent blue fill with a blue outline) and the probability of each bin under N(0, 1)
    (dots); dashed lines at u = -1 and +1. The L1 distance of the text and the root-mean-square of u stand in one
    legend box, with word headers.

Not drawn since 25 Nov 2026 (the numbers are still computed for the macros and the record):
(c) The bridge to the sensitivity test (fig:pmm): the mismatch level L of EACH FIELD, L = root-mean-square of u over
    the column and level pairs with water (the quantity of the pre-filter and of the level axis of fig:pmm), as the
    share of fields per bin, in three lanes on one square-root L axis (the scale and tick values of fig:pmm):
      lane 1  the candidate fields (the 3,000 drawn from those within the pre-filter limit);
      lane 2  the 200 selected fields, of which the benchmark estimate of an episode is one (diamond: median, line:
              smallest to largest);
      lane 3  the stored fields of the held-out sets of the site, without the field of the date itself: every field
              selected for any of the 45 held-out dates. benchmark_cur5_mismatch.py takes the nearest, the graded and
              the farthest field of the sensitivity test from exactly this set (patch_estimate: rms_u[i] of
              levels_<site>.npz with same_date masked; nanargmin, nanargmax, the 20 nearest to the level). Circles:
              the nearest and the farthest field of this reference date.
    The vertical line is the pre-filter limit (alpha of the set, 2.5). Levels of lanes 1 and 2: computed here from the
    record of every model day (the array the pre-filter of the builder used). Levels of lane 3: read from
    output/benchmark_cur5_mismatch/levels_<site>.npz, the file the test reads; the script stops unless the levels of
    the 200 selected fields in that file equal the levels computed here, unless every stored field is one of the days
    allowed as a candidate of this date, and unless the farthest level equals the level recorded in the episodes of
    this reference date (cur5_s3_seed45_final__farthest.json, where that record exists).

The former panel (a) (absolute sound speed) was removed on 21 Nov 2026 (referee: it showed only the shape of the
profile, which the site figure gives); the labels fig:sampling_a, _b, _c now name the panels above.

Bands of (a): at each model level of the centre column the 5th, 50th and 95th percentiles over the fields of a set
(numpy.percentile, linear interpolation between order statistics). Nothing is filtered or smoothed; the percentiles
of neighbouring levels are joined by straight lines. The sets differ in more than colour: the candidate band is a
grey fill without edges or median, the selected band has edges and a median line.

The three single fields (not drawn since 25 Nov 2026; kept in the record and the macro fspSampleFields) are chosen by
a fixed rule: the selected fields are ordered by date, the fields at the five
evenly spaced ranks round(linspace(0, K - 1, 5)) are taken as before, and the first, the middle and the last of
those five are drawn (the earliest, the median and the latest selected field in date order).

Depth axis of (a): one continuous axis from the shallowest model level (0.5 m) to 4000 m on a cube-root scale
(labelled as such), with no break; the legend stands above the axes, where no data lie. Chosen from the data: of the linear, square-root, cube-root and logarithmic scales,
the model levels of the centre column (46 levels, 0.5 m to 3992 m) are most evenly spaced on the cube-root scale
(coefficient of variation of the spacing 0.51, against 1.35, 0.78 and 0.79; checked by an assert in main), so every
computed percentile has about the same height. The upper 200 m takes a third of the axis and the upper 500 m 47 %
(square root: 35 %, linear: 12 %). Labelled ticks at 0.5, 10, 100, 500, 1000, 2000 and 4000 m, at least 0.3 in apart
(referee: 50 and 100 m were squeezed together); unlabelled ticks at 50 and 200 m.

Bins of (c): 0.05 wide in the square root of L, so every bin has the same width on the axis and the drawn area of a
bin is proportional to its share. The three lanes have one share scale.

The candidate fields are the fields the builder offered to the selection, reconstructed exactly: the days allowed for
the date (before the first training date, or in the held-out block, without the date itself), the pre-filter
rms(u) <= 2.5, and the builder's own subsample of 3,000 (build_ch6_selected_volume.py: stream(site, block, i, 0)).
The script repeats the selection (ch6_selection.select_histogram_matched with stream(site, block, i, 1)) and stops
unless it returns the stored set, the stored L1 and the stored root-mean-square.

Reads cache/atl3_ch6_volume_eval_my.{npz,npy} and cache/atl3_field3d.npz (prog-v2 worktree),
cache/atl3_ch6_volume_my.npz (ch6-ssp worktree; an external drive) and output/benchmark_cur5_mismatch/levels_atl3.npz.
Writes figures/generated/paper_sampling.{pdf,png}, the panels paper_sampling_{a,b}.{pdf,png},
paper_sampling_panels.tex, paper_sampling_numbers.json and numbers_paper_figsampling.tex (macros, prefix fsp) in the
manuscript folder.
Run: python experiments/paper_c/figures/fig_paper_sampling.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import importlib.util
import json
import math
from statistics import NormalDist
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from style import COLORS, INK, MIN_TEXT_PT, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "paper_sampling"
SITE, SITE_NAME, DATE, BLOCK = "atl3", "ATL3", "2025-08-24", "eval"
CACHE = paths.CACHE           # the sets as installed for the runs
BUILD = paths.CH6_BUILD                                                 # the builder and the record of every day
MACROS = OUT.parents[1] / "numbers_paper_figsampling.tex"
BLUE, SINGLE, GREY_DARK = COLORS["primary"], COLORS["warning"], "0.38"
BAND_GREY = "0.86"                                               # candidates: 5th to 95th percentile
SEL_ALPHA = 0.30                                                 # selected fields: one translucent blue in (a) and (b)
DASH, SHORT_DASH = (0, (5, 2.2)), (0, (2.2, 1.1))
PERCENTILES = (5.0, 50.0, 95.0)                                  # the band and the median, at each level
N_RANKS = 5                                                      # evenly spaced ranks in date order (rule: sample_rows) ...
N_SAMPLE = 3                                                     # ... of which the first, the middle and the last are drawn
LEVELS = PAPER_C / "output" / "benchmark_cur5_mismatch"          # the levels and records of the sensitivity test
L_BIN_SQRT = 0.05                                                # (c): bin width in the square root of the level
L_MAX = 4.2                                                      # (c): right end of the level axis
L_TICKS = (0, 1, 2, 4)                                           # (c): the tick values of fig:pmm (0, 1, 2, 4, 8, 16) within the axis
Z_MAX = 4000.0
#: Kept for main.tex, whose caption of 20 Nov 2026 names the depth at which the old two-piece axis changed scale. The
#: axis is continuous since 21 Nov 2026 and nothing is drawn at this depth; drop the macro with that caption sentence.
Z_BREAK_OLD = 500.0
NUMBER_WORDS = {3: "three", 5: "five", 6: "six", 7: "seven", 8: "eight"}
MONTHS = "January February March April May June July August September October November December".split()

#: Depth scales compared for the axis of (a) and (b): forward functions on depth in metres.
DEPTH_SCALES = {"linear": lambda v: v, "square root": np.sqrt, "cube root": np.cbrt, "logarithmic": np.log}
DEPTH_SCALE = "cube root"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def level_spacing(z: np.ndarray) -> dict:
    """For each depth scale, on an axis from the first level to Z_MAX: the coefficient of variation of the spacing of
    the model levels (0 if the levels are evenly spaced), and the share of the axis above 10 m, 100 m, 500 m and 1000 m."""
    out = {}
    top = float(z[0])
    for name, f in DEPTH_SCALES.items():
        y = (f(z) - f(top)) / (f(Z_MAX) - f(top))
        gaps = np.diff(y)
        out[name] = {"cv": float(gaps.std() / gaps.mean()),
                     **{f"share_to_{int(d)}m": float(np.interp(d, z, y) - y[0]) for d in (10.0, 100.0, 500.0, 1000.0)}}
    return out


def sample_rows(order_by_date: np.ndarray, n: int) -> np.ndarray:
    """The fixed rule for the single fields: evenly spaced ranks of the selected fields ordered by date."""
    ranks = np.round(np.linspace(0, order_by_date.size - 1, n)).astype(int)
    assert np.unique(ranks).size == n
    return order_by_date[ranks]


def data() -> dict:
    ch6 = load_module(paths.SIM / "src/marlin/ocean/ch6_selection.py", "ch6_selection_as_built")
    builder = (PAPER_C / "build_ch6_selected_volume.py").read_text()
    for line in ("SEED = 20261113", "ALPHA = 2.5", 'POLISH = {"overflow": True, "polish_iters": 100000, "polish_tol": 1.0}'):
        assert line in builder, line
    assert (ch6.N_BINS, ch6.HALF_WIDTH_SIGMA, ch6.RESTARTS, ch6.SWAP_ITERS) == (40, 4.0, 25, 2000)
    d = np.load(CACHE / f"{SITE}_ch6_volume_{BLOCK}_my.npz", allow_pickle=False)
    at = json.loads(str(d["attrs_json"]))
    assert (at["alpha"], at["n_candidates"], at["K"], at["seed"]) == (2.5, 3000, 200, 20261113)
    alpha, n_cand, K, seed = float(at["alpha"]), int(at["n_candidates"]), int(at["K"]), int(at["seed"])

    def stream(i: int, k: int) -> np.random.Generator:        # build_ch6_selected_volume.stream
        return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(SITE.encode()), 0 if BLOCK == "train" else 1, i, k]))

    dates = [str(x)[:10] for x in d["truth_dates"]]
    i = dates.index(DATE)
    assert not bool(d["expanded"][i]), "the set of this date was expanded with analysis fields: the pool below is not the pool as built"
    mask, depth = d["water_mask"], d["depth_native"].astype(np.float64)
    sc = d["sigma_c_native"].astype(np.float64)
    scale = np.broadcast_to(sc, mask.shape)[mask]

    f3 = np.load(CACHE / f"{SITE}_field3d.npz", allow_pickle=False)
    fa = f3["c"][[str(x)[:10] for x in f3["dates"]].index(DATE)].astype(np.float64)
    zs = f3["depths"].astype(np.float64)
    tr = np.empty(mask.shape)
    for a in range(mask.shape[0]):
        for b in range(mask.shape[1]):
            tr[a, b] = np.interp(depth, zs, fa[a, b])
    truth = tr[mask]

    vol = np.load(BUILD / "experiments/paper_c/cache" / f"{SITE}_ch6_volume_my.npz", allow_pickle=False)
    times = vol["times"].astype("datetime64[D]")
    assert np.allclose(vol["depth"], depth) and np.abs(vol["lat"] - f3["lat"]).max() < 1e-3 and np.abs(vol["lon"] - f3["lon"]).max() < 1e-3
    C = vol["c"]
    assert (np.isfinite(C).all(axis=0) == mask).all()
    Cf = C.reshape(C.shape[0], -1)[:, mask.ravel()]
    t_hist = int(np.searchsorted(times, np.datetime64(at["first_training_date"])))
    t_lo = int(np.searchsorted(times, np.datetime64(dates[0])))
    t_hi = int(np.searchsorted(times, np.datetime64(dates[-1]), side="right")) - 1
    tt = np.arange(times.size)
    allowed = tt[(tt < t_hist) | ((tt >= t_lo) & (tt <= t_hi))]
    t0 = int(np.searchsorted(times, np.datetime64(DATE)))
    al = allowed[allowed != t0]
    u_all = (Cf[al].astype(np.float64) - truth[None, :]) / scale[None, :]
    stat = np.sqrt((u_all**2).mean(axis=1))
    passed = np.flatnonzero(stat <= alpha)
    assert passed.size == int(d["stat_kept"][i])
    keep = np.sort(stream(i, 0).choice(passed, size=n_cand, replace=False)) if passed.size > n_cand else passed
    u_pool = u_all[keep]

    # the selection, repeated: it must return the stored set
    res = ch6.select_histogram_matched(u_pool, 1.0, K=K, rng=stream(i, 1), overflow=True, polish_iters=100000, polish_tol=1.0)
    idx = np.asarray(res.indices)
    stored_days = sorted(str(d["used_dates"][r])[:10] for r in d["sel"][i])
    assert sorted(str(x) for x in times[al[keep[idx]]]) == stored_days, "the repeated selection differs from the stored set"
    assert res.l1 == int(d["stat_l1"][i]) and res.l1 <= 2 * res.l1_before_polish
    u_sel = u_pool[idx]
    assert abs(float(np.sqrt((u_sel**2).mean())) - float(d["stat_rms_u"][i])) < 1e-9
    # the stored fields of the set hold the same values where there is water
    rec = np.load(CACHE / f"{SITE}_ch6_volume_{BLOCK}_my.npy", mmap_mode="r")
    stored = np.asarray(rec[np.sort(d["sel"][i])], dtype=np.float64).reshape(K, -1)[:, mask.ravel()]
    assert np.allclose(np.sort(((stored - truth[None, :]) / scale[None, :]).ravel()), np.sort(u_sel.ravel()), atol=1e-6)

    # the 42 bins of the selection and the L1 distance of the text (shares)
    edges = ch6.histogram_edges(1.0, ch6.N_BINS, ch6.HALF_WIDTH_SIGMA)
    cdf = ch6.gaussian_cdf(edges, 1.0)
    qb = np.concatenate([[cdf[0]], np.diff(cdf), [1.0 - cdf[-1]]])

    def shares(u):
        h = ch6.candidate_histograms_overflow(u.reshape(1, -1), edges)[0]
        return h / h.sum()

    p_sel, p_pool = shares(u_sel), shares(u_pool)
    l1_sel, l1_pool = float(np.abs(p_sel - qb).sum()), float(np.abs(p_pool - qb).sum())
    assert abs(l1_sel - res.l1 / u_sel.size) < 42.0 / u_sel.size          # the builder's integer counts, as shares

    ci = mask.shape[0] // 2, mask.shape[1] // 2                            # the centre column
    lev = np.flatnonzero(mask[ci])
    cc = C[:, ci[0], ci[1], :][:, lev].astype(np.float64)
    n_lev = mask.sum(axis=(0, 1))
    rms_z = np.array([np.sqrt(np.mean(((C[al[keep[idx]]][:, mask[:, :, k], k].astype(np.float64) - tr[mask[:, :, k], k][None, :]) ** 2)))
                      if n_lev[k] else np.nan for k in range(depth.size)])
    years = times[al[keep]].astype("datetime64[Y]").astype(int) + 1970
    years_sel = times[al[keep[idx]]].astype("datetime64[Y]").astype(int) + 1970
    l1_dates = d["stat_l1"] / (K * mask.sum())
    sel_t = al[keep[idx]]                                              # day of each selected field, in the row order of c_sel

    # the level of each field (root-mean-square of u over W): candidates and selected fields from the array of the
    # pre-filter above; the stored fields of the held-out sets from the file of the sensitivity test
    lv = np.load(LEVELS / f"levels_{SITE}.npz", allow_pickle=False)
    assert [str(x) for x in lv["truth_dates"]] == dates and [str(x) for x in lv["used_dates"]] == [str(x)[:10] for x in d["used_dates"]]
    row, same = lv["rms_u"][i].astype(np.float64), lv["same_date"][i]
    assert np.allclose(np.sort(row[d["sel"][i]]), np.sort(stat[keep[idx]]), atol=2e-3), "levels of the selected fields differ from the test's file"
    assert np.unique(d["sel"]).size == row.size, "a stored field belongs to no held-out set"
    assert (d["used_source"] == 0).all(), "a stored field is an analysis field: lane 3 of (c) would hold fields that are no candidate days"
    day_stat = {str(t): float(v) for t, v in zip(times[al], stat)}       # every day allowed as a candidate of this date
    used = [str(x)[:10] for x in d["used_dates"]]
    assert all(u in day_stat for u, sm in zip(used, same) if not sm), "a stored field is not an allowed candidate day of this date"
    assert np.allclose([day_stat[u] for u, sm in zip(used, same) if not sm], row[~same], atol=2e-3)
    s_lv = np.where(same, np.nan, row)                                  # benchmark_cur5_mismatch.patch_estimate
    r_near, r_far = int(np.nanargmin(s_lv)), int(np.nanargmax(s_lv))
    held = {"n_stored": int((~same).sum()), "n_same_date": int(same.sum()), "L_stored": row[~same],
            "nearest": {"L": float(s_lv[r_near]), "day": used[r_near], "selected_for": [dates[j] for j in range(len(dates)) if r_near in d["sel"][j]],
                        "in_selected_set_of_date": bool(r_near in d["sel"][i]), "in_candidates_drawn": bool(used[r_near] in {str(t) for t in times[al[keep]]})},
            "farthest": {"L": float(s_lv[r_far]), "day": used[r_far], "selected_for": [dates[j] for j in range(len(dates)) if r_far in d["sel"][j]],
                         "in_selected_set_of_date": bool(r_far in d["sel"][i]), "within_prefilter": bool(day_stat[used[r_far]] <= alpha)},
            "stored_beyond_prefilter": int((row[~same] > alpha).sum()),
            "stored_in_selected_set_of_date": int(np.isin(np.flatnonzero(~same), d["sel"][i]).sum())}
    # the episodes of the test at this reference date, where the record exists: the level each one observed
    held["recorded"] = {}
    for cond in ("farthest", "sigma2", "nearest", "sigma1", "sigma3"):
        f = LEVELS / f"cur5_s3_seed45_final__{cond}.json"
        if f.exists():
            eps = [e["profile_draw"] for e in json.loads(f.read_text())["episodes"] if e["site"] == SITE and e["profile_draw"].get("reference_index") == i]
            held["recorded"][cond] = {"levels": [float(e["level_rms_u"]) for e in eps], "benchmark_member_levels": [float(e["benchmark_member_rms_u"]) for e in eps]}
    for cond, key in (("farthest", "farthest"), ("nearest", "nearest")):
        for v in held["recorded"].get(cond, {}).get("levels", []):
            assert abs(v - held[key]["L"]) < 1e-6, (cond, v, held[key]["L"])
    return {
        "L_pool": stat[keep], "L_sel": stat[keep[idx]], "held": held,
        "sel_order_by_date": np.argsort(sel_t, kind="stable"), "sel_dates": [str(x) for x in times[sel_t]],
        "i": i, "n_dates": len(dates), "K": K, "alpha": alpha, "depth": depth[lev], "sigma": sc[lev], "sigma_all": sc, "depth_all": depth,
        # the scale of the sound speed axis of (b): sigma_c over every water cell of W, each with the weight of one value of u
        "sigma_mean_W": float(scale.mean()), "sigma_rms_W": float(np.sqrt(np.mean(scale**2))),
        "sigma_range_W": [float(scale.min()), float(scale.max())],
        "c_true": tr[ci][lev], "c_pool": cc[al[keep]], "c_sel": cc[al[keep[idx]]], "edges": edges, "qb": qb, "p_sel": p_sel, "p_pool": p_pool,
        "l1_sel": l1_sel, "l1_pool": l1_pool, "l1_before": res.l1_before_polish / u_sel.size, "polish_swaps": int(res.polish_swaps),
        "rms_sel": float(np.sqrt((u_sel**2).mean())), "rms_pool": float(np.sqrt((u_pool**2).mean())),
        "rms_dc_sel": float(np.sqrt(np.mean((u_sel * scale[None, :]) ** 2))),
        "rms_dc_pool": float(np.sqrt(np.mean((u_pool * scale[None, :]) ** 2))),
        "mean_sel": float(u_sel.mean()), "mean_pool": float(u_pool.mean()),
        "allowed": int(al.size), "passed": int(passed.size), "pool": int(keep.size), "values_per_field": int(mask.sum()),
        "columns": int(mask.any(axis=2).sum()), "levels_centre": int(lev.size), "lat": float(f3["lat"][ci[0]]), "lon": float(f3["lon"][ci[1]]),
        "rms_z_over_sigma": (rms_z / sc), "columns_by_level": n_lev, "pool_years": [int(years.min()), int(years.max())], "sel_years": [int(years_sel.min()), int(years_sel.max())],
        "pool_in_block": int((al[keep] >= t_lo).sum()), "sel_in_block": int((al[keep[idx]] >= t_lo).sum()),
        "stat_pool": [float(stat[keep].min()), float(np.median(stat[keep])), float(stat[keep].max())],
        "stat_sel": [float(stat[keep[idx]].min()), float(np.median(stat[keep[idx]])), float(stat[keep[idx]].max())],
        "l1_dates": [float(l1_dates.min()), float(np.median(l1_dates)), float(l1_dates.max())],
        "l1_dates_above_tenth": int((l1_dates > 0.1).sum()),
        "rms_dates": [float(d["stat_rms_u"].min()), float(d["stat_rms_u"].max())],
    }


def main() -> int:
    apply_style()
    D = data()
    z, c_true = D["depth"], D["c_true"]
    assert (z <= Z_MAX).all(), "a level of the centre column lies below the depth axis"
    spacing = level_spacing(z)
    assert min(spacing, key=lambda k: spacing[k]["cv"]) == DEPTH_SCALE, spacing     # the reason for the scale of the axis

    # what (a) draws: percentiles over the fields of each set at each level (the single fields: record only)
    rows = sample_rows(D["sel_order_by_date"], N_RANKS)[[0, N_RANKS // 2, N_RANKS - 1]]
    assert rows.size == N_SAMPLE
    pct_d = {k: np.percentile(D[f"c_{k}"] - c_true[None, :], PERCENTILES, axis=0) for k in ("pool", "sel")}

    W = TEXT_WIDTH_IN
    # 25 Nov 2026: two panels. (a) carries its legend above the axes, where no data lie; (b) carries its second axis
    # (sound speed) above the axes and its legend box inside, over the empty top of the share axis.
    top, ax_h, xlab, above = 0.04, 2.50, 0.36, 0.52
    H = top + above + ax_h + xlab
    fig = plt.figure(figsize=(W, H))

    def rect(x, w):
        return [x / W, xlab / H, w / W, ax_h / H]

    X_A, W_A = 0.56, 2.70
    X_B, W_B = 4.02, 3.08
    ax_a, ax_b = fig.add_axes(rect(X_A, W_A)), fig.add_axes(rect(X_B, W_B))
    PCT = "5th to 95th percentile"                                    # the one statistic of the bands of (a) and (b)
    # Revision of 1 Dec 2026: sigma_c is the target error (no sound speed error is published), and the dashed lines show
    # it at the statistic of the bands, the 5th and 95th percentiles of a Gaussian error, +-Z95 sigma_c(z) in (a) and u
    # = +-Z95 in (b). The fit numbers left the legend of (b) for the caption (macros fspLoneSelected, fspLonePool,
    # fspRmsSelected, fspRmsPool), and the legend of (a) moved inside its axes.
    Z95 = 1.0  # one standard deviation of the target error
    SD_NAME = "Target error,\none standard deviation"
    key_pool = Patch(fc=BAND_GREY, ec="none")
    key_sel = (Patch(fc=BLUE, alpha=SEL_ALPHA, ec="none"), Line2D([], [], color=BLUE, lw=1.5))
    key_sd = Line2D([], [], color=INK, lw=1.0, ls=DASH)

    # ---------------------------------------------------------------- (a) differences from the water of the date
    ax_a.fill_betweenx(z, pct_d["pool"][0], pct_d["pool"][2], fc=BAND_GREY, ec="none", lw=0, zorder=1)
    ax_a.fill_betweenx(z, pct_d["sel"][0], pct_d["sel"][2], fc=BLUE, alpha=SEL_ALPHA, ec="none", lw=0, zorder=2)
    for r in (0, 2):
        ax_a.plot(pct_d["sel"][r], z, color=BLUE, lw=0.5, zorder=3)
    ax_a.axvline(0.0, color=INK, lw=0.5, zorder=3.5)
    ax_a.plot(pct_d["sel"][1], z, color=BLUE, lw=1.5, zorder=6)
    for sign in (-1.0, 1.0):
        ax_a.plot(sign * Z95 * D["sigma"], z, color="white", lw=2.0, zorder=7)
        ax_a.plot(sign * Z95 * D["sigma"], z, color=INK, lw=1.0, ls=DASH, zorder=8)
    lo = min(float(np.min(a)) for a in (pct_d["pool"], pct_d["sel"], -Z95 * D["sigma"]))
    hi = max(float(np.max(a)) for a in (pct_d["pool"], pct_d["sel"], Z95 * D["sigma"]))
    # the right limit leaves room for the legend in the lower right, where below 1000 m no band reaches
    ax_a.set_xlim(math.floor(lo), max(math.ceil(hi), 14))
    ax_a.xaxis.set_major_locator(mpl.ticker.MultipleLocator(4))
    ax_a.set_xlabel("Sound speed difference $c_k - c_\\mathrm{true}$ ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
    ax_a.set_yscale("function", functions=(np.cbrt, lambda v: np.power(v, 3.0)))
    ax_a.set_ylim(Z_MAX, float(z[0]))                                 # from the shallowest model level: nothing is drawn above it
    ticks = [float(z[0]), 10, 100, 500, 1000, 2000, 4000]
    ax_a.set_yticks(ticks, [f"{v:.1f}" if v < 1 else str(v) for v in ticks])
    ax_a.set_yticks([50, 200], minor=True)
    ax_a.tick_params(axis="y", which="minor", length=2.0, labelleft=False)
    ax_a.set_ylabel("Depth (m), cube-root scale", labelpad=2)
    ax_a.grid(False)
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)
    leg_a = ax_a.legend([key_pool, key_sel, key_sd], ["Candidate fields", "Selected fields,\nmedian line", SD_NAME],
                        title=PCT, title_fontsize=MIN_TEXT_PT, loc="lower right", ncol=1, frameon=False, alignment="left",
                        handlelength=1.5, handleheight=0.75, handletextpad=0.5, labelspacing=0.30, borderpad=0.0, borderaxespad=0.3)
    leg_a.set_zorder(10)

    # ---------------------------------------------------------------- (b) the 42 bins of the selection
    e = D["edges"]
    w = float(e[1] - e[0])
    gap, tail_w = 0.2, 0.4
    left = np.concatenate([[e[0] - gap - tail_w], e[:-1], [e[-1] + gap]])
    width = np.concatenate([[tail_w], np.full(e.size - 1, w), [tail_w]])
    centre = left + width / 2
    ax_b.bar(left, 100 * D["p_pool"], width=width, align="edge", color=BAND_GREY, lw=0, zorder=1)            # as in (a)
    ax_b.bar(left, 100 * D["p_sel"], width=width, align="edge", color=BLUE, alpha=SEL_ALPHA, lw=0, zorder=2)
    for sl in (slice(0, 1), slice(1, -1), slice(-1, None)):           # the outline of the selected set: tails apart
        xs = np.concatenate([left[sl], [left[sl][-1] + width[sl][-1]]])
        ax_b.stairs(100 * D["p_sel"][sl], xs, color=BLUE, lw=0.8, zorder=3, baseline=0)
    ax_b.plot(centre, 100 * D["qb"], ls="none", marker="o", ms=2.3, mfc=INK, mec="none", zorder=5)
    ax_b.set_xlim(left[0] - 0.15, left[-1] + tail_w + 0.15)
    ax_b.set_xticks([centre[0], -2, 0, 2, centre[-1]], ["< \N{MINUS SIGN}4", "\N{MINUS SIGN}2", "0", "2", "> 4"])
    ax_b.set_xlabel("Standardised error $u$", labelpad=1)
    ax_b.set_ylabel("Share of values of $u$ (%)", labelpad=2)
    ax_b.grid(False)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)

    # the second axis: u in sound speed at the mean of sigma_c over all water cells (each value of u has one weight in
    # the histogram); its ticks lie on the closed bins, |u| <= 4, never on the open bins drawn beyond
    s_mean = D["sigma_mean_W"]
    sec = ax_b.secondary_xaxis("top", functions=(lambda u: u * s_mean, lambda dcv: dcv / s_mean))
    top_ticks = [t for t in (-8, -4, 0, 4, 8) if abs(t / s_mean) <= float(e[-1])]
    assert len(top_ticks) == 5, (s_mean, top_ticks)
    sec.set_xticks(top_ticks, [f"{t:d}".replace("-", "\N{MINUS SIGN}") for t in top_ticks])
    sec.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    sec.set_xlabel(f"Sound speed difference ($\\mathrm{{m\\,s^{{-1}}}}$)\nat the mean target error of {s_mean:.1f} $\\mathrm{{m\\,s^{{-1}}}}$",
                   labelpad=3, linespacing=1.05)

    # one legend box for (b): key, name and the two statistics of each distribution in words, as a small table; the
    # last row (the dashed lines) spans the value columns. Sizes in points; the widths of the columns are measured, and
    # the top of the share axis is set so that the box, anchored in the upper left corner, ends CLEAR_PT above the
    # highest drawn value.
    renderer = fig.canvas.get_renderer()
    prop = mpl.font_manager.FontProperties(size=MIN_TEXT_PT)

    def text_width(t: str) -> float:
        return renderer.get_text_width_height_descent(t, prop, ismath="$" in t)[0] * 72.0 / fig.dpi

    head = (("", ""), ("", ""))                                       # 1 Dec 2026: the fit numbers are in the caption
    table = [("sel", "Selected fields", "", ""),
             ("pool", "Candidate fields", "", ""),
             ("target", "Target Gaussian distribution", "", "")]
    SD_NAME_B = "Target error, one standard deviation"
    KEY_W, ROW_H, HEAD_H, GAP, PAD, CLEAR_PT, BORDER_PT = 14.0, 11.0, 9.6, 7.0, 3.0, 5.0, 2.0
    col_w = [max(text_width(r[1]) for r in table)] + [max([text_width(r[j]) for r in table] + [text_width(h) for h in head[j - 2]])
                                                      for j in (2, 3)]
    x_name = PAD + KEY_W + 4.0
    x_right = [x_name + col_w[0], x_name + col_w[0]]
    box_w = max(x_right[1], x_name + text_width(SD_NAME_B)) + PAD
    HEAD_H = 0.0
    box_h = 2 * HEAD_H + (len(table) + 1) * ROW_H + 2 * PAD
    da = DrawingArea(box_w, box_h, 0, 0)
    for i_row, (kind, name, l1, rms) in enumerate(table + [("sd", SD_NAME_B, "", "")]):
        y = box_h - PAD - 2 * HEAD_H - (i_row + 1) * ROW_H + 3.0     # the baseline of the row
        yc = y + 2.6
        if kind == "sel":
            da.add_artist(Rectangle((PAD, yc - 3.2), KEY_W, 6.4, fc=BLUE, alpha=SEL_ALPHA, ec="none"))
            da.add_artist(Rectangle((PAD, yc - 3.2), KEY_W, 6.4, fc="none", ec=BLUE, lw=0.8))
        elif kind == "pool":
            da.add_artist(Rectangle((PAD, yc - 3.2), KEY_W, 6.4, fc=BAND_GREY, ec="none"))
        elif kind == "target":
            da.add_artist(Line2D([PAD + KEY_W / 2], [yc], ls="none", marker="o", ms=2.6, mfc=INK, mec="none"))
        else:
            da.add_artist(Line2D([PAD, PAD + KEY_W], [yc, yc], color=INK, lw=1.0, ls=DASH))
        da.add_artist(mpl.text.Text(x_name, y, name, ha="left", va="baseline", fontsize=MIN_TEXT_PT, color=INK))
        for xr, t in zip(x_right, (l1, rms)):
            if t:
                da.add_artist(mpl.text.Text(xr, y, t, ha="right", va="baseline", fontsize=MIN_TEXT_PT, color=INK))
    box = AnchoredOffsetbox(loc="upper left", child=da, pad=0.0, borderpad=BORDER_PT / MIN_TEXT_PT, frameon=True, prop=prop)
    box.patch.set(fc="white", ec="0.45", lw=0.5)
    ax_b.add_artist(box)
    peak = 100 * max(float(D["p_sel"].max()), float(D["p_pool"].max()), float(D["qb"].max()))
    free_pt = ax_h * 72.0 - BORDER_PT - box_h - CLEAR_PT
    assert box_w + 2 * BORDER_PT <= W_B * 72.0, "the legend box of (b) is wider than the axes"
    y_top = peak * ax_h * 72.0 / free_pt
    ax_b.set_ylim(0, y_top)
    # the one-standard-deviation lines of (a), at u = -1 and +1, from the axis to just under the legend box; the share
    # axis is labelled only where data are drawn, below the box
    y_line = y_top * free_pt / (ax_h * 72.0)
    ax_b.set_yticks(np.arange(0, y_line + 1e-9, 2))
    for sign in (-1.0, 1.0):
        ax_b.plot([sign * Z95] * 2, [0.0, y_line], color=INK, lw=1.0, ls=DASH, zorder=4)

    # the level of each field (former panel (c)): not drawn since 25 Nov 2026, kept in the record below
    held = D["held"]
    sets = [("Candidate fields", D["L_pool"]), ("Selected for this date", D["L_sel"]), ("Selected for any held-out date", held["L_stored"])]
    assert max(float(v.max()) for _, v in sets) < L_MAX and D["alpha"] < L_MAX
    edges_l = np.arange(0.0, math.sqrt(L_MAX) + L_BIN_SQRT, L_BIN_SQRT) ** 2
    share_l = [100.0 * np.histogram(v, bins=edges_l)[0] / v.size for _, v in sets]
    assert all(abs(sh.sum() - 100.0) < 1e-9 for sh in share_l)

    save(fig, NAME, exts=("pdf", "png"))
    # invisible marks give the two panels one height, so the subfigures align in the manuscript
    marks = lambda x, w: [fig.text((x + w / 2) / W, yy / H, ".", alpha=0.0, fontsize=1) for yy in (H - 0.02, 0.03)]  # noqa: E731
    sizes = save_panels(fig, [("a", [ax_a] + marks(X_A, W_A)), ("b", [ax_b] + marks(X_B, W_B))], NAME)

    caps = {"a": "Sound speed difference at the site centre.", "b": "Standardised error."}
    tex = ["% generated by experiments/paper_c/figures/fig_paper_sampling.py; do not edit"]
    for k, end in (("a", "\\hfill"), ("b", "")):
        tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                   f"    \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                   f"    \\caption{{{caps[k]}}}\\label{{fig:sampling_{k}}}\n"
                   f"  \\end{{subfigure}}{end}")
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex")

    # ---------------------------------------------------------------- macros and the numbers of the figure
    def thousands(n: int) -> str:
        return f"{n:,}".replace(",", "" if abs(n) < 10000 else "\\,")   # 22 Nov 2026: one convention for the paper

    def signed(v: float) -> str:
        return f"{v:.1f}".replace("-", "$-$")

    k_max = int(np.argmax(D["sigma_all"]))
    ratio = D["rms_z_over_sigma"][np.isfinite(D["rms_z_over_sigma"])]
    M = {
        "fspSite": SITE_NAME, "fspDate": DATE, "fspDateIndex": str(D["i"] + 1), "fspDates": str(D["n_dates"]),
        "fspAllowed": thousands(D["allowed"]), "fspPassed": thousands(D["passed"]), "fspPool": thousands(D["pool"]),
        "fspValuesPerField": thousands(D["values_per_field"]), "fspValuesSelected": thousands(D["values_per_field"] * D["K"]),
        "fspColumns": str(D["columns"]), "fspLoneSelected": f"{D['l1_sel']:.3f}", "fspLoneBeforeRefine": f"{D['l1_before']:.3f}",
        "fspLonePool": f"{D['l1_pool']:.2f}", "fspRmsSelected": f"{D['rms_sel']:.2f}", "fspRmsPool": f"{D['rms_pool']:.2f}",
        "fspRefineSwaps": str(D["polish_swaps"]),
        "fspTailSelectedPct": f"{100 * (D['p_sel'][0] + D['p_sel'][-1]):.2f}", "fspTailPoolPct": f"{100 * (D['p_pool'][0] + D['p_pool'][-1]):.1f}",
        "fspTailNormalPct": f"{100 * (D['qb'][0] + D['qb'][-1]):.3f}",
        "fspSigmaMax": f"{D['sigma_all'][k_max]:.1f}", "fspSigmaMaxDepthM": f"{D['depth_all'][k_max]:.0f}",
        "fspSigmaDeep": f"{D['sigma_all'][np.searchsorted(D['depth_all'], 1000.0)]:.1f}",
        "fspLoneDatesMin": f"{D['l1_dates'][0]:.3f}", "fspLoneDatesMedian": f"{D['l1_dates'][1]:.3f}", "fspLoneDatesMax": f"{D['l1_dates'][2]:.2f}",
        "fspLoneDatesAboveTenth": str(D["l1_dates_above_tenth"]),
        "fspDepthBreakM": f"{Z_BREAK_OLD:g}", "fspMeanPool": f"{D['mean_pool']:.2f}", "fspMeanSelected": f"{D['mean_sel']:.3f}".replace("-", "$-$"),
        "fspLevelRatioMin": f"{ratio.min():.2f}", "fspLevelRatioMax": f"{ratio.max():.2f}",
        "fspLevelRatioMinDepthM": f"{D['depth_all'][int(np.nanargmin(D['rms_z_over_sigma']))]:.0f}",
        "fspLevelRatioMaxDepthM": f"{D['depth_all'][int(np.nanargmax(D['rms_z_over_sigma']))]:.0f}",
        # the redraw of 21 Nov 2026: the number of single fields, and the medians of (b) at the shallowest level
        "fspSampleFields": NUMBER_WORDS[N_SAMPLE], "fspTopLevelM": f"{z[0]:.1f}",
        "fspMedianPoolTop": signed(pct_d["pool"][1][0]), "fspMedianSelectedTop": signed(pct_d["sel"][1][0]),
        # panel (c), 21 Nov 2026: the level L of each field (root-mean-square of u over W)
        "fspLevelSelectedMin": f"{D['L_sel'].min():.2f}", "fspLevelSelectedMedian": f"{np.median(D['L_sel']):.2f}",
        "fspLevelSelectedMax": f"{D['L_sel'].max():.2f}",
        "fspLevelPoolMin": f"{D['L_pool'].min():.2f}", "fspLevelPoolMedian": f"{np.median(D['L_pool']):.2f}", "fspLevelPoolMax": f"{D['L_pool'].max():.2f}",
        "fspStored": thousands(held["n_stored"]), "fspLevelStoredMedian": f"{np.median(held['L_stored']):.2f}",
        "fspStoredBeyond": thousands(held["stored_beyond_prefilter"]),
        "fspStoredBeyondPct": f"{100 * held['stored_beyond_prefilter'] / held['n_stored']:.0f}",
        "fspLevelNearest": f"{held['nearest']['L']:.2f}", "fspLevelFarthest": f"{held['farthest']['L']:.2f}",
        "fspFarthestDay": held["farthest"]["day"], "fspNearestDay": held["nearest"]["day"],
    }
    lines = ["% Generated by experiments/paper_c/figures/fig_paper_sampling.py; do not edit by hand.",
             f"% The selection of the estimate fields of one reference date (fig:sampling): {SITE_NAME}, {DATE}, held-out sets."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    MACROS.write_text("\n".join(lines) + "\n")
    print("wrote", MACROS)
    rec = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.items() if k not in ("c_pool", "c_sel", "held", "L_pool", "L_sel")}
    rec.update({"percentiles": list(PERCENTILES), "percentiles_difference": {k: v.tolist() for k, v in pct_d.items()},
                "levels": {"definition": "root-mean-square of u over the column and level pairs with water, one value per field",
                           "bin_edges": edges_l.tolist(), "share_pct": {n: sh.tolist() for (n, _), sh in zip(sets, share_l)},
                           "candidates": sorted(D["L_pool"].tolist()), "selected": sorted(D["L_sel"].tolist()),
                           "held_out_sets": {k: v for k, v in held.items() if k != "L_stored"},
                           "stored_min_median_max": [float(held["L_stored"].min()), float(np.median(held["L_stored"])), float(held["L_stored"].max())],
                           "rms_of_selected_levels": float(np.sqrt(np.mean(D["L_sel"] ** 2)))},
                "single_fields": {"rule": "the first, the middle and the last of five evenly spaced ranks of the selected fields ordered by date", "rows_of_c_sel": rows.tolist(),
                                  "dates": [D["sel_dates"][r] for r in rows]},
                "depth_scale": DEPTH_SCALE, "level_spacing_by_scale": spacing})
    rec.update({"site": SITE, "date": DATE, "panels_in": {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()}, "macros": M,
                "rms_over_sigma_by_level": [float(ratio.min()), float(np.median(ratio)), float(ratio.max())]})
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_numbers.json")
    for k in ("allowed", "passed", "pool", "l1_sel", "l1_before", "l1_pool", "rms_sel", "rms_pool", "mean_sel", "mean_pool", "polish_swaps",
              "pool_years", "sel_years", "pool_in_block", "sel_in_block", "stat_pool", "stat_sel", "l1_dates", "l1_dates_above_tenth", "rms_dates"):
        print(f"  {k}: {D[k]}")
    print("  held-out sets:", {k: v for k, v in held.items() if k != "L_stored"})
    print("  peak share per lane (%):", [round(float(sh.max()), 1) for sh in share_l], "single fields:", [D["sel_dates"][r] for r in rows])
    print("  rms of the selected differences over sigma_c, by level (min, median, max):", rec["rms_over_sigma_by_level"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
