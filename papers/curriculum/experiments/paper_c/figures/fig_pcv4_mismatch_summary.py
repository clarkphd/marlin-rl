"""Main-text summary of the mismatch model in three panels: what the stale estimate is, what it does to the loss field, and
what a profile change does to detection, at the nine sites.

It consolidates three supplementary figures and reuses their own data loading (imported from the source scripts, so
nothing is recomputed differently and no solve or environment is run):

(a) ``fig_pcv4_mismatch.py``: the pooled std of the estimate-minus-truth sound speed deviation over the wet column when the
    estimate is the same site's CMEMS state L days before the truth, in the source's four age bins (1-7, 8-30, 31-90,
    91-365 d; marker at the bin's median age), from the dated pools (``sites.SITES[site]['pool_train'/'pool_eval']``).
    Thin lines are the sites, bold lines the median of a regime's three sites; on the right, each regime's published
    forecast error sigma_target (the chapter's recipe, ``output/sigma_target_ch6.json``, copied from the ch6-ssp worktree; 5 Nov 2026,
    replacing the preliminary study's ``sigma_target_sites.json``), one tick per site on a bracket spanning the regime's range.
(b) ``fig_pcv4_pl_distribution.py``: the exceedance P(|dPL| > x) of the loss change between each truth and the estimate the
    mismatch stages observe, the corrected chapter-6 construction (``output/pl_calibration_rd_<site>_15hz_rd_ch6pairs.json``,
    pl_calibration_rd.py --pairs ch6; 5 Nov 2026, replacing the preliminary study's scaled-anomaly pairs _fcpairs),
    pooled over the water-column cells of the whole 44 km domain at 15 Hz, from the 0.1 dB histogram; the markers are the
    exact > 6 dB shares.
(c) ``fig_pcv4_significance.py`` panel (a): the detection discordance P(d_i xor d_j) between two random training days at
    15 Hz against source level (``output/pl_calibration_rd_<site>_15hz_rd.json``), with the environment's 190 dB marked.

Colour, line style and marker all give the regime (deep / shelf / shallow), so the figure reads in grey. The numbers file
carries the values a text quotes from each panel, each with its source file, and the saturation check of (a): the same
pair statistic in finer age bins (same function, same data), which is not plotted. Run from the repository root.

Subfigures: besides pcv4_mismatch_summary.{pdf,png}, each panel is saved as its own file for a LaTeX subfigure,
pcv4_mismatch_summary_<a-c>.{pdf,png}, and the shared legend as the strip pcv4_mismatch_summary_legend. No panel
letter is drawn in the image (subcaption letters the panels), so the titles carry none and the two legend entries
that were "(a) one site" and "(a) regime median" read "One site" and "Regime median" (the sub-caption of (a) says
which lines they are).

Regime bands (reviewer, 11 Nov 2026): the three panels share one encoding and (b) and (c) share both perturbations. Every
line is the median over the three sites of a regime in the regime's colour, every band the range over those sites. In (b)
and (c) the solid lines with a band are the truth against its forecast-error estimate (``..._15hz_rd_ch6pairs.json``) and
the dashed lines, without a band, two random training days (``..._15hz_rd.json``); no per-site line is drawn. (b) reads
``dpl_distribution`` of both files, (c) the ``field`` rows (flip_fraction against pl_limit_db) of both files; nothing is
recomputed. The line style no longer gives the regime (colour and the marker do), so the lines of (a) are solid. The
numbers file is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
import fig_pcv4_mismatch as src_mm
import fig_pcv4_pl_distribution as src_pl
import fig_pcv4_significance as src_sig
from style import CLASS_COLORS, CLASS_LABEL, INK, MUTED, OUT, PAPER_C, REPO, TEXT_WIDTH_IN, apply_style, save, save_panels

NAME = "pcv4_mismatch_summary"
REGIMES = ("deep", "shelf", "shallow")
#: The regime is given three ways: colour (CLASS_COLORS), line style and marker.
LS = {"deep": "-", "shelf": (0, (4.2, 1.6)), "shallow": (0, (1.1, 1.3))}
MARKER = {"deep": "o", "shelf": "s", "shallow": "^"}
#: The nine sites in the mismatch script's order (grouped by regime).
SITES = [(s, label, regime) for regime, row in src_mm.ROWS for s, label in row]
BIN_LABELS = list(src_mm.BIN_LABELS)
#: Finer age bins for the saturation check of (a) (not plotted); the record spans 2022-06 to 2025-12.
FINE_BINS = [(1, 7), (8, 30), (31, 45), (46, 60), (61, 90), (91, 120), (121, 150), (151, 210), (211, 270), (271, 330),
             (331, 365), (366, 400), (401, 545), (546, 730)]
THR_DB = "6"
SIGMA_TARGET_FILE = PAPER_C / "output" / "sigma_target_ch6.json"  # copied from the ch6-ssp worktree, 5 Nov 2026
PAIRS = "ch6pairs"  # the corrected chapter-6 estimate (was "fcpairs", the preliminary study's scaled anomaly)
#: Line widths and marker size (layout audit 5 Nov 2026: per-site curves of (b) and (c) 1.0 -> 1.5, markers 4.0 -> 4.5;
#: the thin/bold contrast of (a), site against regime median, is unchanged).
LW_SITE = 1.5
MS = 4.5
#: Regime bands (11 Nov 2026): solid regime median with a band = forecast-error estimate, dashed regime median = two
#: random training days. The band is drawn as in (a).
LW_MEDIAN = 1.6
LW_RANDOM = 1.2
LS_RANDOM = (0, (3.6, 1.8))
BAND_ALPHA = 0.18
#: Below every drawn axis limit: where a site's share is zero, the band reaches the bottom of the logarithmic axis.
LOG_FLOOR = 1e-9
YLABELPAD = 2.0


def rel(p: Path | str) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def check_site_lists() -> None:
    """The three source scripts must describe the same nine sites with the same regimes."""
    mm = {s: r for s, _, r in SITES}
    pl = {s: r for s, _, _, r, _ in src_pl.SITES}
    sg = {s: r for s, _, r, _ in src_sig.SITES}
    assert mm == pl == sg, (mm, pl, sg)


def mismatch_stats(bins=None) -> dict:
    """(a): the source's own load_record + pair_stats per site, optionally with other age bins (restored afterwards)."""
    saved = (src_mm.BINS, src_mm.BIN_LABELS)
    if bins is not None:
        src_mm.BINS = list(bins)
        src_mm.BIN_LABELS = [f"{a}-{b}" for a, b in bins]
    try:
        out = {}
        for site, label, regime in SITES:
            rec = src_mm.load_record(site)
            out[site] = {"st": src_mm.pair_stats(rec["P"], rec["dates"], rec["wet"]), "wet_max_m": rec["wet_max"],
                         "n_wet_levels": int(rec["wet"].sum()), "n_states": int(len(rec["P"])),
                         "dates": [str(rec["dates"].min()), str(rec["dates"].max())]}
        return out
    finally:
        src_mm.BINS, src_mm.BIN_LABELS = saved


def cross_check_mismatch(mm: dict) -> float:
    """Largest difference from the source script's own numbers file (it should be zero)."""
    path = OUT / "pcv4_mismatch_numbers.json"
    if not path.exists():
        return float("nan")
    ref = json.loads(path.read_text())["sites"]
    diff = 0.0
    for site, *_ in SITES:
        for b in BIN_LABELS + ["random"]:
            for k in ("pooled_std", "age_median_d", "rms_q50"):
                diff = max(diff, abs(ref[site]["by_age"][b][k] - mm[site]["st"][b][k]))
    return diff


#: (a) is drawn from the deviation in 30-day age bins over the whole record; a bin is drawn only where every site of the
#: regime has MIN_PAIRS pairs.
YEAR_BIN_D = 30
MIN_PAIRS = 30
YEAR_D = 365.25


def age_curves(width: int = YEAR_BIN_D) -> dict:
    """(a): the deviation in ``width``-day age bins out to the full span of each site's record.

    The same estimate-minus-truth pairs and statistic as the source's pair_stats (every unordered pair once, the
    earlier state as the estimate; the standard deviation of the per-depth deviation over all pairs and wet levels of the
    bin), so the four-bin values of the text and these bins agree where they overlap.
    """
    out = {}
    for site, label, regime in SITES:
        rec = src_mm.load_record(site)
        X = rec["P"][:, rec["wet"]]
        days = rec["dates"].astype("datetime64[D]").astype(np.int64)
        age = days[None, :] - days[:, None]
        span = int(age.max())
        nb = (span - 1) // width + 1
        s, s2, c, npairs = np.zeros(nb), np.zeros(nb), np.zeros(nb), np.zeros(nb, dtype=int)
        for i in range(len(X)):
            m = age[i] >= 1
            if not m.any():
                continue
            k = (age[i][m] - 1) // width
            dev = X[i][None, :] - X[m]
            np.add.at(s, k, dev.sum(axis=1))
            np.add.at(s2, k, (dev ** 2).sum(axis=1))
            np.add.at(c, k, dev.shape[1])
            np.add.at(npairs, k, 1)
        mean = s / np.maximum(c, 1)
        std = np.sqrt(np.maximum(s2 / np.maximum(c, 1) - mean ** 2, 0.0))
        lo = 1 + width * np.arange(nb)
        out[site] = {"age_lo_d": lo.tolist(), "age_mid_d": (lo + (width - 1) / 2).tolist(), "std": std.tolist(),
                     "n_pairs": npairs.tolist(), "span_d": span, "regime": regime}
    return out


def year_cycle_numbers(yc: dict, width: int = YEAR_BIN_D) -> dict:
    """The deviation at whole-year ages against the half-year age before each: bins holding 365, 730, 1095 d and 183,
    548, 913 d."""
    def at(site, d):
        return yc[site]["std"][(d - 1) // width]
    per_site = {}
    for site, label, regime in SITES:
        dips = [at(site, d) for d in (365, 730, 1095)]
        peaks = [at(site, d) for d in (183, 548, 913)]
        per_site[site] = {"label": label, "regime": regime, "dip_std": dips, "peak_std": peaks,
                          "dip_over_peak": [a / b for a, b in zip(dips, peaks)],
                          "n_pairs_at_dips": [yc[site]["n_pairs"][(d - 1) // width] for d in (365, 730, 1095)]}
    def rng(keys):
        v = [x for s in keys for x in per_site[s]["dip_over_peak"]]
        return [min(v), max(v)]
    deep = [s for s, _, r in SITES if r == "deep"]
    shsh = [s for s, _, r in SITES if r in ("shelf", "shallow")]
    return {"bin_width_d": width, "min_pairs_drawn": MIN_PAIRS, "dip_ages_d": [365, 730, 1095], "peak_ages_d": [183, 548, 913],
            "per_site": per_site, "range": {"deep": rng(deep), "shelf_shallow": rng(shsh)},
            "method": "pair_stats' deviation (std of estimate minus truth over all pairs and wet levels of the bin) in "
                      f"{width}-day age bins over the whole record; dip_over_peak = the bin holding a whole-year age over "
                      "the bin holding the half-year age before it"}


def draw_a(ax, yc: dict, sig_t: dict) -> None:
    for regime in REGIMES:
        members = [s for s, _, r in SITES if r == regime]
        nb = min(len(yc[s]["std"]) for s in members)
        x = np.asarray(yc[members[0]]["age_mid_d"][:nb]) / YEAR_D
        Y = np.array([yc[s]["std"][:nb] for s in members])
        ok = np.all(np.array([yc[s]["n_pairs"][:nb] for s in members]) >= MIN_PAIRS, axis=0)
        x, Y = x[ok], Y[:, ok]
        col = CLASS_COLORS[regime]
        ax.fill_between(x, Y.min(axis=0), Y.max(axis=0), color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(x, np.median(Y, axis=0), color=col, ls="-", lw=LW_MEDIAN, zorder=4)
    # sigma_target: one bracket per regime beyond the record, a tick per site
    xb = {"deep": 3.72, "shelf": 3.90, "shallow": 4.08}
    for regime in REGIMES:
        vals = [sig_t[s] for s, _, r in SITES if r == regime]
        col = CLASS_COLORS[regime]
        ax.plot([xb[regime]] * 2, [min(vals), max(vals)], color=col, lw=1.2, solid_capstyle="butt", zorder=4)
        for v in vals:
            ax.plot([xb[regime] - 0.045, xb[regime] + 0.045], [v, v], color=col, lw=1.2, solid_capstyle="butt", zorder=4)
    ax.text(xb["shelf"], 0.95, "Forecast\nerror", ha="center", va="top", linespacing=1.0, fontsize=8, color=INK)
    for yr in (1, 2, 3):  # whole years: the seasons repeat
        ax.axvline(yr, color=MUTED, lw=0.5, ls=":", zorder=1)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 4.2)
    ax.set_ylim(0.25, 40.0)
    ax.xaxis.set_major_locator(FixedLocator([0, 1, 2, 3]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    ax.set_yticklabels(["0.3", "1", "3", "10", "30"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(False, axis="x")
    ax.set_xlabel("Age of the estimate (years)")
    # One name for delta c = c_obs - c_true, the manuscript's (Section V): "estimate error". No title in the image
    # (figure audit, 11 Nov 2026): the LaTeX sub-caption of each panel says what it shows.
    ax.set_ylabel("Estimate error ($\\mathrm{m\\,s^{-1}}$)", labelpad=YLABELPAD)


def members_of(regime: str) -> list[str]:
    return [s for s, _, r in SITES if r == regime]


def exceedance_stack(data: dict, members: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(b): the loss-change axis and the share of the field above it (%), one row per site (all on the same 0.1 dB edges)."""
    x = np.asarray(data[members[0]]["x"], dtype=float)
    for s in members:
        assert np.array_equal(np.asarray(data[s]["x"], dtype=float), x), s
    return x, np.array([100.0 * (1.0 - data[s]["cdf"]) for s in members])


def draw_b(ax, fc: dict, rd: dict) -> None:
    ax.axvline(float(THR_DB), color=MUTED, lw=0.6, ls=":", zorder=1)
    for regime in REGIMES:
        members, col = members_of(regime), CLASS_COLORS[regime]
        # two random training days: the regime median, dashed, no band
        x, Y = exceedance_stack(rd, members)
        med = np.median(Y, axis=0)
        ax.plot(x, np.where(med > 0, med, np.nan), color=col, ls=LS_RANDOM, lw=LW_RANDOM, zorder=3)
        # forecast-error estimate: the regime median, solid, on the band of the range over the regime's sites
        x, Y = exceedance_stack(fc, members)
        lo, hi, med = Y.min(axis=0), Y.max(axis=0), np.median(Y, axis=0)
        ok = hi > 0
        ax.fill_between(x[ok], np.maximum(lo[ok], LOG_FLOOR), hi[ok], color=col, alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(x, np.where(med > 0, med, np.nan), color=col, ls="-", lw=LW_MEDIAN, zorder=4)
        # marker: the regime median of the exact > 6 dB shares of the forecast-error estimate
        v = float(np.median([100.0 * fc[s]["field"]["exceedance"][THR_DB] for s in members]))
        if v > 0:
            ax.plot([float(THR_DB)], [v], marker=MARKER[regime], ms=MS, color=col, mec="white", mew=0.6, ls="none", zorder=5)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(1e-2, 100.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.yaxis.set_major_locator(FixedLocator([1e-2, 1e-1, 1, 10, 100]))
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.text(float(THR_DB) + 0.5, 0.97, f"{THR_DB} dB", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8, color=MUTED)
    ax.set_xlabel("Propagation loss difference $x$ (dB)")
    ax.set_ylabel("Share of field with a difference > $x$ (%)", labelpad=YLABELPAD)


def discordance_stack(data: dict, members: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(c): the source levels every site of the regime has, and the discordance (%) there, one row per site.

    The cached sweeps differ in extent between sites (the same 2 dB steps); only levels cached for every member are used,
    so nothing is interpolated or extrapolated.
    """
    common = sorted(set.intersection(*[set(np.round(data[s]["sl"], 6).tolist()) for s in members]))
    rows = []
    for s in members:
        at = dict(zip(np.round(data[s]["sl"], 6).tolist(), data[s]["flip"]))
        rows.append([100.0 * at[v] for v in common])
    return np.asarray(common), np.asarray(rows)


def draw_c(ax, fc15: dict, d15: dict) -> None:
    ax.axvline(src_sig.SL_CAMPAIGN, color=INK, lw=0.8, ls="--", zorder=2)
    ymax = 0.0
    for regime in REGIMES:
        members, col = members_of(regime), CLASS_COLORS[regime]
        # two random training days: the regime median, dashed, no band
        x, Y = discordance_stack(d15, members)
        med = np.median(Y, axis=0)
        ax.plot(x, med, color=col, ls=LS_RANDOM, lw=LW_RANDOM, zorder=3)
        ymax = max(ymax, float(med.max()))
        # forecast-error estimate: the regime median, solid, on the band of the range over the regime's sites
        x, Y = discordance_stack(fc15, members)
        ax.fill_between(x, Y.min(axis=0), Y.max(axis=0), color=col, alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(x, np.median(Y, axis=0), color=col, ls="-", lw=LW_MEDIAN, zorder=4)
        ymax = max(ymax, float(Y.max()))
        v = float(np.median([100.0 * fc15[s]["flip_190"] for s in members]))
        ax.plot([src_sig.SL_CAMPAIGN], [v], marker=MARKER[regime], ms=MS, color=col, mec="white", mew=0.6, ls="none", zorder=5)
    # Layout audit 5 Nov 2026: no text in the data area. The benchmark line stands on a labelled 190 dB tick (the caption
    # names it the benchmark); the legend and the caption name the two comparisons.
    ax.set_xlim(150, 220)
    ax.set_xticks([150, 170, 190, 210])
    ax.set_ylim(0, 1.08 * ymax)
    ax.set_xlabel("Source level (dB re 1 $\\mu$Pa at 1 m)")
    ax.set_ylabel("Field where detection differs (%)", labelpad=YLABELPAD)


def load_forecast_discordance(site: str) -> dict:
    """(c): the discordance sweep between each truth day and its forecast-error estimate, from the cached field rows of
    the corrected chapter-6 calibration (the rows fig_pcv4_significance.load reads for random days; same keys)."""
    d = json.loads((PAPER_C / "output" / f"pl_calibration_rd_{site}_15hz_rd_{PAIRS}.json").read_text())
    R = max(r["radius_m"] for r in d["field"])
    rows = sorted((r for r in d["field"] if r["radius_m"] == R), key=lambda r: r["pl_limit_db"])
    assert abs(d["env_pl_limit_db"] + src_sig.NOISE_PLUS_DT_DB - src_sig.SL_CAMPAIGN) < 1e-9, site
    at = {r["pl_limit_db"]: r for r in rows}[d["env_pl_limit_db"]]
    return {"sl": np.array([r["pl_limit_db"] for r in rows]) + src_sig.NOISE_PLUS_DT_DB,
            "flip": np.array([r["flip_fraction"] for r in rows]), "flip_190": at["flip_fraction"]}


def regime_range(values: dict, members: list[str]) -> list[float]:
    v = [values[s] for s in members]
    return [float(min(v)), float(max(v))]


def numbers(mm: dict, fine: dict, sig_all: dict, fc: dict, d15: dict, fc_flip: dict, xcheck: float) -> dict:
    members = {r: [s for s, _, reg in SITES if reg == r] for r in REGIMES}
    labels = {s: lab for s, lab, _ in SITES}
    regime_of = {s: r for s, _, r in SITES}
    sig_t = {s: float(sig_all[s]["sigma_target_m_s"]) for s, *_ in SITES}
    sig_w = {s: float(sig_all[s]["sigma_target_truth_column_m_s"]) for s, *_ in SITES}

    # (a)
    a_sites = {}
    for site, label, regime in SITES:
        st = mm[site]["st"]
        a_sites[site] = {
            "label": label, "regime": regime, "wet_column_m": mm[site]["wet_max_m"], "n_wet_levels": mm[site]["n_wet_levels"],
            "pooled_std_m_s": {b: st[b]["pooled_std"] for b in BIN_LABELS},
            "random_pair_pooled_std_m_s": st["random"]["pooled_std"],
            "ratio_91_365_over_31_90": st["91-365"]["pooled_std"] / st["31-90"]["pooled_std"],
            "ratio_31_90_over_random": st["31-90"]["pooled_std"] / st["random"]["pooled_std"],
            "sigma_target_m_s": sig_t[site], "sigma_target_truth_column_m_s": sig_w[site],
            "pool_files": [rel(sites.SITES[site]["pool_train"]), rel(sites.SITES[site]["pool_eval"])],
        }
    a_regimes = {}
    for r in REGIMES:
        m = members[r]
        a_regimes[r] = {
            "sites": m,
            "pooled_std_range_m_s": {b: regime_range({s: mm[s]["st"][b]["pooled_std"] for s in m}, m) for b in BIN_LABELS},
            "pooled_std_median_m_s (bold line)": {b: float(np.median([mm[s]["st"][b]["pooled_std"] for s in m])) for b in BIN_LABELS},
            "random_pair_range_m_s": regime_range({s: mm[s]["st"]["random"]["pooled_std"] for s in m}, m),
            "sigma_target_range_m_s (bracket)": regime_range(sig_t, m),
            "sigma_target_truth_column_range_m_s": regime_range(sig_w, m),
            "ratio_91_365_over_31_90_range": regime_range({s: a_sites[s]["ratio_91_365_over_31_90"] for s in m}, m),
        }
    st0 = mm[SITES[0][0]]["st"]
    bins = {b: {"age_range_d": [st0[b]["age_min_d"], st0[b]["age_max_d"]], "age_median_d": st0[b]["age_median_d"],
                "n_pairs": st0[b]["n_pairs"]} for b in BIN_LABELS}

    # saturation check (not plotted): finer bins, same pair statistic and data
    fine_labels = [f"{lo}-{hi}" for lo, hi in FINE_BINS]
    sat_sites = {}
    for site, label, regime in SITES:
        st = fine[site]["st"]
        series = {b: st[b]["pooled_std"] for b in fine_labels}
        after60 = [b for b in fine_labels if int(b.split("-")[0]) > 60]
        peak = max(after60, key=lambda b: series[b])
        sat_sites[site] = {"label": label, "regime": regime, "pooled_std_m_s": series,
                           "age_median_d": {b: st[b]["age_median_d"] for b in fine_labels},
                           "random_pair_pooled_std_m_s": st["random"]["pooled_std"],
                           "peak_bin_after_60d": peak, "peak_over_46_60": series[peak] / series["46-60"],
                           "331_365_over_peak": series["331-365"] / series[peak]}
    sat_regimes = {r: {"peak_over_46_60_range": regime_range({s: sat_sites[s]["peak_over_46_60"] for s in members[r]}, members[r]),
                       "331_365_over_peak_range": regime_range({s: sat_sites[s]["331_365_over_peak"] for s in members[r]}, members[r]),
                       "peak_bins": [sat_sites[s]["peak_bin_after_60d"] for s in members[r]]} for r in REGIMES}

    # (b)
    b_sites = {}
    for site, label, regime in SITES:
        f = fc[site]["field"]
        b_sites[site] = {"label": label, "regime": regime,
                         "share_above_6db_pct": 100.0 * f["exceedance"]["6"],
                         "share_above_pct": {k: 100.0 * v for k, v in f["exceedance"].items()},
                         "quantiles_db": f["quantiles_db"], "max_abs_dpl_db": f["max_abs_dpl_db"], "cells": f["cells"],
                         "pairs": f["pairs"], "realised_estimate_error_rms_m_s": fc[site]["realised_std"],
                         "source_file": f"experiments/paper_c/output/pl_calibration_rd_{site}_15hz_rd_{PAIRS}.json"}
    b_regimes = {r: {"share_above_6db_pct_range": regime_range({s: b_sites[s]["share_above_6db_pct"] for s in members[r]}, members[r]),
                     "median_abs_dpl_db_range": regime_range({s: b_sites[s]["quantiles_db"]["50"] for s in members[r]}, members[r])}
                 for r in REGIMES}

    # (c)
    c_sites = {}
    for site, label, regime in SITES:
        d = d15[site]
        c_sites[site] = {"label": label, "regime": regime, "discordance_at_190db_pct": 100.0 * d["flip_190"],
                         "detectable_share_at_190db_pct": 100.0 * d["det_190"], "max_discordance_pct": 100.0 * d["best_flip"],
                         "max_discordance_at_sl_db": d["best_sl"], "cells": d["cells"],
                         "source_file": f"experiments/paper_c/output/pl_calibration_rd_{site}_15hz_rd.json"}
    c_regimes = {r: {"discordance_at_190db_pct_range": regime_range({s: c_sites[s]["discordance_at_190db_pct"] for s in members[r]}, members[r])}
                 for r in REGIMES}
    c_fc = {s: {"label": labels[s], "regime": regime_of[s], "discordance_at_190db_pct": 100.0 * fc_flip[s],
                "source_file": f"experiments/paper_c/output/pl_calibration_rd_{s}_15hz_rd_{PAIRS}.json"} for s, *_ in SITES}

    return {
        "figure": f"{NAME}.pdf",
        "script": "experiments/paper_c/figures/fig_pcv4_mismatch_summary.py",
        "panel_a": {
            "quantity": "pooled std of the per-depth estimate-minus-truth sound speed deviation over the wet column (m/s); the "
                        "estimate is the same site's CMEMS GLO12 state earlier by the bin's age; each unordered pair of the 224 "
                        "dated states counted once",
            "source_script": "experiments/paper_c/figures/fig_pcv4_mismatch.py (load_record, pair_stats)",
            "source_data": "the dated pools sites.SITES[site]['pool_train'] + ['pool_eval'] (listed per site), wet column from "
                           "sites.site_report(site)",
            "sigma_target_file": rel(SIGMA_TARGET_FILE) + " (the chapter's recipe; sigma_target_m_s: valid CMEMS column, "
                                 "plotted; sigma_target_truth_column_m_s: the truth's column, listed for reference)",
            "cross_check_max_abs_diff_vs_pcv4_mismatch_numbers_json": xcheck,
            "bins": bins,
            "plotted": "thin lines: sites; bold lines with markers: median of the regime's three sites at each bin; x at the "
                       "bin's median age; brackets: sigma_target per site (ticks) and regime range",
            "per_regime": a_regimes, "per_site": a_sites,
            "saturation_check_not_plotted": {
                "method": "the same pair_stats (source function, same data) in finer age bins; pooled std (m/s)",
                "bins": fine_labels, "per_regime": sat_regimes, "per_site": sat_sites},
        },
        "panel_b": {
            "quantity": "share of the field (%) with |dPL| above x between each truth day and the estimate the mismatch "
                        "stages observe: the truth plus the deviation of a random member of the corrected chapter-6 set "
                        "for that date, interpolated through the member's defined levels; water-column cells of the whole "
                        "44 km domain (radius 70 km, range >= 1 km), 15 Hz, real seabed",
            "source_script": "experiments/paper_c/figures/fig_pcv4_pl_distribution.py (load)",
            "source_data": f"experiments/paper_c/output/pl_calibration_rd_<site>_15hz_rd_{PAIRS}.json, "
                           "dpl_distribution.by_radius[radius 70 km].field (curve: hist_0p1db_counts / cells; markers and "
                           "quoted values: the exact exceedance fractions)",
            "per_regime": b_regimes, "per_site": b_sites,
        },
        "panel_c": {
            "quantity": "detection discordance (% of the field): mean over unordered pairs of TWO RANDOM TRAINING DAYS of "
                        "[detectable on day i xor detectable on day j], water-column cells of the whole 44 km box, 15 Hz; "
                        "detectable where PL < SL - 100 dB (90 dB noise, 10 dB threshold)",
            "source_script": "experiments/paper_c/figures/fig_pcv4_significance.py (load, panel a)",
            "source_data": "experiments/paper_c/output/pl_calibration_rd_<site>_15hz_rd.json, field rows at radius 70 km",
            "environment_source_level_db": src_sig.SL_CAMPAIGN,
            "per_regime": c_regimes, "per_site": c_sites,
            "forecast_pair_discordance_not_plotted": {
                "note": "the same statistic between each truth day and its forecast-mode estimate (the pairs of panel b), "
                        f"from the field rows of the {PAIRS} calibration at radius 70 km and the environment's PL limit",
                "per_site": c_fc},
        },
    }


def main() -> None:
    apply_style()
    check_site_lists()

    mm = mismatch_stats()
    xcheck = cross_check_mismatch(mm)
    print(f"(a) max |difference| from pcv4_mismatch_numbers.json: {xcheck:.3g}")
    fine = mismatch_stats(FINE_BINS)
    sig_all = json.loads(SIGMA_TARGET_FILE.read_text())
    sig_t = {s: float(sig_all[s]["sigma_target_m_s"]) for s, *_ in SITES}
    fc = {s: src_pl.load(s, f"rd_{PAIRS}") for s, *_ in SITES}
    for s, *_ in SITES:  # the pairs of (b) are the corrected chapter-6 estimates (sigma_target no longer sets them)
        d = json.loads((PAPER_C / "output" / f"pl_calibration_rd_{s}_15hz_rd_{PAIRS}.json").read_text())
        assert d["forecast"]["construction"].startswith(("corrected chapter-6", "field estimate")), s
    d15 = {s: src_sig.load(s, "15hz") for s, *_ in SITES}
    fc_flip = {}
    for s, *_ in SITES:
        d = json.loads((PAPER_C / "output" / f"pl_calibration_rd_{s}_15hz_rd_{PAIRS}.json").read_text())
        R = max(r["radius_m"] for r in d["field"])
        fc_flip[s] = next(r for r in d["field"] if r["radius_m"] == R and r["pl_limit_db"] == d["env_pl_limit_db"])["flip_fraction"]

    # Designed at the printed width (figure*, natural size): 8 pt text, 7 pt ticks; one regime legend beneath the panels.
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.6), layout="constrained")  # 2.95 in before the audit
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.05)
    yc = age_curves()
    draw_a(axes[0], yc, sig_t)
    rd = {s: src_pl.load(s, "rd") for s, *_ in SITES}  # two random training days, the cached loss-change distribution
    fc15 = {s: load_forecast_discordance(s) for s, *_ in SITES}
    for s, *_ in SITES:  # the sweep's value at the environment's limit is the one the numbers file already carries
        assert fc15[s]["flip_190"] == fc_flip[s], s
    draw_b(axes[1], fc, rd)
    draw_c(axes[2], fc15, d15)
    handles = [Line2D([], [], color=CLASS_COLORS[r], ls="-", lw=LW_MEDIAN, marker=MARKER[r], ms=MS, mec="white", mew=0.6,
                      label=f"{CLASS_LABEL[r]} sites") for r in REGIMES]
    handles += [Line2D([], [], color=INK, ls="-", lw=LW_MEDIAN, label="Field estimate"),
                Line2D([], [], color=INK, ls=LS_RANDOM, lw=LW_RANDOM, label="Two random days"),
                Patch(facecolor=INK, alpha=BAND_ALPHA, edgecolor="none", label="Range over sites")]
    leg = fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=8, frameon=False, columnspacing=1.3, handlelength=2.4)

    save(fig, NAME, exts=("pdf", "png"))
    save_panels(fig, [("a", [axes[0]]), ("b", [axes[1]]), ("c", [axes[2]]), ("legend", [leg])], NAME)
    plt.close(fig)
    nums = numbers(mm, fine, sig_all, fc, d15, fc_flip, xcheck)
    nums["panel_a_year_cycle"] = year_cycle_numbers(yc)
    path = OUT / f"{NAME}_numbers.json"
    path.write_text(json.dumps(nums, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
