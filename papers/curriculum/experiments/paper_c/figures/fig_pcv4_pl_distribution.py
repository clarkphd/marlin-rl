"""What the forecast error does to the propagation-loss field itself, independent of any source level: nine sites.

Both carry the ``dpl_distribution`` block (the distribution of |dPL| between the members of a pair, pooled over the
water-column cells of the whole 44 km box, the largest radius) and the ``pl_cdf`` block (the distribution of PL
itself for the truth members and for the estimate / second members, with the Kolmogorov-Smirnov distance between
them).

(a) the CDF of |dPL| under the forecast error, one line per site coloured by regime (marker at the median), with the
random-day CDF as a thin dashed line of the same colour; (b) the share of the field with |dPL| above 3, 6 and 10 dB per
site, forecast (filled) against random days (open); (c) the PL distribution of the truth and of the estimate at one deep
and one shelf site, with the difference of the two CDFs and the KS distance beneath, the random-day difference as the
null reference. No solve is run here. Run from the repository root.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
from style import CLASS_COLORS, INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels

NAME = "pcv4_pl_distribution"
#: (site, label, tick label of (b), regime, marker): colour is the regime, the marker the site within it (fixed, never
#: cycled). The tick labels of (b) are the full site names (5 Nov 2026: no abbreviated names).
SITES = [
    ("atl3", "ATL3", "ATL3", "deep", "o"), ("ne_pacific", "North-east Pacific", "North-east Pacific", "deep", "s"),
    ("indian_ocean", "Central Indian Ocean", "Central Indian Ocean", "deep", "^"),
    ("celtic_sea", "Celtic Sea", "Celtic Sea", "shelf", "o"), ("grand_banks", "Grand Banks", "Grand Banks", "shelf", "s"),
    ("nw_australia", "North-west Australia", "North-west Australia", "shelf", "^"),
    ("north_sea", "Southern North Sea", "Southern North Sea", "shallow", "o"), ("yellow_sea", "Yellow Sea", "Yellow Sea", "shallow", "s"),
    ("persian_gulf", "Persian Gulf", "Persian Gulf", "shallow", "^"),
]
TRAINING_SITES = {"atl3", "ne_pacific", "celtic_sea", "nw_australia"}
THRESHOLDS = ("3", "6", "10")
SHIFT_SITES = [("atl3", "deep"), ("celtic_sea", "shelf")]


def load(site: str, suffix: str) -> dict:
    d = json.loads((PAPER_C / "output" / f"pl_calibration_rd_{site}_15hz_{suffix}.json").read_text())
    dd, pc = d["dpl_distribution"], d["pl_cdf"]
    R = max(r["radius_m"] for r in dd["by_radius"])
    drow = next(r for r in dd["by_radius"] if r["radius_m"] == R)
    prow = next(r for r in pc["by_radius"] if r["radius_m"] == R)
    edges = np.asarray(dd["hist_0p1db_edges_db"], dtype=float)
    f = drow["field"]
    cdf = np.cumsum(np.asarray(f["hist_0p1db_counts"], dtype=float)) / f["cells"]  # P(|dPL| < edges[1:])
    fc = d.get("forecast", {})
    return {"radius_m": R, "x": edges[1:], "cdf": cdf, "field": f, "upper": drow["upper"], "lines": drow["lines"], "pl": prow,
            "fine_grid": np.asarray(pc["fine_grid_db"], dtype=float), "pl_grid": np.asarray(pc["pl_grid_db"], dtype=float),
            "sigma_target": fc.get("sigma_target_m_s"), "sigma_rand": fc.get("sigma_rand_m_s"), "realised_std": fc.get("realised_std_m_s"),
            "n_profiles": d["n_profiles"], "n_solves": d["n_solves"], "pairs": f["pairs"], "domain_km": d["domain_km"],
            "cells_per_pair": prow["cells"] / prow["pairs"], "n_radials": len(d["radials"])}


def table(fc: dict, rd: dict) -> str:
    """The stdout table: forecast-pair values, the random-day values in brackets."""
    hdr = (f"{'site':22s} {'err':>7s} {'|dPL| med':>16s} {'p90':>16s} {'p99':>16s} {'P>3dB %':>16s} {'P>6dB %':>16s} {'P>10dB %':>16s} "
           f"{'KS':>16s} {'PL med shift dB':>16s}")
    rows = [hdr, "-" * len(hdr)]

    def pair(a: float, b: float, fmt: str) -> str:
        return f"{a:{fmt}} ({b:{fmt}})"

    for site, label, *_ in SITES:
        a, b = fc[site], rd[site]
        qa, qb = a["field"]["quantiles_db"], b["field"]["quantiles_db"]
        ea, eb = a["field"]["exceedance"], b["field"]["exceedance"]
        sa, sb = a["pl"]["pl_quantile_shift_db"]["50"], b["pl"]["pl_quantile_shift_db"]["50"]
        rows.append(f"{label:22s} {a['realised_std']:7.2f} {pair(qa['50'], qb['50'], '6.2f'):>16s} {pair(qa['90'], qb['90'], '6.2f'):>16s} "
                    f"{pair(qa['99'], qb['99'], '6.2f'):>16s} {pair(100 * ea['3'], 100 * eb['3'], '6.2f'):>16s} "
                    f"{pair(100 * ea['6'], 100 * eb['6'], '6.2f'):>16s} {pair(100 * ea['10'], 100 * eb['10'], '6.2f'):>16s} "
                    f"{pair(a['pl']['ks_distance'], b['pl']['ks_distance'], '6.4f'):>16s} "
                    f"{(f'{sa:+6.3f}' if sa is not None else '   n/a') + ' (' + (f'{sb:+6.3f}' if sb is not None else '   n/a') + ')':>16s}")
    rows.append("forecast pairs (truth, corrected chapter-6 estimate); in brackets: random pairs of training days. Whole 44 km domain "
                "(R = 70 km), water column, range >= 1 km, 15 Hz, real seabed. err: the estimates' realised error over the column (m/s). "
                "Independent of source level and threshold.")
    return "\n".join(rows)


def main() -> str:
    apply_style()
    fc = {s: load(s, "rd_ch6pairs") for s, *_ in SITES}
    rd = {s: load(s, "rd") for s, *_ in SITES}
    txt = table(fc, rd)
    print(txt)

    # Designed at the printed width (figure*, natural size): 8 pt text, 7 pt ticks. One encoding legend above (a) and (b),
    # the site legend of (a) beneath them; in (c) the statistics are the panel titles (not text over the curves) and one
    # legend serves both sites.
    # (c) is separated from the site legend of (a) and (b) by a clear gap (subfigure hspace, 5 Nov 2026 audit).
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.0, wspace=0.04)
    sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[3.25, 3.05], hspace=0.035)
    ax_a, ax_b = sf_top.subplots(1, 2, width_ratios=[1.0, 1.45])
    gs_c = sf_bot.add_gridspec(2, 2, height_ratios=[2.3, 1.0])
    ax_c = []
    for k in range(2):
        ax = sf_bot.add_subplot(gs_c[0, k])
        axd = sf_bot.add_subplot(gs_c[1, k], sharex=ax)
        ax_c.append((ax, axd))

    # (a) the CDF of |dPL| over the field: forecast error (solid, marker at the median) and random days (thin dashed)
    for thr in THRESHOLDS:
        ax_a.axvline(float(thr), color=MUTED, lw=0.6, ls=":", zorder=1)
    for site, label, _, regime, marker in SITES:
        col = CLASS_COLORS[regime]
        a, b = fc[site], rd[site]
        ax_a.plot(b["x"], 100 * b["cdf"], color=col, lw=0.7, ls="--", alpha=0.75, zorder=2)
        ax_a.plot(a["x"], 100 * a["cdf"], color=col, lw=1.2, ls="-", zorder=3)
        ax_a.plot([a["field"]["quantiles_db"]["50"]], [50.0], marker=marker, ms=4.6, color=col, mec="white", mew=0.6, ls="none", zorder=5)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.1, 40.0)
    ax_a.set_ylim(0, 100)
    ax_a.set_xticks([0.1, 0.3, 1, 3, 10, 30])
    ax_a.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    ax_a.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_a.set_xlabel("Loss change $|\\Delta\\mathrm{PL}|$ between the pair (dB)")
    ax_a.set_ylabel("Share of the field (%)")
    # panel titles without letters: each panel is a LaTeX subfigure lettered (a)-(c) by subcaption (5 Nov 2026)
    ax_a.set_title("Distribution of $|\\Delta\\mathrm{PL}|$ over the field", loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)

    # (b) exceedance fractions at 3, 6 and 10 dB per site: forecast (filled) against random days (open)
    alphas = {"3": 1.0, "6": 0.62, "10": 0.3}
    w = 0.12
    offs = {thr: (k - 1) * 2.25 * w for k, thr in enumerate(THRESHOLDS)}
    ymax = 0.0
    for i, (site, label, short, regime, _) in enumerate(SITES):
        col = CLASS_COLORS[regime]
        for thr in THRESHOLDS:
            x0 = i + offs[thr]
            vf = 100 * fc[site]["field"]["exceedance"][thr]
            vr = 100 * rd[site]["field"]["exceedance"][thr]
            ymax = max(ymax, vf, vr)
            ax_b.bar(x0 - 0.5 * w - 0.01, vf, width=w, color=col, alpha=alphas[thr], lw=0, zorder=3)
            ax_b.bar(x0 + 0.5 * w + 0.01, vr, width=w, facecolor="white", edgecolor=col, alpha=alphas[thr], lw=0.8, zorder=3)
    ax_b.set_xticks(range(len(SITES)))
    ax_b.set_xticklabels([("*" if s in TRAINING_SITES else "") + short for s, _, short, *_ in SITES], rotation=30, ha="right", rotation_mode="anchor")
    for t, (_, _, _, regime, _) in zip(ax_b.get_xticklabels(), SITES):
        t.set_color(CLASS_COLORS[regime])
    ax_b.tick_params(axis="x", length=0, pad=4)
    ax_b.set_xlim(-0.6, len(SITES) - 0.4)
    ax_b.set_ylim(0, 1.12 * ymax)
    ax_b.set_ylabel("Share of the field (%)")
    ax_b.grid(False, axis="x")
    for x in (2.5, 5.5):
        ax_b.axvline(x, color=MUTED, lw=0.6, ls=":", zorder=1)
    ax_b.set_title("Share of the field with $|\\Delta\\mathrm{PL}|$ above 3, 6 and 10 dB", loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)

    # the encoding legend of (a) and (b), above both
    enc = [(Line2D([], [], color=INK, lw=1.2), Patch(facecolor=INK, lw=0)),
           (Line2D([], [], color=INK, lw=0.7, ls="--"), Patch(facecolor="white", edgecolor=INK, lw=0.8))]
    enc += [Patch(facecolor=INK, alpha=alphas[t], lw=0) for t in THRESHOLDS]
    enc_labels = ["Truth vs forecast estimate", "Two random training days"] + [f"> {t} dB" for t in THRESHOLDS]
    enc_legend = sf_top.legend(handles=enc, labels=enc_labels, loc="outside upper center", ncol=5, fontsize=8, frameon=False,
                               handlelength=2.6, columnspacing=1.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    # the site legend of (a): colour = regime, marker = site; * marks the training sites of C2-C4
    handles = []
    for regime in ("deep", "shelf", "shallow"):
        for s, label, _, reg, marker in SITES:
            if reg == regime:
                handles.append(Line2D([], [], color=CLASS_COLORS[regime], lw=1.2, marker=marker, ms=4.6, mec="white", mew=0.6,
                                      label=f"{label}{'*' if s in TRAINING_SITES else ''}"))
    site_legend = sf_top.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8, frameon=False, columnspacing=2.4,
                                handlelength=2.6)

    # (c) the PL distribution itself: truth and estimate CDFs at a deep and a shelf site, their difference and the KS distance
    for k_c, ((site, regime), (ax, axd)) in enumerate(zip(SHIFT_SITES, ax_c)):
        col = CLASS_COLORS[regime]
        label = next(lab for s, lab, *_ in SITES if s == site)
        a, b = fc[site], rd[site]
        x = a["fine_grid"]
        Ft, Fe = np.asarray(a["pl"]["fine_cdf_truth"]), np.asarray(a["pl"]["fine_cdf_estimate"])
        Rt, Re = np.asarray(b["pl"]["fine_cdf_truth"]), np.asarray(b["pl"]["fine_cdf_estimate"])
        inside = np.where((Ft > 0.002) & (Ft < 0.998))[0]
        lo, hi = x[max(inside[0] - 6, 0)], x[min(inside[-1] + 6, x.size - 1)]
        ax.plot(x, 100 * Ft, color=col, lw=1.4, ls="-", zorder=3)
        ax.plot(x, 100 * Fe, color=INK, lw=1.0, ls="--", zorder=4)
        qt, qe = a["pl"]["pl_quantiles_truth_db"], a["pl"]["pl_quantiles_estimate_db"]
        for q, ls in (("10", ":"), ("50", "-"), ("90", ":")):
            if qt[q] is not None:
                ax.plot([qt[q], qt[q]], [0, float(q)], color=col, lw=0.6, ls=ls, alpha=0.8, zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 100)
        ax.tick_params(labelbottom=False)
        if k_c == 0:  # same quantity in both columns: labelled once
            ax.set_ylabel("Share with propagation\nloss $\\leq$ L (%)")
        ks_at = a["pl"]["ks_at_db"]
        # the panel is named only; its KS distance, the level where it is reached and the quantile shifts are in the
        # caption (write_caption), not crammed into a two-line title (5 Nov 2026 audit)
        ax.set_title(f"{label} ({'deep' if regime == 'deep' else 'shelf'})", loc="left", fontsize=8, color=INK, pad=3)
        # the difference of the two CDFs, in percentage points, with the random-day pair's difference as the null
        axd.axhline(0.0, color=MUTED, lw=0.6, zorder=1)
        axd.plot(x, 100 * (Re - Rt), color=col, lw=0.8, ls="--", alpha=0.8, zorder=2)
        axd.plot(x, 100 * (Fe - Ft), color=INK, lw=1.0, zorder=3)
        k = int(np.argmin(np.abs(x - ks_at)))
        axd.plot([x[k]], [100 * (Fe - Ft)[k]], marker="o", ms=4.2, color=INK, mec="white", mew=0.6, ls="none", zorder=5)
        axd.set_xlim(lo, hi)
        dmax = 100 * max(np.abs(Fe - Ft).max(), np.abs(Re - Rt).max())
        axd.set_ylim(-1.3 * dmax, 1.3 * dmax)
        axd.set_xlabel("Propagation loss L (dB re 1 m)")
        if k_c == 0:
            axd.set_ylabel("Difference\n(points)")
    title_c = sf_bot.suptitle("The loss distribution of the truth and of its forecast estimate, whole field", x=0.01, ha="left", fontsize=8,
                              fontweight="bold", color=INK)
    site_cols = [CLASS_COLORS[r] for _, r in SHIFT_SITES]
    c_handles = [tuple(Line2D([], [], color=c, lw=1.4) for c in site_cols), Line2D([], [], color=INK, lw=1.0, ls="--"),
                 Line2D([], [], color=INK, lw=1.0), tuple(Line2D([], [], color=c, lw=0.8, ls="--") for c in site_cols)]
    c_labels = ["Truth (site colour)", "Forecast estimate", "Estimate minus truth (lower panels; dot at the Kolmogorov–Smirnov distance)",
                "Second minus first random day (lower panels)"]
    c_legend = sf_bot.legend(handles=c_handles, labels=c_labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False,
                             handlelength=2.6, columnspacing=2.4, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})

    save(fig, NAME, exts=("pdf", "png"))
    # The encoding legend above (a) and (b) and the site legend beneath them serve both and are strips without a letter.
    # Pad 1 pt: with the default 2 pt, (c) prints 7.132 in, which rounds up to 7.14 in, over the 516 pt text width.
    save_panels(fig, [("legend", [enc_legend]), ("a", [ax_a]), ("b", [ax_b]), ("sitelegend", [site_legend]),
                      ("c", [a for pair in ax_c for a in pair] + [title_c, c_legend])], NAME, pad_pt=1.0)
    plt.close(fig)

    def numbers(d: dict) -> dict:
        """The scalar statistics (the histograms and CDF arrays stay in the calibration files)."""
        def strip(v):
            return {k: strip(w) for k, w in v.items() if not (isinstance(w, list) and len(w) > 12)} if isinstance(v, dict) else v
        return {k: strip(v) for k, v in d.items() if not isinstance(v, np.ndarray)}

    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(
        {s: {"label": label, "regime": regime, "forecast": numbers(fc[s]), "random": numbers(rd[s])} for s, label, _, regime, _ in SITES}, indent=1))
    write_caption(fc, rd)
    return txt


def write_caption(fc: dict, rd: dict) -> None:
    labels = {s: lab for s, lab, *_ in SITES}
    order = ["indian_ocean", "atl3", "ne_pacific", "grand_banks", "celtic_sea", "nw_australia", "yellow_sea", "north_sea", "persian_gulf"]

    def q(site: str, which: str, pct: str) -> float:
        return (fc if which == "fc" else rd)[site]["field"]["quantiles_db"][pct]

    def ex(site: str, which: str, thr: str) -> float:
        return 100 * (fc if which == "fc" else rd)[site]["field"]["exceedance"][thr]

    sig = ", ".join(f"{labels[s]} {fc[s]['realised_std']:.2f}" for s in order)
    med = ", ".join(f"{labels[s]} {q(s, 'fc', '50'):.2f}" for s in order)
    p90 = ", ".join(f"{q(s, 'fc', '90'):.1f}" for s in order)
    p90r = ", ".join(f"{q(s, 'rd', '90'):.1f}" for s in order)
    f6 = ", ".join(f"{ex(s, 'fc', '6'):.1f}" for s in order)
    f6r = ", ".join(f"{ex(s, 'rd', '6'):.1f}" for s in order)
    ks = ", ".join(f"{fc[s]['pl']['ks_distance']:.4f}" for s in order)
    ksr = ", ".join(f"{rd[s]['pl']['ks_distance']:.4f}" for s in order)
    a, c = fc["atl3"], fc["celtic_sea"]

    def shift(d: dict) -> str:
        """The median PL shift of panel (c), with the truth and estimate medians and the p10 / p90 shifts (once the
        second line of the panel's title)."""
        qt, qe, sh = d["pl"]["pl_quantiles_truth_db"], d["pl"]["pl_quantiles_estimate_db"], d["pl"]["pl_quantile_shift_db"]
        if None in (qt["50"], qe["50"], sh["10"], sh["50"], sh["90"]):
            return f"${sh['50']:+.3f}$~dB" if sh["50"] is not None else "n/a"
        return (f"${sh['50']:+.3f}$~dB (from {qt['50']:.1f} to {qe['50']:.1f}~dB; the 10th and 90th percentiles by ${sh['10']:+.3f}$ "
                f"and ${sh['90']:+.3f}$~dB)")
    up = ", ".join(f"{labels[s]} {fc[s]['upper']['quantiles_db']['50']:.2f}" for s in ["indian_ocean", "atl3", "ne_pacific"])
    n = a["n_profiles"]
    R = a["radius_m"] / 1e3
    cap = rf"""\caption{{What the forecast error does to the propagation-loss field itself, independent of any source level or detection threshold.
    Each of the {n} training days of a site is the truth, and its estimate is the one the mismatch stages observe: the truth plus the deviation $\Delta c$ of a member drawn at random from the selected set of that day (main text, Section~VI-C), whose root-mean-square error over the column is {sig}~m\,s$^{{-1}}$; truth and estimate are both solved with env-identical full-mode 15~Hz runs over the real seabed at six source positions and twelve bearings, and every statistic is pooled over the water-column cells of the whole 44~km domain (the {R:.0f}~km radius, ranges beyond 1~km).
    (a)~The cumulative distribution of the loss change $|\Delta\mathrm{{PL}}|$ between truth and estimate, one line per site coloured by regime (blue deep, orange shelf, magenta shallow; the marker, at the median, distinguishes the sites of a regime; * marks the four training sites), with the same distribution for two random training days as the thin dashed line of the same colour; the dotted verticals are the 3, 6 and 10~dB thresholds of (b).
    (b)~The share of the field changed by more than 3, 6 and 10~dB (left to right in each group), filled for the forecast estimate and open for two random days.
    (c)~The loss distribution itself at ATL3 and the Celtic Sea: the share of the field with $\mathrm{{PL}} \leq L$ for the truth fields (solid) and the estimate fields (dashed), with the p10, median and p90 of the truth marked, and beneath it the difference of the two CDFs in percentage points, the dot at the Kolmogorov--Smirnov distance and the random-day difference as the null reference.
    The median $|\Delta\mathrm{{PL}}|$ under the forecast error is {med}~dB, the 90th percentile in the same order {p90}~dB (random days: {p90r}~dB), and the share of the field changed by more than 6~dB is {f6}\,\% (random days: {f6r}\,\%); over the upper 200~m of the deep sites the medians are {up}~dB.
    The distribution of the loss itself barely moves: the KS distance between the truth and estimate CDFs is {ks} (random days: {ksr}), reached at {a['pl']['ks_at_db']:.0f}~dB at ATL3 and {c['pl']['ks_at_db']:.0f}~dB at the Celtic Sea in (c), and the median PL shifts by {shift(a)} at ATL3 and {shift(c)} at the Celtic Sea.
    The forecast error therefore redistributes the loss within the field, cell by cell, without changing its overall distribution: whether any of it matters for detection is then a question of the source level and the receiver, Fig.~\ref{{fig:pcv4_significance}}, whereas the numbers here hold for every source.}}
  \label{{fig:pcv4_pl_distribution}}
"""
    path = OUT / f"{NAME}_caption.tex"
    path.write_text(cap)
    print("wrote", path)


if __name__ == "__main__":
    main()
