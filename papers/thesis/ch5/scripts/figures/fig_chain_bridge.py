"""fig_chain_bridge.py - the input-to-output chain-bridge figure.

One figure that carries the whole
ATL3 -> sigma_dc -> propagation-loss-spread chain across BOTH frequency and
depth, bridging the input half and the propagation half. The first half
establishes that ATL3 indexes the upper-ocean sound-speed variability
(R(ATL3, sigma_dc) = -0.339 at 0-200 m; the cold phase is the most variable);
this figure takes that same monthly sigma_dc as its x-axis and shows the
acoustic spread it produces.

Design: a GRID of panels, ONE PER DEPTH INTERVAL. Within each panel every point
is one sampled month (201 months of the combined corrected ensemble): the x is
that month's input monthly sigma_dc OF THE PANEL'S OWN DEPTH BAND, the y is the
month's OUTPUT propagation-loss spread sigma_delta in that same depth interval
(the mean of the six slices' per-slice sigma_delta, in percentage points),
COLOURED BY ATL3 PHASE (warm red / cold blue / neutral grey, the regime
palette of the ribbon and violin figures; colour is the ONLY regime channel -
the SI-consistency fix of 5 Jul 2026 dropped the earlier filled-vs-open phase
markers, which collided with the document-wide filled/open = significance
encoding). A per-frequency least-squares fit line is drawn in each panel, so
frequency is carried by the fit lines alone. Each panel is annotated with its depth
interval and, per frequency, the Pearson r where it is significant (p<0.05) so
the reader sees where the input variability maps onto the acoustic spread and
at which frequencies/depths the mapping is real.

DEPTH-MATCHED INPUTS:
each panel's x is the monthly sigma_dc of its OWN band (row 0-25 m from the
0to25m CSV, ..., row 1000-4000 m from the plain 1000to4000m CSV - the variant
every other deep-band figure uses; the *_atl3 CSV is a different product and
shifts the deep row by 0.01-0.02). The former single-band design (all panels
against the 0-200 m aggregation-peak input) is the MEDIATION view; its matrix
remains valid and is retained as the sigma_dc column of the pairing table, but
the figure and chain_bridge_correlations.csv are now band-matched. The band
scales differ by an order of magnitude down the column (0-25 m ~2-4 m/s,
1000-4000 m ~0.5 m/s), so the x-axis is per-panel; one shared x-label names
the convention.

Data: the median-referenced per-slice interval stats
(pctdiff_interval_stats_labelled.parquet; all seven intervals x six frequencies,
with month labels) aggregated to one sigma_delta per (month, interval,
frequency); x from the monthly sigma_dc pipeline of fig_lag_alignment.py
(monthly_true on the corrected disjoint band CSVs) under TRUE month labels;
phase from the ATL3 index. The corrected loaders reproduce the published input
lag-0 R (-0.334 at 0-200 m) on the way in, asserted before any point is
plotted, so the figure cannot drift from the first-half result it connects to;
the full matched 7x6 correlation matrix is asserted cell-for-cell (2 dp)
against the verified anchors (MATCHED_ANCHORS below) before anything is saved.

sigma_delta is the spread the propagation half reports as the modal-interference
statistic; with the neutral-MEDIAN reference (s4a_build_neutral_reference.py) the
spread is read against the neutral baseline. The bridge therefore makes the
"missing middle link" of the chain explicit at every depth and frequency, not
only at 200 Hz.

INPUTS (promoted from the staging worktree 2026-07-01; the published paper
figure was generated there and is reproduced bit-for-bit, CreationDate aside,
by the invocation below). One env override selects the y-side product:

  ATL3_LABELLED_PARQUET  the Run-10 labelled interval-stats parquet; defaults
                         to this repo's output/atlantic copy, but the Run-10
                         product currently lives in the STAGING output (the
                         live copy is a stale pre-combined-ensemble file,
                         rejected by the 201-month guard in main()).

Production invocation (2026-07-01 final-draft regeneration — the corrected
sigma_dc CSVs are now REQUIRED; the r annotations and the correlations CSV
are recomputed from the corrected pairing and supersede the legacy table):

  ATL3_CSV_DIR=~/Documents/university/writing/thesis-revised/figure_scripts/pipeline/data_corrected \
  ATL3_LABELLED_PARQUET=~/Documents/university/writing/thesis-revised-staging/figure_scripts/output/atlantic/pctdiff_interval_stats_labelled.parquet \
  MPLBACKEND=Agg .../venvs/marlin3_env/bin/python fig_chain_bridge.py

*** PROVENANCE (resolved 2026-07-01) *** The pre-restructure paper figure
was generated with ATL3_CSV_DIR unset, i.e. on the PRE-CORRECTION
(swapped-T/S) sigma_dc record (~1.3 m/s scale vs ~3.6 m/s corrected), with
the legacy/published 0-200 m R = -0.339 as its input guard. The guard below
is now the corrected-store value, R = -0.334 at 0-200 m
(pipeline/results/s1_input_stats.json; the paper quotes -0.334), so running
against the legacy CSVs fails loudly instead of silently reproducing the
mixed-provenance figure. ATL3 phase markers are drawn from the labelled
parquet's regime column (the +/-0.4 degC event threshold used everywhere in
the paper), not from the sign of the index.

NOTE: the script copies its output into PAPER_FIG_DIR and THESIS_FIG_DIR
(fig_lag_alignment paths) as a side effect.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats as sps

import _style  # noqa: F401  (sets the thesis rc; paper_style overrides below)
from _style import OUTPUT_ATLANTIC, paper_style, pdf_to_png
from fig_lag_alignment import (PAPER_FIG_DIR, THESIS_FIG_DIR, LEGACY_DIR,
                               load_atl3_monthly, monthly_true)

LABELLED = Path(os.environ.get(
    "ATL3_LABELLED_PARQUET",
    str(OUTPUT_ATLANTIC / "pctdiff_interval_stats_labelled.parquet")))

# input band that ATL3 indexes (the demonstrated aggregation peak); retained as
# the MEDIATION column of the pairing table (fig_month_chain and the heatmap's
# end-to-end anchor r(ATL3, sigma_dc) use it) and as the input guard band.
SIGMA_BAND_CSV = "spatial_diff_stats_0to200m_coarsen_10x20.csv"
SIGMA_BAND_LABEL = "0–200 m"
PUBLISHED_LAG0 = -0.334   # R(ATL3, sigma_dc) at 0-200 m on the CORRECTED store
                          # (s1_input_stats.json lag0 0to200m = -0.3337)

INTERVALS = ["0-25", "25-50", "50-100", "100-200", "200-400", "400-1000",
             "1000-4000"]
# Depth-matched input bands (3 Jul 2026): the seven disjoint corrected band
# CSVs, one per interval; monthly series via monthly_true (the
# fig_lag_alignment / regime-histogram convention). 1000-4000 m uses the PLAIN
# CSV, the deep-band product every other figure (e.g. lag_extended_pm12) reads.
BAND_CSVS = {
    "0-25":      "spatial_diff_stats_0to25m_coarsen_10x20.csv",
    "25-50":     "spatial_diff_stats_25to50m_coarsen_10x20.csv",
    "50-100":    "spatial_diff_stats_50to100m_coarsen_10x20.csv",
    "100-200":   "spatial_diff_stats_100to200m_coarsen_10x20.csv",
    "200-400":   "spatial_diff_stats_200to400m_coarsen_10x20.csv",
    "400-1000":  "spatial_diff_stats_400to1000m_coarsen_10x20.csv",
    "1000-4000": "spatial_diff_stats_1000to4000m_coarsen_10x20.csv",
}
# Verified matched matrix, r(sigma_dc(band) -> sigma_delta(band)) to 2 dp over
# the 201 sampled months (computed twice, independently), columns = FREQS. Direct Pearson p < 0.05 everywhere EXCEPT
# (100-200 m, 10 Hz) p >= 0.1, and (100-200 m, 20 Hz) and (1000-4000 m,
# 200 Hz) 0.05 <= p < 0.1.
MATCHED_ANCHORS = {
    "0-25":      [+0.33, +0.44, +0.37, +0.40, +0.55, +0.72],
    "25-50":     [+0.32, +0.42, +0.31, +0.31, +0.34, +0.41],
    "50-100":    [+0.37, +0.39, +0.29, +0.29, +0.36, +0.36],
    "100-200":   [+0.06, +0.12, +0.22, +0.26, +0.29, +0.33],
    "200-400":   [+0.46, +0.60, +0.52, +0.46, +0.31, +0.14],
    "400-1000":  [+0.48, +0.71, +0.80, +0.81, +0.82, +0.82],
    "1000-4000": [+0.35, +0.36, +0.32, +0.18, +0.14, +0.15],
}
MATCHED_OPEN = {("100-200", 20), ("1000-4000", 200)}   # 0.05 <= p < 0.1
MATCHED_NS = {("100-200", 10)}                         # p >= 0.1
# In-paper reduced variant (final-draft restructure 2026-07-02): four depth
# intervals; the full seven-interval grid goes to the SI (chain_bridge_full).
INTERVALS_REDUCED = ["0-25", "50-100", "400-1000", "1000-4000"]
# panel badges use the typographic en-dash (main-text figure convention);
# the hyphenated forms remain the data keys
INTERVAL_LABEL = {iv: f"{iv.replace('-', '–')} m" for iv in INTERVALS}
FREQS = [10, 20, 50, 100, 200, 500]
# perceptually ordered frequency palette (low -> high; viridis-like, distinct in
# print and colour-blind safe); carried by the per-panel fit lines
FCOL = {10: "#440154", 20: "#3B528B", 50: "#21908C",
        100: "#5DC863", 200: "#FDE725", 500: "#D55E00"}

# ATL3 regime partition (the +/-0.4 degC threshold of the rest of the analysis),
# the shared regime palette of fig_regime_ribbon/fig_reduce_violins/
# fig_month_chain (RCOL/COL there): scatter colour is the only regime channel
WARM_COL = "#B2182B"
COLD_COL = "#2166AC"
NEUT_COL = "#7F7F7F"


def band_monthly(csv_name: str) -> pd.Series:
    """Monthly sigma_dc of one band CSV: daily 'std' under TRUE dates,
    calendar-month means (monthly_true; the fig_lag_alignment convention)."""
    daily = pd.read_csv(LEGACY_DIR / csv_name)
    daily["day"] = pd.to_datetime(daily["day"])
    return monthly_true(daily.set_index("day")["std"].sort_index())


def month_sigma_delta() -> pd.DataFrame:
    """Per-(month, interval, frequency) OUTPUT spread sigma_delta = mean over the
    six slices of that month's per-slice sigma_delta (the labelled parquet 'std'
    column), with three inputs joined per month: sigma_dc_band (the MATCHED
    band's monthly sigma_dc, the figure's x), sigma_dc (the 0-200 m
    aggregation-peak band, the mediation view), and the ATL3 index/phase."""
    sl = pd.read_parquet(LABELLED)            # freq, regime, interval, year, month, k, mean, std
    sl = sl[sl.interval.isin(INTERVALS) & sl.freq.isin(FREQS)]
    mon = (sl.groupby(["freq", "interval", "regime", "year", "month"])
             .agg(sigma_delta=("std", "mean"),       # mean within-slice spread
                  n_slices=("std", "size"))
             .reset_index())
    assert (mon.n_slices == 6).all(), "expected exactly 6 slices per month"

    # inputs (true month labels) + ATL3, joined per month
    per = pd.PeriodIndex(pd.to_datetime(
        dict(year=mon.year, month=mon.month, day=1)), freq="M")
    mon["sigma_dc"] = band_monthly(SIGMA_BAND_CSV).reindex(per).values
    mon["sigma_dc_band"] = np.nan
    for iv in INTERVALS:
        sig_iv = band_monthly(BAND_CSVS[iv])
        m = (mon.interval == iv).values
        mon.loc[m, "sigma_dc_band"] = sig_iv.reindex(per[m]).values
    atl3 = load_atl3_monthly()
    mon["atl3"] = atl3.reindex(per).values
    assert mon[["sigma_dc", "sigma_dc_band", "atl3"]].notna().all().all(), \
        "unjoined months"
    return mon


def draw(mon, intervals, nrows, ncols, height, out_name):
    """Draw one chain-bridge grid over the given intervals; the last axis is
    the legend cell. Each panel's x is its own band's monthly sigma_dc
    (sigma_dc_band), so x-limits and ticks are per-panel - the band scales
    span ~0.5 m/s (deep) to ~4 m/s (surface) and a shared axis would flatten
    the deep panels; the y-axis stays shared."""
    W = paper_style("full")
    # sharey hides the inner columns' y tick labels: at wspace=0.20 the
    # reduced grid's per-panel tick labels overprinted the neighbouring panel
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(W, height), sharey=True,
        gridspec_kw=dict(left=0.085, right=0.985, top=0.955, bottom=0.10 if nrows == 2 else 0.058,
                         hspace=0.40, wspace=0.20))
    axes = axes.ravel()

    ymax = float(np.ceil(mon.sigma_delta.quantile(0.999)))
    yticks = np.arange(0.0, ymax + 1e-9, 2.5)
    # white backing lifts the in-panel annotations off the data cloud (the
    # scatters draw at zorder 4, above un-boxed text at its default 3)
    ANN_BOX = dict(boxstyle="round,pad=0.18", facecolor="white",
                   edgecolor="none", alpha=0.8)

    corr_rows = []
    for p, iv in enumerate(intervals):
        ax = axes[p]
        sub = mon[mon.interval == iv]
        for f in FREQS:
            d = sub[sub.freq == f]
            x = d["sigma_dc_band"].values
            y = d["sigma_delta"].values
            warm = (d["regime"] == "Nino").values
            cold = (d["regime"] == "Nina").values
            neut = ~(warm | cold)
            # colour-only regime encoding, all markers filled: filled-vs-open
            # is the document-wide significance channel and must not be reused
            ax.scatter(x[warm], y[warm], s=10, marker="o", color=WARM_COL,
                       linewidths=0, alpha=0.8, zorder=4)
            ax.scatter(x[cold], y[cold], s=10, marker="o", color=COLD_COL,
                       linewidths=0, alpha=0.8, zorder=4)
            ax.scatter(x[neut], y[neut], s=5, marker="o", color=NEUT_COL,
                       linewidths=0, alpha=0.45, zorder=2)
            if len(x) >= 3 and np.std(x) > 0:
                b, a = np.polyfit(x, y, 1)
                xx = np.array([x.min(), x.max()])
                r, pval = sps.pearsonr(x, y)
                ax.plot(xx, a + b * xx, color=FCOL[f], lw=1.3,
                        zorder=5 if pval < 0.05 else 3,
                        alpha=0.95 if pval < 0.05 else 0.45)
                corr_rows.append(dict(interval=iv, freq=f, r=r, p=pval,
                                      slope=b, n=len(x)))
        # per-panel x-limits on the panel's own band scale, 4% padding
        xv = sub["sigma_dc_band"].values
        pad = 0.04 * (xv.max() - xv.min())
        ax.set_xlim(xv.min() - pad, xv.max() + pad)
        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_ylim(0, ymax)
        ax.set_yticks(yticks)
        ax.text(0.035, 0.955, INTERVAL_LABEL[iv], transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top", ha="left",
                zorder=6, bbox=ANN_BOX)
        ann = [f"{f}: {row['r']:+.2f}"
               for f in FREQS
               for row in corr_rows
               if row["interval"] == iv and row["freq"] == f and row["p"] < 0.05]
        if ann:
            half = (len(ann) + 1) // 2
            col_l = "\n".join(ann[:half])
            col_r = "\n".join(ann[half:])
            ax.text(0.035, 0.80, "$r$ (Hz):", transform=ax.transAxes,
                    fontsize=6.4, va="top", ha="left", color="#333333",
                    zorder=6, bbox=ANN_BOX)
            ax.text(0.035, 0.715, col_l, transform=ax.transAxes,
                    fontsize=6.4, va="top", ha="left", color="#333333",
                    linespacing=1.3, zorder=6, bbox=ANN_BOX)
            if col_r:
                # column gap scales with panel width (narrower panels on the
                # three-column reduced grid need a wider fractional gap)
                ax.text(0.30 if ncols == 2 else 0.46, 0.715, col_r,
                        transform=ax.transAxes,
                        fontsize=6.4, va="top", ha="left", color="#333333",
                        linespacing=1.3, zorder=6, bbox=ANN_BOX)
        if p % ncols == 0:
            ax.set_ylabel(r"Output spread $\sigma_{\delta}$ (% points)")

    XLAB = r"Input monthly $\sigma_{\Delta c}$ of the panel's band (m s$^{-1}$)"
    # x-labels on the bottom row's data panels. Horizontally ADJACENT bottom
    # panels (the reduced grid's top-row pair) share ONE centred label: the
    # label is wider than a reduced-grid panel, so per-panel copies collide
    # across the column gap.
    n_panels = len(intervals)
    by_row: dict[int, list[int]] = {}
    for p in range(n_panels):
        if p + ncols >= n_panels:      # no data panel directly below
            by_row.setdefault(p // ncols, []).append(p)
    for ps in by_row.values():
        if len(ps) == 1:
            axes[ps[0]].set_xlabel(XLAB)
        else:
            b_l = axes[ps[0]].get_position()
            b_r = axes[ps[-1]].get_position()
            fig.text((b_l.x0 + b_r.x1) / 2.0, b_l.y0 - 0.045, XLAB,
                     ha="center", va="top",
                     fontsize=plt.rcParams["axes.labelsize"])

    # spare cells: all off; legends distributed over them (one cell on the
    # full grid, two on the reduced grid)
    spares = axes[len(intervals):]
    for sp in spares:
        sp.axis("off")
    lax = spares[0]
    pax = spares[-1]
    from matplotlib.lines import Line2D
    freq_handles = [Line2D([], [], linestyle="-", color=FCOL[f], lw=1.3,
                           label=f"{f} Hz") for f in FREQS]
    phase_handles = [
        Line2D([], [], marker="o", linestyle="", color=WARM_COL,
               markeredgecolor=WARM_COL, markersize=6,
               label="Warm (ATL3 $\\geq +0.4^{\\circ}$C)"),
        Line2D([], [], marker="o", linestyle="", color=COLD_COL,
               markeredgecolor=COLD_COL, markersize=6,
               label="Cold (ATL3 $\\leq -0.4^{\\circ}$C)"),
        Line2D([], [], marker="o", linestyle="", color=NEUT_COL,
               markeredgecolor=NEUT_COL, markersize=4,
               label="Neutral ($|$ATL3$|<0.4^{\\circ}$C)"),
    ]
    leg1 = lax.legend(handles=freq_handles, title="Frequency (fit)",
                      loc="upper left", frameon=False, fontsize=8.5,
                      title_fontsize=9, ncol=1, handlelength=1.6,
                      bbox_to_anchor=(0.00, 0.98))
    if pax is lax:
        lax.add_artist(leg1)
        anchor = (0.40, 0.98)
    else:
        anchor = (0.00, 0.98)
    pax.legend(handles=phase_handles, title="ATL3 phase (colour)",
               loc="upper left", frameon=False, fontsize=8.5,
               title_fontsize=9, handlelength=1.4, bbox_to_anchor=anchor)

    out_pdf = OUTPUT_ATLANTIC / out_name
    fig.savefig(out_pdf)
    plt.close(fig)
    pdf_to_png(out_pdf, dpi=300)
    return out_pdf, pd.DataFrame(corr_rows)


def main() -> None:
    # input-side reproduction guard: the corrected monthly sigma_dc must still
    # give the published lag-0 R against ATL3 before the bridge is drawn.
    atl3 = load_atl3_monthly()
    daily = pd.read_csv(LEGACY_DIR / SIGMA_BAND_CSV)
    daily["day"] = pd.to_datetime(daily["day"])
    sig = monthly_true(daily.set_index("day")["std"].sort_index())
    common = sig.index.intersection(atl3.index)
    r0, _ = sps.pearsonr(atl3.loc[common].values, sig.loc[common].values)
    assert round(r0, 3) == PUBLISHED_LAG0, (r0, PUBLISHED_LAG0)
    print(f"input guard: R(ATL3, sigma_dc {SIGMA_BAND_LABEL}) = {r0:+.3f} "
          f"(reproduces published {PUBLISHED_LAG0}), n = {len(common)}")

    mon = month_sigma_delta()
    uniq = mon.drop_duplicates(["year", "month"])
    n_months = uniq.shape[0]
    # ensemble guard: the published figure is the 201-month combined corrected
    # ensemble (Run-10 labelled parquet). A stale pre-combined parquet (e.g. the
    # 96-month base sweep) must fail loudly, not silently redraw the figure.
    assert n_months == 201, (
        f"labelled parquet carries {n_months} months, expected 201 — point "
        f"ATL3_LABELLED_PARQUET at the Run-10 product (see module header)")
    print(f"bridge: {n_months} sampled months; "
          f"{uniq.regime.value_counts().to_dict()} per regime")

    # In-paper reduced grid (4 intervals, 2x3 with legend cell) and the full
    # 7-interval grid for the SI (4x2 with legend cell).
    out_red, ct_red = draw(mon, INTERVALS_REDUCED, 2, 3, 4.4, "chain_bridge.pdf")
    out_full, ct = draw(mon, INTERVALS, 4, 2, 8.4, "chain_bridge_full.pdf")

    # matched-matrix reproduction guard: every cell of the full grid must
    # reproduce the verified anchors to 2 dp, with the three non-filled
    # significance cells exactly where the verification found them
    for iv in INTERVALS:
        for k, f in enumerate(FREQS):
            rr = ct[(ct.interval == iv) & (ct.freq == f)].iloc[0]
            assert round(rr.r, 2) == MATCHED_ANCHORS[iv][k], \
                (iv, f, rr.r, MATCHED_ANCHORS[iv][k])
            if (iv, f) in MATCHED_NS:
                assert rr.p >= 0.1, (iv, f, rr.p)
            elif (iv, f) in MATCHED_OPEN:
                assert 0.05 <= rr.p < 0.1, (iv, f, rr.p)
            else:
                assert rr.p < 0.05, (iv, f, rr.p)
    print("matched-matrix guard: all 42 cells reproduce the verified anchors "
          "(2 dp); significance classes as verified")

    # correlation table to stdout + csv from the FULL grid (all intervals)
    ct.to_csv(OUTPUT_ATLANTIC / "chain_bridge_correlations.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nPer-depth x per-frequency  sigma_dc(band) -> sigma_delta(band) "
          "correlation (* p<0.05, o 0.05<=p<0.1):")
    print("interval   " + " ".join(f"{f:>9}" for f in FREQS))
    for iv in INTERVALS:
        row = []
        for f in FREQS:
            m = ct[(ct.interval == iv) & (ct.freq == f)]
            if len(m):
                rr = m.iloc[0]
                flag = "*" if rr.p < 0.05 else ("o" if rr.p < 0.1 else " ")
                row.append(f"{rr.r:+.2f}{flag}")
            else:
                row.append("    .  ")
        print(f"{iv:>9}  " + " ".join(f"{c:>9}" for c in row))

    for out_pdf in (out_red, out_full):
        out_png = out_pdf.with_suffix(".png")
        for dest in (PAPER_FIG_DIR, THESIS_FIG_DIR):
            shutil.copy2(out_pdf, dest / out_pdf.name)
            if out_png.exists():
                shutil.copy2(out_png, dest / out_png.name)
    print(f"\nSaved {out_red} and {out_full}; copied to {PAPER_FIG_DIR} and {THESIS_FIG_DIR}")


if __name__ == "__main__":
    main()
