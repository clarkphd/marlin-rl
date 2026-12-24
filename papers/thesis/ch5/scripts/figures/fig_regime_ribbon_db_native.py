"""NATIVE-CAMPAIGN copy (10 Aug 2026): anchors reset to the all-months,
native-grid, mean-reference product; everything else byte-identical.

fig_regime_ribbon_db.py - dB-ANOMALY ribbon panels (paper fig:freq_effect,
panels a-d) for the dB-metric conversion of the ATL3 paper.

Copy of fig_regime_ribbon.py (which stays the percentage-metric generator)
with the per-slice statistics read from the precomputed dB-anomaly product:
per-slice bias = the within-slice mean PL anomaly in dB (column 'mean_dB'),
per-slice spread = the within-slice standard deviation in dB (column
'std_dB').  The panel construction is unchanged - per frequency and regime
the REGIME MEDIAN of the per-slice statistic is the line and the 25th-75th
percentile across slices is the band.

Emits FOUR standalone half-width panels (no in-figure titles; the paper's
sub-captions live in fig_reduced_effect_panels.tex):

  regime_ribbon_bias_0_25.pdf        (a) MONTHLY bias mu_DeltaL, 0-25 m
  regime_ribbon_spread_0_25.pdf      (b) MONTHLY spread sigma_DeltaL, 0-25 m
  regime_ribbon_bias_400_1000.pdf    (c) monthly bias, 400-1000 m
  regime_ribbon_spread_400_1000.pdf  (d) monthly spread, 400-1000 m
  (18 Jul 2026: displays are medians/IQR ACROSS MONTHS, Eqs 11-12)

Conventions (inherited from fig_regime_ribbon.py, ONE change):
  * Significance is now MONTH-LEVEL: the six slices of a month share that
    month's SSP field, so the slice is not the exchangeable unit - the month
    is.  Per frequency and statistic the per-slice values are first averaged
    to monthly means (groupby year,month -> mean of the six slices), then one
    two-sided Mann-Whitney cold-vs-warm test is run on the monthly means
    (49 cold vs 60 warm months).  Filled marker p < 0.05, nothing otherwise
    (the two-class encoding); both regime
    lines carry the same test's marker.
  * Regime palette: cold #2166AC, warm #B2182B.
  * Axis wording: word + symbol + (dB) - bias \\overline{\\Delta L}, spread
    \\sigma_{\\Delta L}.
  * The two showcased intervals share the SAME y-limits per statistic.
    Bias bands span -24.22..+7.36 dB (q25 at 0-25 m low frequency .. q75 at
    500 Hz), spread bands 2.75..16.71 dB.

Data: the per-slice dB-anomaly robustness parquet (one file; columns year,
month, k, regime, freq, interval, mean_dB, std_dB), default

  ~/Documents/university/writing/thesis-revised-staging/figure_scripts/
      output/atlantic/robustness/response/acoustic_dB_perslice.parquet

overridable via ATL3_DB_PERSLICE_PARQUET.  Guards (STOP if off by >0.02):
294 cold / 360 warm slices (49/60 months) at 0-25 m, cold regime mean of the
per-slice bias at 0-25 m @ 200 Hz = -10.20 dB, and the warm-cold separation
of the regime means there = +8.65 dB.

Outputs land DIRECTLY in the paper figures directory (same filenames as the
percentage-metric panels), default

  ~/Documents/university/writing/test_latex-branch/figures/

overridable via ATL3_DB_FIG_DIR.

Production invocation (2026-07-16 dB-metric conversion):

  MPLBACKEND=Agg .../venvs/marlin3_env/bin/python fig_regime_ribbon_db.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter, NullLocator
from scipy import stats as sps

from _style import fs, paper_style, pdf_to_png

# LaTeX-matched typography; panels DESIGNED at the final half-width so the
# 10/9 pt rc sizes render at true size on the page (fig_reduce_freq_effect).
W = paper_style("half")
W = 3.15   # 2.72 -> 3.15 in (5 Sep 2026): two panels + 0.2 in gap fill the 6.5 in text width; room for 13 pt log-axis tick labels
plt.rcParams["savefig.bbox"] = "standard"     # exact canvas, no tight crop

# ---- shared panel geometry (inches): identical canvases so the two-up row
# of fig_reduced_effect_panels.tex aligns. LM = 0.61 clears the rotated
# ylabel symbol (the overbar lesson of fig_reduce_freq_effect; the dB
# metric's \overline{\Delta L} is no taller).
LM = 1.02   # 0.61 -> 1.02 (5 Sep 2026): 13 pt tick labels + two-line rotated ylabel
RM = 0.10   # 0.06 -> 0.10 (5 Sep 2026): last 13 pt x tick label
BM = 0.52   # 0.42 -> 0.52: 13 pt tick labels + xlabel
AH = 1.10   # 1.40 -> 1.10 (5 Sep 2026: composite height at 13 pt); 1.58 -> 1.40 (review round 2): the six-panel composite plus its
            # self-contained caption must fit one text page; 2 x 0.18 in here
            # buys the two caption lines that were overrunning the footer
PH = BM + AH + 0.10

PERSLICE_PARQUET = Path(os.environ.get(
    "ATL3_DB_PERSLICE_PARQUET",
    str(Path(__file__).resolve().parents[2] / "products" / "acoustic" / "native_perslice_meanref.parquet")))

OUT_DIR = Path(os.environ.get(
    "ATL3_DB_FIG_DIR",
    str(Path(__file__).resolve().parents[2] / "output" / "figures")))

INTERVALS = ["0-25", "25-50", "50-100", "100-200", "200-400", "400-1000",
             "1000-4000"]
FREQS = [10, 20, 50, 100, 200, 500]

# regime palette of the propagation figures (fig_reduce_violins,
# fig_month_chain): the SI grids behind this composite use the same colours.
RCOL = {"Nina": "#2166AC", "Nino": "#B2182B"}
RLAB = {"Nina": "Niña (cold)", "Nino": "Niño (warm)"}

# Shared per-statistic y-limits over BOTH showcased intervals.  The panels
# plot the single regime-mean values (double-bar mu/sigma of manuscript
# Eqs 16-17) with 95% CI bands: bias CIs span -16.91..+1.07 dB, spread CIs
# 2.96..14.51 dB over both intervals, all frequencies, both regimes.
BIAS_YLIM = (-18, 3)
SPREAD_YLIM = (0, 16)

# authoritative dB-metric anchors, 0-25 m @ 200 Hz (regime means of the
# per-slice bias, dB; verified to +/-0.02 before anything draws)
GUARD_COLD_MEAN = -8.38
GUARD_SEP = 8.03


def sig_marker(ax, x, y, p, color="black", ms=4.2, zorder=6):
    """The one significance encoding (two classes: the marginal 0.05<=p<0.1 tier is abolished): filled marker
    raw month-level MW p<0.05, nothing otherwise (plain-p revert, 16 Jul
    2026 evening)."""
    if not (np.isfinite(p) and p < 0.05):
        return
    ax.plot([x], [y], marker="o", ls="", ms=ms, mfc=color,
            mec=color, mew=0.9, zorder=zorder, clip_on=False)


def log_freq_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(FREQS)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    # 12 pt frequency labels (5 Sep 2026): the panel is included at its
    # canvas width, so 12 pt renders at 12 pt; at 13 pt "100" and "200"
    # touched on the log axis.
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlim(8.2, 610)
    ax.set_xlabel("Frequency (Hz)")


def _panel():
    fig = plt.figure(figsize=(W, PH))
    ax = fig.add_axes([LM / W, BM / PH, (W - LM - RM) / W, AH / PH])
    return fig, ax


def _save(fig, name):
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    assert (tb.x0 > -0.005 and tb.y0 > -0.005
            and tb.x1 < w + 0.005 and tb.y1 < h + 0.005),         (name, tuple(tb.extents), (w, h))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=450)
    plt.close(fig)
    pdf_to_png(out)
    print(f"saved {out}")


# ---------------------------------------------------------------------------
def load_slices() -> pd.DataFrame:
    assert PERSLICE_PARQUET.exists(), (
        f"per-slice dB parquet not found at {PERSLICE_PARQUET} — point "
        f"ATL3_DB_PERSLICE_PARQUET at the dB-anomaly robustness product "
        f"(see module header)")
    df = pd.read_parquet(PERSLICE_PARQUET)
    df = df[df.interval.isin(INTERVALS)]
    # guards: slice counts + the authoritative dB-metric anchors
    a = df[(df.freq == 200) & (df.interval == "0-25")
           & (df.regime == "Nina")]["mean_dB"].values
    b = df[(df.freq == 200) & (df.interval == "0-25")
           & (df.regime == "Nino")]["mean_dB"].values
    assert (len(a), len(b)) == (2450, 3000), (len(a), len(b))  # N=50 counts
    am, bm = a.mean(), b.mean()
    assert abs(am - GUARD_COLD_MEAN) < 0.02, (
        f"AUTHORITATIVE cold regime mean 0-25 m @200 Hz: got {am:+.4f}, "
        f"expected {GUARD_COLD_MEAN:+.2f} +/- 0.02 — STOP, wrong data")
    assert abs((bm - am) - GUARD_SEP) < 0.02, (
        f"AUTHORITATIVE separation 0-25 m @200 Hz: got {bm - am:+.4f}, "
        f"expected {GUARD_SEP:+.2f} +/- 0.02 — STOP, wrong data")
    print("source verified: 0-25 m @200 Hz dB-metric bias, regime means "
          "cold %.2f / warm %.2f / sep +%.2f dB  (n=%d/%d slices)"
          % (am, bm, bm - am, len(a), len(b)))
    return df


def monthly_means(df) -> pd.DataFrame:
    """Aggregate the six slices of each month to one monthly mean per
    statistic (the exchangeable unit of the significance tests)."""
    mon = (df.groupby(["year", "month", "regime", "freq", "interval"],
                      observed=True)[["mean_dB", "std_dB"]]
             .mean().reset_index())
    n_cold = ((mon.freq == 200) & (mon.interval == "0-25")
              & (mon.regime == "Nina")).sum()
    n_warm = ((mon.freq == 200) & (mon.interval == "0-25")
              & (mon.regime == "Nino")).sum()
    assert (n_cold, n_warm) == (49, 60), (n_cold, n_warm)
    return mon


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (1-D)."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


# The full interval set of the paper's 42 interval x frequency cells: the
# BH adjustment must run over the SAME family as the heatmap panels (e)/(f)
# (fig_regime_summary_heatmaps_db.py), of which the ribbon intervals are a
# subset — review round 2, 2026-07-16.
ALL_INTERVALS = ("0-25", "25-50", "50-100", "100-200", "200-400",
                 "400-1000", "1000-4000")


def compute_stats(df, ribbon_intervals=("0-25", "400-1000")):
    """Regime-mean of the monthly statistic (the double-bar mu/sigma of
    manuscript Eqs 16-17: mean over the 49/60 regime months of the monthly
    value) + MONTH-LEVEL Mann-Whitney p per statistic for the RIBBON
    intervals (0-25 m plus the 400-1000 m comparison interval). The markers encode the RAW month-level p (plain-p revert,
    16 Jul 2026 evening); the BH-adjusted 42-cell family is computed
    alongside as the reserve check and asserted to give the same marker
    pattern on the ribbon cells."""
    mon = monthly_means(df)

    def cell(frame, f, iv, reg, stat):
        return frame[(frame.freq == f) & (frame.interval == iv)
                     & (frame.regime == reg)][stat].dropna().values

    q = {}    # (stat, regime, interval) -> DataFrame[freq x mean]
    mw = {}   # (stat, freq, interval) -> BH-adjusted month-level MW p
    # Regime mean across MONTHS (E. Clark, 23 Jul 2026: panels a-d plot the
    # single double-bar value of manuscript Eqs 16-17 -- the mean over the
    # 49/60 regime months -- so the display matches the defined estimand;
    # previously medians and IQR over months).
    def mean_ci(v):
        """Double-bar mean and its 95% CI half-width from the monthly
        values (the exchangeable unit; t interval, n = 49/60 months)."""
        m = np.mean(v)
        h = sps.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))
        return m, m - h, m + h

    for stat in ("mean_dB", "std_dB"):
        for iv in ribbon_intervals:
            for reg in ("Nina", "Nino"):
                rows = [mean_ci(cell(mon, f, iv, reg, stat)) for f in FREQS]
                q[(stat, reg, iv)] = pd.DataFrame(
                    rows, index=FREQS, columns=["mean", "lo", "hi"])
        # RAW month-level MW p per ribbon cell (E. Clark, 16 Jul 2026
        # evening: plain p-values in the paper). The BH-adjusted family
        # variant is retained below as the reserve analysis and asserted
        # to leave the ribbon marker pattern unchanged.
        keys, raw = [], []
        for iv in ALL_INTERVALS:
            for f in FREQS:
                keys.append((iv, f))
                raw.append(sps.mannwhitneyu(
                    cell(mon, f, iv, "Nina", stat),
                    cell(mon, f, iv, "Nino", stat),
                    alternative="two-sided")[1])
        adj = bh_adjust(np.array(raw))
        for (iv, f), praw, pa in zip(keys, raw, adj):
            if iv in ribbon_intervals:
                mw[(stat, f, iv)] = float(praw)
                assert (praw < 0.05) == (pa < 0.05), (
                    f"ribbon marker {stat} {iv} {f} Hz differs between raw "
                    f"({praw:.3g}) and BH-adjusted ({pa:.3g}) p — update the "
                    f"module header and the paper if this ever fires")
    return q, mw


# ---------------------------------------------------------------------------
def ribbon_panel(q, mw, stat, ylim, name, interval="0-25",
                 zero_line=False, legend=False):
    # The two showcased intervals share the SAME y-limits per statistic so
    # the panels are directly comparable (the near-zero deep bias IS the
    # message). Axis wording: a word plus the
    # symbol plus (dB); dB-metric symbols \overline{\Delta L} /
    # \sigma_{\Delta L}.
    fig, ax = _panel()
    for reg in ("Nina", "Nino"):
        s = q[(stat, reg, interval)]
        ax.fill_between(FREQS, s.lo, s.hi, color=RCOL[reg],
                        alpha=0.20, lw=0, zorder=2)
        ax.plot(FREQS, s["mean"], "-", color=RCOL[reg], lw=1.7, zorder=4)
    if zero_line:
        ax.axhline(0, color="black", lw=0.6, ls=":", zorder=2)
    log_freq_axis(ax)
    ax.set_ylim(*ylim)
    # spread symbol carries the explicit "cell" subscript (review round 2:
    # within-slice spread over cells vs slice-to-slice spread need visually
    # distinct notation; matches the manuscript's \sdelta redefinition)
    # Monthly-statistic symbols of manuscript Eqs 11-12 (mu for the mean
    # bias per the 18 Jul 2026 notation overhaul; "cell" subscript retired
    # with the slice-to-slice spread).
    # Two-line labels (5 Sep 2026): at 13 pt the one-line "Spread ... (dB)"
    # overran the 1.10 in axes height and was clipped at the canvas top.
    ax.set_ylabel((r"Bias $\overline{\overline{\mu}}^{(PL)}$" if stat == "mean_dB"
                   else r"Spread $\overline{\overline{\sigma}}^{(PL)}$") + "\n(dB)", linespacing=1.0)
    if legend:
        # composite keys: the regime-mean line drawn over its translucent
        # 95% CI band swatch (same alpha as the plotted band), one per
        # regime - the key itself says band and line belong together. A
        # third key names the shaded band as the 95% CI.
        handles = [(Patch(facecolor=RCOL[r], alpha=0.20, edgecolor="none"),
                    Line2D([0], [0], color=RCOL[r], lw=1.7))
                   for r in ("Nina", "Nino")]
        labels = [RLAB[r] for r in ("Nina", "Nino")]
        handles += [Patch(facecolor="0.55", alpha=0.35, edgecolor="none")]
        labels += ["95% CI"]
        ax.legend(handles, labels,
                  handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
                  loc="lower left", fontsize=fs(7), handlelength=1.7,
                  handletextpad=0.5, labelspacing=0.35,
                  borderaxespad=0.3, frameon=False)
    _save(fig, name)


# ---------------------------------------------------------------------------
def main():
    df = load_slices()
    q, mw = compute_stats(df)

    # Legend moved from (a) to (c) (5 Sep 2026): at 13 pt it covered the cold
    # ribbon in (a); the 400-1000 m bias panel has nothing below its zero line.
    ribbon_panel(q, mw, "mean_dB", BIAS_YLIM, "regime_ribbon_bias_0_25.pdf",
                 interval="0-25", zero_line=True)
    ribbon_panel(q, mw, "std_dB", SPREAD_YLIM, "regime_ribbon_spread_0_25.pdf",
                 interval="0-25")
    ribbon_panel(q, mw, "mean_dB", BIAS_YLIM,
                 "regime_ribbon_bias_400_1000.pdf",
                 interval="400-1000", zero_line=True, legend=True)
    ribbon_panel(q, mw, "std_dB", SPREAD_YLIM,
                 "regime_ribbon_spread_400_1000.pdf", interval="400-1000")

    for iv in ("0-25", "400-1000"):
        print(f"\nMonth-level Mann-Whitney p (cold vs warm, {iv} m) "
              f"per frequency:")
        for stat, lab in (("mean_dB", "bias  "), ("std_dB", "spread")):
            n_sig = sum(mw[(stat, f, iv)] < 0.05 for f in FREQS)
            print(f"  {lab}: " + "  ".join(f"{f}Hz {mw[(stat, f, iv)]:.1e}"
                                           for f in FREQS)
                  + f"   ({n_sig}/6 filled)")


if __name__ == "__main__":
    main()
