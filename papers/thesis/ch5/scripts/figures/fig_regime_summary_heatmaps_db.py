"""fig_regime_summary_heatmaps_db.py - dB-ANOMALY regime separation heatmaps
(paper fig:freq_effect, panels e/f) for the dB-metric conversion.

Copy of fig_regime_summary_heatmaps.py (which stays the percentage-metric
generator) with the per-slice statistics read from the precomputed dB-anomaly
product:

  regime_heatmap_bias_sep.pdf     (e) warm-minus-cold separation of the
                                      REGIME MEANS of the per-slice bias
                                      (column 'mean_dB', dB), every
                                      interval x frequency;
  regime_heatmap_spread_diff.pdf  (f) warm-minus-cold difference of the
                                      REGIME MEANS of the per-slice
                                      within-slice spread (column 'std_dB',
                                      dB).

Sign convention unchanged: ONE differencing order, warm-cold, in both panels
((e) positive, (f) negative throughout - the cold spread is the larger in
all 42 cells, up to 2.24 dB).  Colour scales PER PANEL, symmetric diverging
(Crameri vik) centred on zero, the smallest round bounds covering the data:
bias separations reach +11.15 dB (25-50 m, 500 Hz) -> +/-12; spread
differences reach -2.24 dB -> +/-2.5.

Significance is MONTH-LEVEL (the change from the percentage-metric
generator): the six slices of a month share that month's SSP field, so the
month, not the slice, is the exchangeable unit.  Per cell and statistic the
per-slice values are first averaged to monthly means (groupby year,month ->
mean of the six slices), then one two-sided Mann-Whitney cold-vs-warm test
runs on the monthly means (49 cold vs 60 warm months).  Corner dot filled
at RAW p < 0.05, nothing otherwise (E. Clark, 16 Jul 2026 evening: the
paper reports plain p-values; the Benjamini-Hochberg-adjusted variant of
review round 2 — 26/42 bias, 34/42 spread — remains ASSERTED in verify()
as the gated reserve analysis, archived in RESPONSE_TO_REVIEW_ROUND2.md).
Raw rejections: 28/42 bias, 34/42 spread (asserted).

Encoding: the cell/annotation/significance-dot renderer is IMPORTED from
fig_chain_heatmap (_panel), so the paper's heatmap figures are drawn by
literally the same code.  Geometry: same LaTeX contract as the percentage
metric (panel (e) 0.60\\textwidth = 3.300 in, panel (f) 0.395\\textwidth =
2.173 in, no LaTeX scaling), with the 1.57 in mesh of the median-family
variant (its "-10"/"10" colourbar-label measurement carries over to this
file's "-12"/"12") and its >5-character annotation shrink (the "+11.15"
cell).

Data + guards: the per-slice dB-anomaly robustness parquet (see
fig_regime_ribbon_db.py; ATL3_DB_PERSLICE_PARQUET overrides).  Before
anything draws, the AUTHORITATIVE dB-metric cells must reproduce to +/-0.02
(STOP otherwise): the 0-25 m / 200 Hz bias separation +8.65 dB, the
25-50 m / 500 Hz bias separation +11.15 dB, and the cold regime mean at
0-25 m / 200 Hz -10.20 dB; plus 294/360 cold/warm slices (49/60 months),
cold-larger spread in all 42 cells, the month-level rejection counts, and
both data maxima inside their scales.

Outputs land DIRECTLY in the paper figures directory (same filenames as the
percentage-metric panels), default

  ~/Documents/university/writing/test_latex-branch/figures/

overridable via ATL3_DB_FIG_DIR.

Production invocation (2026-07-16 dB-metric conversion):

  MPLBACKEND=Agg .../venvs/marlin3_env/bin/python \
      fig_regime_summary_heatmaps_db.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

import fig_chain_heatmap as fch          # paper_style("full") + bbox "standard"
from _style import fs, pdf_to_png

W = fch.W                                # 5.50 in full text width

PERSLICE_PARQUET = Path(os.environ.get(
    "ATL3_DB_PERSLICE_PARQUET",
    str(Path(__file__).resolve().parents[2] / "products" / "acoustic" / "native_perslice_meanref.parquet")))

OUT_DIR = Path(os.environ.get(
    "ATL3_DB_FIG_DIR",
    str(Path(__file__).resolve().parents[2] / "output" / "figures")))

INTERVALS = fch.INTERVALS
FREQS = fch.FREQS

# ---- panel geometry (inches): the chain-figure contract, per-panel bars ----
# AX_W = 1.57 as fig_regime_summary_heatmaps_iqr.py: its measured 0.315 in
# need for the 3-character "-10" colourbar label carries over to this file's
# "-12" (same character count).
AX_W, AX_H = 1.57, fch.AX_H            # mesh; cells 0.262 x 0.331 in vs the
H_IN = fch.H_IN                        # chain heatmaps' 0.283 x 0.331
BOT_IN = fch.BOT_IN                    # (2.80 canvas, 0.40 bottom margin)
CB_GAP_IN, CB_W_IN = fch.CB_GAP_IN, fch.CB_W_IN     # 0.07 / 0.10
LAB_IN = 1.185                         # interval labels + ylabel (chain (a))
LEFT_D_IN = 0.04                       # panel (f) left margin (chain (b))
W_C_IN = 0.600 * W                     # 3.300 in = 0.60\textwidth  (panel e)
W_D_IN = 0.395 * W                     # 2.173 in = 0.395\textwidth (panel f)

VMAX_BIAS = 12.0                       # data max +11.15 dB (25-50 m, 500 Hz)
VMAX_SPREAD = 2.5                      # data max |-2.24| dB (0-25 m, 500 Hz)

# authoritative dB-metric anchors (dB), verified to +/-0.02 (STOP otherwise):
# warm-cold separation of regime means per cell, plus one absolute level
GUARD_CELLS = {("0-25", 200): 8.65, ("25-50", 500): 11.15}
GUARD_COLD_MEAN_0_25_200 = -10.20
# month-level Mann-Whitney rejection counts of the authoritative run
GUARD_N_SIG = {"bias": 28, "spread": 34}          # raw p < 0.05
GUARD_N_SIG_BH = {"bias": 26, "spread": 34}       # BH-adjusted p < 0.05


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values, preserving shape."""
    flat = np.asarray(p, float).ravel()
    n = flat.size
    order = np.argsort(flat)
    ranked = flat[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out.reshape(np.asarray(p).shape)


def load_slices() -> pd.DataFrame:
    assert PERSLICE_PARQUET.exists(), (
        f"per-slice dB parquet not found at {PERSLICE_PARQUET} — point "
        f"ATL3_DB_PERSLICE_PARQUET at the dB-anomaly robustness product "
        f"(see module header)")
    df = pd.read_parquet(PERSLICE_PARQUET)
    df = df[df.interval.isin(INTERVALS)]
    n_cold = ((df.freq == 200) & (df.interval == "0-25")
              & (df.regime == "Nina")).sum()
    n_warm = ((df.freq == 200) & (df.interval == "0-25")
              & (df.regime == "Nino")).sum()
    assert (n_cold, n_warm) == (294, 360), (n_cold, n_warm)
    return df


def compute_grids(df):
    """Per (interval x frequency): warm-cold difference of the REGIME MEANS
    of the per-slice bias and within-slice spread (dB), and one MONTH-LEVEL
    two-sided Mann-Whitney cold-vs-warm p per cell per statistic (on the
    monthly means of the six slices; see module header)."""
    mon = (df.groupby(["year", "month", "regime", "freq", "interval"],
                      observed=True)[["mean_dB", "std_dB"]]
             .mean().reset_index())
    n_cold = ((mon.freq == 200) & (mon.interval == "0-25")
              & (mon.regime == "Nina")).sum()
    n_warm = ((mon.freq == 200) & (mon.interval == "0-25")
              & (mon.regime == "Nino")).sum()
    assert (n_cold, n_warm) == (49, 60), (n_cold, n_warm)

    def cell(frame, f, iv, reg, stat):
        return frame[(frame.freq == f) & (frame.interval == iv)
                     & (frame.regime == reg)][stat].dropna().values

    shape = (len(INTERVALS), len(FREQS))
    B, PB = np.zeros(shape), np.zeros(shape)     # bias:   warm - cold
    S, PS = np.zeros(shape), np.zeros(shape)     # spread: warm - cold
    for i, iv in enumerate(INTERVALS):
        for j, f in enumerate(FREQS):
            B[i, j] = (cell(df, f, iv, "Nino", "mean_dB").mean()
                       - cell(df, f, iv, "Nina", "mean_dB").mean())
            S[i, j] = (cell(df, f, iv, "Nino", "std_dB").mean()
                       - cell(df, f, iv, "Nina", "std_dB").mean())
            PB[i, j] = sps.mannwhitneyu(
                cell(mon, f, iv, "Nina", "mean_dB"),
                cell(mon, f, iv, "Nino", "mean_dB"),
                alternative="two-sided")[1]
            PS[i, j] = sps.mannwhitneyu(
                cell(mon, f, iv, "Nina", "std_dB"),
                cell(mon, f, iv, "Nino", "std_dB"),
                alternative="two-sided")[1]
    return B, PB, S, PS, mon


def verify(df, B, PB, S, PS):
    """The authoritative dB-metric anchors must reproduce to +/-0.02 before
    anything draws (STOP otherwise), plus the month-level rejection counts
    of the authoritative run."""
    for (iv, f), want in GUARD_CELLS.items():
        got = B[INTERVALS.index(iv), FREQS.index(f)]
        assert abs(got - want) < 0.02, (
            f"AUTHORITATIVE cell {iv} m / {f} Hz: got {got:+.4f}, "
            f"expected {want:+.2f} +/- 0.02 — STOP, wrong data")
    cold = df[(df.freq == 200) & (df.interval == "0-25")
              & (df.regime == "Nina")]["mean_dB"].mean()
    assert abs(cold - GUARD_COLD_MEAN_0_25_200) < 0.02, (
        f"AUTHORITATIVE cold regime mean 0-25 m / 200 Hz: got {cold:+.4f}, "
        f"expected {GUARD_COLD_MEAN_0_25_200:+.2f} +/- 0.02 — STOP, "
        f"wrong data")
    assert (S < 0).all(), \
        "cold-larger spread must hold in all 42 cells (warm-cold negative)"
    assert np.abs(B).max() < VMAX_BIAS and np.abs(S).max() < VMAX_SPREAD
    nb, ns = int((PB < 0.05).sum()), int((PS < 0.05).sum())
    assert nb == GUARD_N_SIG["bias"], (
        f"month-level bias rejections: got {nb}/42, expected "
        f"{GUARD_N_SIG['bias']}/42")
    assert ns == GUARD_N_SIG["spread"], (
        f"month-level spread rejections: got {ns}/42, expected "
        f"{GUARD_N_SIG['spread']}/42")
    nba, nsa = (int((bh_adjust(PB) < 0.05).sum()),
                int((bh_adjust(PS) < 0.05).sum()))
    assert nba == GUARD_N_SIG_BH["bias"], (
        f"BH-adjusted bias rejections: got {nba}/42, expected "
        f"{GUARD_N_SIG_BH['bias']}/42")
    assert nsa == GUARD_N_SIG_BH["spread"], (
        f"BH-adjusted spread rejections: got {nsa}/42, expected "
        f"{GUARD_N_SIG_BH['spread']}/42")
    print("source verified: bias separation 0-25 m @200 Hz = %+.2f dB, "
          "25-50 m @500 Hz = %+.2f dB, cold regime mean 0-25 m @200 Hz = "
          "%+.2f dB (authoritative anchors); cold-larger spread 42/42; "
          "month-level MW raw p<0.05 in %d/42 bias, %d/42 spread; "
          "BH-adjusted %d/42 bias, %d/42 spread"
          % (B[INTERVALS.index("0-25"), FREQS.index(200)],
             B[INTERVALS.index("25-50"), FREQS.index(500)], cold, nb, ns,
             nba, nsa))


def _disp(M):
    """Round to the displayed 2 dp (and normalise -0.0) so the annotations
    and the printed matrices are one text."""
    return np.round(M, 2) + 0.0


def _fit_annotations(ax):
    """The house 7 pt annotation is sized for the 5-character '+9.99' worst
    case; the dB metric has 6-character cells ('+11.15' and its neighbours)
    whose trailing digit would overhang the mesh into the white gap and
    vanish white-on-white.  Scale any 6+-character annotation down so it
    occupies the width a 5-character one does."""
    for t in ax.texts:
        n = len(t.get_text())
        if n > 5:
            t.set_fontsize(7.0 * 5.0 / n)


def _save(fig, name):
    """fch._save's canvas guard + save, directly into the paper figures
    directory (same filenames as the percentage-metric panels)."""
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    assert (tb.x0 > -0.005 and tb.y0 > -0.005
            and tb.x1 < w + 0.005 and tb.y1 < h + 0.005), \
        (name, tuple(tb.extents), (w, h))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=450)
    plt.close(fig)
    pdf_to_png(out)
    print(f"saved {out}")


def main():
    df = load_slices()
    B, PB, S, PS, _ = compute_grids(df)
    verify(df, B, PB, S, PS)
    Bd, Sd = _disp(B), _disp(S)
    # Corner dots encode the RAW month-level Mann-Whitney p (E. Clark,
    # 16 Jul 2026 evening: the paper carries plain p-values; the BH-adjusted
    # variant remains gated in verify() as the reserve analysis, 26/34 of
    # 42, archived in RESPONSE_TO_REVIEW_ROUND2.md).

    # panel (e): bias separation - interval labels + its own +/-12 colourbar
    fig_c = plt.figure(figsize=(W_C_IN, H_IN))
    ax_c = fig_c.add_axes([LAB_IN / W_C_IN, BOT_IN / H_IN,
                           AX_W / W_C_IN, AX_H / H_IN])
    pc = fch._panel(ax_c, Bd, PB, ylabels=True, vmax=VMAX_BIAS, unsigned=True)
    _fit_annotations(ax_c)
    ax_c.set_ylabel("Depth interval")
    cax_c = fig_c.add_axes([(LAB_IN + AX_W + CB_GAP_IN) / W_C_IN,
                            BOT_IN / H_IN, CB_W_IN / W_C_IN, AX_H / H_IN])
    cb_c = fig_c.colorbar(pc, cax=cax_c, ticks=[-12, -6, 0, 6, 12])
    cb_c.ax.tick_params(labelsize=fs(7.5))
    cb_c.ax.set_xlabel("dB", fontsize=fs(8.5))
    ax_c.tick_params(axis="both", labelsize=fs(9.0))
    ax_c.set_xlabel("Frequency (Hz)", fontsize=fs(10.0))
    cb_c.outline.set_linewidth(0.6)
    _save(fig_c, "regime_heatmap_bias_sep.pdf")

    # panel (f): spread difference - no interval labels, its own +/-2.5 bar
    fig_d = plt.figure(figsize=(W_D_IN, H_IN))
    ax_d = fig_d.add_axes([LEFT_D_IN / W_D_IN, BOT_IN / H_IN,
                           AX_W / W_D_IN, AX_H / H_IN])
    pd_ = fch._panel(ax_d, Sd, PS, ylabels=False, vmax=VMAX_SPREAD, unsigned=True)
    _fit_annotations(ax_d)
    cax_d = fig_d.add_axes([(LEFT_D_IN + AX_W + CB_GAP_IN) / W_D_IN,
                            BOT_IN / H_IN, CB_W_IN / W_D_IN, AX_H / H_IN])
    cb_d = fig_d.colorbar(pd_, cax=cax_d, ticks=[-2, -1, 0, 1, 2])
    cb_d.ax.tick_params(labelsize=fs(7.5))
    cb_d.ax.set_xlabel("dB", fontsize=fs(8.5))
    ax_d.tick_params(axis="both", labelsize=fs(9.0))
    ax_d.set_xlabel("Frequency (Hz)", fontsize=fs(10.0))
    cb_d.outline.set_linewidth(0.6)
    _save(fig_d, "regime_heatmap_spread_diff.pdf")

    fch._print_table("(e) warm-cold bias separation, dB metric (dB), "
                     "raw month-level MW p", Bd, PB)
    fch._print_table("(f) warm-cold spread difference, dB metric (dB), "
                     "raw month-level MW p", Sd, PS)


if __name__ == "__main__":
    main()
