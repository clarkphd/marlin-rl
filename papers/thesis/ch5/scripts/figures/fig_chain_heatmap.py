"""fig_chain_heatmap.py - chain correlation heatmaps (paper fig:chain_bridge).

The main-text chain-bridge figure becomes a
correlation heatmap - replacing the four-panel scatter grid.
fig_chain_bridge.py remains the generator of the full seven-interval
SCATTER grid in the SI (fig:chain_bridge_full), now the only raw-data view.

The figure is TWO panels sharing one diverging scale -
  (a) DEPTH-MATCHED middle link: r(monthly sigma_dc of EACH interval's own band ->
      that interval's monthly-mean sigma_delta), one disjoint corrected band
      CSV per row (0to25m ... plain 1000to4000m; monthly_true month means,
      the fig_lag_alignment convention). The former 0-200 m-input matrix
      (all rows against the aggregation-peak band) remains valid as the
      MEDIATION view - it is no longer drawn, but the 0-200 m series stays
      in the pairing table as the sigma_dc column and anchors panel (b).
  (b) r(monthly ATL3 -> the same monthly-mean sigma_delta), the end-to-end
      correlation, computed from the same 201-month pairing table (the ATL3
      column month_sigma_delta() already joins). UNCHANGED by the 3 Jul
      revision. Expected and verified: negative throughout, weaker at the
      surface than the matched middle link (composition of
      r(ATL3, sigma_dc 0-200 m) = -0.367 over the sampled months).

Encoding (both panels):
  * diverging colormap (Crameri vik) centred on r = 0, +/-0.75 range;
  * every cell annotated with its r;
  * ONE significance encoding (all regime figures): filled dot p < 0.05,
    open dot 0.05 <= p < 0.1, none p >= 0.1 (direct Pearson p, n = 201);
    drawn black-on-a-white-disc in the cell corner so filled/open stays
    unambiguous on dark cells. No legend (the caption carries the key).

Output: TWO title-less panel PDFs instead of one
combined figure, so the paper can label the panels BELOW with
\\subcaptionbox (the convention of every multi-panel figure):
  chain_heatmap_matched.pdf   panel (a), interval labels, NO colourbar;
  chain_heatmap_endtoend.pdf  panel (b), carries the shared +/-0.75 colourbar.
Geometry contract with atl3_propagation_results.tex: (a) is included at
0.53\\textwidth and (b) at 0.46\\textwidth, and each canvas is DESIGNED at
exactly that physical width (2.915 in / 2.530 in), so LaTeX applies no
scaling (fonts render at true size) and the two heatmap axes - AX_W x AX_H
inches in BOTH files - print with identical cell sizes. Panel (a)'s extra
side room holds the depth-interval labels (measured 1.10 in), panel (b)'s
the shared colourbar (measured 0.59 in incl. its labels); the split is that
measurement, not taste. The _save guard fails loudly if any artist leaves
its canvas (savefig.bbox 'standard' would otherwise clip it silently) - it
already caught one such clip: the combined published figure had silently
lost its "Pearson r" colourbar label off the canvas edge; the label is
restored here.

Data: fig_chain_bridge.month_sigma_delta() (loader reuse) - the Run-10
labelled parquet aggregated to per-(month, interval, frequency) sigma_delta,
joined with the matched per-band monthly sigma_dc (sigma_dc_band), the
0-200 m mediation series, AND the monthly ATL3 index. The input-side
reproduction guard (R = -0.334 at 0-200 m, full record), the 201-month
ensemble guard, the cell-for-cell reproduction of the regenerated (matched)
chain_bridge_correlations.csv, the full verified matched matrix
(fcb.MATCHED_ANCHORS, 2 dp, with its three non-filled significance cells -
the paper quotes +0.55 at 0-25 m/200 Hz, +0.72 at 500 Hz, +0.82 peak at
400-1000 m), and the panel-(b) sanity anchors (r(ATL3, sigma_dc 0-200 m) =
-0.367 over the 201 sampled months; 0-25 m end-to-end r all negative and
smaller in magnitude than the matched middle link) are all asserted before
anything is drawn.

Production invocation (2026-07-02 figure redesign; same env as
fig_chain_bridge.py - the defaults fail loudly on stale/legacy data):

  ATL3_CSV_DIR=~/Documents/university/writing/thesis-revised/figure_scripts/pipeline/data_corrected \
  ATL3_LABELLED_PARQUET=~/Documents/university/writing/thesis-revised-staging/figure_scripts/output/atlantic/pctdiff_interval_stats_labelled.parquet \
  MPLBACKEND=Agg .../venvs/marlin3_env/bin/python fig_chain_heatmap.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

import matplotlib.pyplot as plt

from _style import fs, CMAPS, OUTPUT_ATLANTIC, paper_style, pdf_to_png
import fig_chain_bridge as fcb
from fig_lag_alignment import LEGACY_DIR, load_atl3_monthly, monthly_true

# LaTeX-matched typography at the final full text width (5.50 in)
W = paper_style("full")
plt.rcParams["savefig.bbox"] = "standard"     # exact canvas, no tight crop

INTERVALS = fcb.INTERVALS
FREQS = fcb.FREQS
IV_LABEL = {iv: iv.replace("-", "–") + " m" for iv in INTERVALS}
VMAX = 0.75
# Panel geometry (inches) — the LaTeX contract of the module header. The
# heatmap axes are identical in both files; only the side margins differ.
# Measured side-room needs (renderer bboxes): interval labels + ylabel
# 1.10 in (panel a, left); colourbar + ticks + rotated label 0.59 in beyond
# the mesh (panel b, right). AX_W is what remains of the round 0.53/0.46
# \textwidth splits after those measurements.
AX_W, AX_H = 1.70, 2.32        # heatmap axes, both panels
H_IN = 2.80                    # canvas height, both panels
BOT_IN = 0.40                  # bottom margin (x tick labels + axis label)
W_A_IN = 0.53 * W              # 2.915 in = 0.53\textwidth  (panel a)
W_B_IN = 0.46 * W              # 2.530 in = 0.46\textwidth  (panel b)
CB_GAP_IN, CB_W_IN = 0.07, 0.10   # colourbar gap/width (as published)
# r(ATL3, sigma_dc 0-200 m) over the 201 SAMPLED months (the balanced
# ensemble subsample; the full-record R is -0.334 over 325 months).
SAMPLED_INPUT_R = -0.367


def load_month():
    """The chain pairing + every reproduction guard of fig_chain_bridge.

    Returns one row per (interval, freq) with the two chain correlations:
    r_a/p_a for sigma_dc(band) -> sigma_delta(band) (the depth-matched middle
    link; must reproduce the regenerated chain_bridge_correlations.csv AND
    the verified matched anchors) and r_b/p_b for ATL3 -> sigma_delta (the
    end-to-end link, computed fresh here).
    """
    atl3 = load_atl3_monthly()
    daily = pd.read_csv(LEGACY_DIR / fcb.SIGMA_BAND_CSV)
    daily["day"] = pd.to_datetime(daily["day"])
    sig = monthly_true(daily.set_index("day")["std"].sort_index())
    common = sig.index.intersection(atl3.index)
    r0 = sps.pearsonr(atl3.loc[common].values, sig.loc[common].values)[0]
    assert round(r0, 3) == fcb.PUBLISHED_LAG0, (r0, fcb.PUBLISHED_LAG0)

    mon = fcb.month_sigma_delta()
    uniq = mon.drop_duplicates(["year", "month"])
    n_months = uniq.shape[0]
    assert n_months == 201, (
        f"labelled parquet carries {n_months} months, expected 201 — point "
        f"ATL3_LABELLED_PARQUET at the Run-10 product (see module header)")

    # input side over the SAMPLED months (panel-b sanity anchor; the 0-200 m
    # mediation series, not a panel-a input)
    r_in, p_in = sps.pearsonr(uniq.atl3.values, uniq.sigma_dc.values)
    assert round(r_in, 3) == SAMPLED_INPUT_R, (r_in, SAMPLED_INPUT_R)

    # per-(interval, frequency) Pearson r/p for BOTH links; panel (a) must
    # reproduce the regenerated (matched) CSV cell-for-cell AND the verified
    # matched anchors to 2 dp with the three non-filled significance cells
    csv = pd.read_csv(OUTPUT_ATLANTIC / "chain_bridge_correlations.csv")
    rows = []
    for iv in INTERVALS:
        for k, f in enumerate(FREQS):
            d = mon[(mon.interval == iv) & (mon.freq == f)]
            r_a, p_a = sps.pearsonr(d.sigma_dc_band.values,
                                    d.sigma_delta.values)
            ref = csv[(csv.interval == iv) & (csv.freq == f)].iloc[0]
            assert abs(r_a - ref.r) < 1e-9, (iv, f, r_a, ref.r)
            assert round(r_a, 2) == fcb.MATCHED_ANCHORS[iv][k], \
                (iv, f, r_a, fcb.MATCHED_ANCHORS[iv][k])
            if (iv, f) in fcb.MATCHED_NS:
                assert p_a >= 0.1, (iv, f, p_a)
            elif (iv, f) in fcb.MATCHED_OPEN:
                assert 0.05 <= p_a < 0.1, (iv, f, p_a)
            else:
                assert p_a < 0.05, (iv, f, p_a)
            r_b, p_b = sps.pearsonr(d.atl3.values, d.sigma_delta.values)
            rows.append(dict(interval=iv, freq=f,
                             r_a=r_a, p_a=p_a, r_b=r_b, p_b=p_b))
    rp = pd.DataFrame(rows)
    # the paper's quoted matched headline values
    star = rp[(rp.interval == "0-25") & (rp.freq == 200)].iloc[0]
    assert abs(star.r_a - 0.55) < 0.005, star.r_a     # +0.55 (0-25 m, 200 Hz)
    hi = rp[(rp.interval == "0-25") & (rp.freq == 500)].iloc[0]
    assert abs(hi.r_a - 0.72) < 0.005, hi.r_a         # +0.72 (0-25 m, 500 Hz)
    peak = rp[rp.interval == "400-1000"].r_a.max()
    assert abs(peak - 0.82) < 0.005, peak             # +0.82 peak (400-1000 m)
    # end-to-end sanity: 0-25 m all negative, all weaker than the matched
    # middle link at 0-25 m / 200 Hz
    surf_b = rp[rp.interval == "0-25"].r_b
    assert (surf_b < 0).all(), surf_b.values
    assert (surf_b.abs() < abs(star.r_a)).all(), surf_b.values
    print("source verified: input guard R = %+.3f (full record), "
          "r(ATL3, sigma_dc) = %+.3f over %d sampled months, "
          "matched r_a(0-25 m, 200 Hz) = %+.3f, 500 Hz = %+.3f, "
          "400-1000 m peak = %+.3f, r_b(0-25 m, 200 Hz) = %+.3f"
          % (r0, r_in, n_months, star.r_a, hi.r_a, peak, star.r_b))
    return rp


def _grid(rp, col_r, col_p):
    M = np.array([[rp[(rp.interval == iv) & (rp.freq == f)][col_r].iloc[0]
                   for f in FREQS] for iv in INTERVALS])
    P = np.array([[rp[(rp.interval == iv) & (rp.freq == f)][col_p].iloc[0]
                   for f in FREQS] for iv in INTERVALS])
    return M, P


def _cell_text(v, unsigned, sig=None):
    """Cell annotation: two decimals (the chain figure's house format) or, with
    sig=N, N significant figures (E. Clark, 5 Sep 2026, Fig 9(e)/(f): '10.24'
    overran its cell; 3 s.f. gives '10.2' and keeps every cell to 5 chars)."""
    if sig is None:
        return f"{abs(v):.2f}" if unsigned else f"{v:+.2f}"
    # sig significant figures, but never more than two decimals (so 0.05
    # stays '0.05', not '0.0500') and trailing zeros kept ('6.30', not '6.3').
    mag = int(np.floor(np.log10(abs(v)))) if v != 0 and np.isfinite(v) else 0
    dec = 2 if v == 0 else min(2, max(0, sig - 1 - mag))   # an exact zero reads 0.00, like its neighbours
    return f"{abs(v):.{dec}f}" if unsigned else f"{v:+.{dec}f}"


def _panel(ax, M, P, ylabels, vmax=VMAX, unsigned=False, sequential=None, sig=None):
    """The house 7x6 cell/dot renderer (also imported by
    fig_regime_summary_heatmaps.py, which passes its own symmetric vmax;
    default keeps this figure's shared +/-0.75 scale). sequential="Reds" or
    "Blues" draws |M| on a single-hue 0..vmax scale — used when every value
    in a panel shares one sign, where a diverging scale leaves near-zero
    cells ambiguous (M. Donnelly review, 18 Jul 2026)."""
    if sequential:
        pc = ax.pcolormesh(np.arange(len(FREQS) + 1),
                           np.arange(len(INTERVALS) + 1),
                           np.abs(M), cmap=sequential, vmin=0, vmax=vmax,
                           edgecolors="white", lw=1.2)
    else:
        pc = ax.pcolormesh(np.arange(len(FREQS) + 1),
                           np.arange(len(INTERVALS) + 1),
                           M, cmap=CMAPS["div"], vmin=-vmax, vmax=vmax,
                           edgecolors="white", lw=1.2)
    for i in range(len(INTERVALS)):
        for j in range(len(FREQS)):
            dark = abs(M[i, j]) > 0.45 * vmax
            cell_txt = _cell_text(M[i, j], unsigned, sig)
            ax.text(j + 0.5, i + 0.5, cell_txt, ha="center",
                    va="center", fontsize=fs(7.0),
                    color="white" if dark else "black")
            # white disc behind the dot so it stays unambiguous on dark
            # cells. TWO classes (the
            # marginal 0.05<=p<0.1 tier is abolished): a black dot marks
            # p<0.05, nothing otherwise.
            if np.isfinite(P[i, j]) and P[i, j] < 0.05:
                ax.plot([j + 0.85], [i + 0.21], marker="o", ls="", ms=5.2,
                        mfc="white", mec="none", zorder=5)
                ax.plot([j + 0.85], [i + 0.21], marker="o", ls="", ms=2.9,
                        mfc="black", mec="black", mew=0.9, zorder=6)
    ax.set_xticks(np.arange(len(FREQS)) + 0.5)
    ax.set_xticklabels([str(f) for f in FREQS])
    ax.set_yticks(np.arange(len(INTERVALS)) + 0.5)
    ax.set_yticklabels([IV_LABEL[iv] for iv in INTERVALS] if ylabels
                       else [""] * len(INTERVALS))
    ax.invert_yaxis()                     # shallow at the top
    ax.set_xlabel("Frequency (Hz)")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return pc


def _print_table(name, M, P):
    print(f"\n{name}, * p<0.05, o 0.05<=p<0.1:")
    for i, iv in enumerate(INTERVALS):
        cells = []
        for j in range(len(FREQS)):
            flag = "*" if P[i, j] < 0.05 else ("o" if P[i, j] < 0.1 else " ")
            cells.append(f"{M[i, j]:+.2f}{flag}")
        print(f"  {iv:>9}: " + "  ".join(cells))


def _save(fig, name):
    """Save one panel PDF at its exact designed canvas (no tight crop).

    savefig.bbox is 'standard', so anything outside the canvas would be
    clipped SILENTLY - guard that every artist fits inside it instead.
    """
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    assert (tb.x0 > -0.005 and tb.y0 > -0.005
            and tb.x1 < w + 0.005 and tb.y1 < h + 0.005), \
        (name, tuple(tb.extents), (w, h))
    out = OUTPUT_ATLANTIC / name
    fig.savefig(out, dpi=450)
    plt.close(fig)
    pdf_to_png(out)
    print(f"saved {out}")


def main():
    rp = load_month()
    Ma, Pa = _grid(rp, "r_a", "p_a")
    Mb, Pb = _grid(rp, "r_b", "p_b")

    # panel (a): depth-matched middle link - interval labels, no colourbar;
    # LaTeX supplies the "(a)"/"(b)" sub-captions BELOW the panels.
    fig_a = plt.figure(figsize=(W_A_IN, H_IN))
    ax_a = fig_a.add_axes([(W_A_IN - AX_W - 0.03) / W_A_IN, BOT_IN / H_IN,
                           AX_W / W_A_IN, AX_H / H_IN])
    _panel(ax_a, Ma, Pa, ylabels=True)
    ax_a.set_ylabel("Depth interval")
    _save(fig_a, "chain_heatmap_matched.pdf")

    # panel (b): end-to-end link - carries the shared +/-0.75 colourbar
    fig_b = plt.figure(figsize=(W_B_IN, H_IN))
    ax_b = fig_b.add_axes([0.04 / W_B_IN, BOT_IN / H_IN,
                           AX_W / W_B_IN, AX_H / H_IN])
    pc = _panel(ax_b, Mb, Pb, ylabels=False)
    cax = fig_b.add_axes([(0.04 + AX_W + CB_GAP_IN) / W_B_IN, BOT_IN / H_IN,
                          CB_W_IN / W_B_IN, AX_H / H_IN])
    cb = fig_b.colorbar(pc, cax=cax)
    cb.set_label(r"Pearson $r$")
    cb.outline.set_linewidth(0.6)
    _save(fig_b, "chain_heatmap_endtoend.pdf")

    _print_table("(a) Pearson r (sigma_dc(band) -> sigma_delta(band), "
                 "depth-matched)", Ma, Pa)
    _print_table("(b) Pearson r (ATL3 -> sigma_delta), end-to-end", Mb, Pb)


if __name__ == "__main__":
    main()
