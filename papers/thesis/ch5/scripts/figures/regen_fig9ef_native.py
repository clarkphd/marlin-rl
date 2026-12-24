"""regen_fig9ef_native.py — redraw the paper's Fig 9(e)/(f) from the
no-decimation K-ladder, with the 500 Hz column left blank.

Rendering is the published code: this imports fig_regime_summary_heatmaps_db
and reuses its panel geometry, colour scales, annotation fitting and canvas
guard, so the regenerated PDFs drop into the same figure block unchanged. Only
the DATA is swapped, and the module's verify() is skipped because its guards
assert the previous product's anchors (0-25 m/200 Hz = 8.65 dB, 25-50 m/500 Hz
= 11.15 dB), which this analysis legitimately moves.

DATA. native_kladder blocks: all 325 months (49 cold, 216 neutral, 60 warm),
N up to 50, statistics on each frequency's own model grid with no decimation,
referenced to the cellwise MEAN over the 10,800 neutral slices
(mean_dB_natmean / std_dB_natmean).

500 Hz is not yet run on this design, so its column is NaN: pcolormesh leaves
the cells blank and the "nan" annotations are stripped, rather than carrying
the previous common-grid values into a panel whose other columns have changed.

Usage:  python regen_fig9ef_native.py [--freqs 10 20 50 100 200] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

STAGING = Path(__file__).resolve().parent
LIVE = STAGING                                   # DEPOSIT: renderer modules alongside
_REPO = STAGING.parents[1]
FIGS = Path(os.environ.get("ATL3_DB_FIG_DIR", str(_REPO / "output" / "figures")))
BLOCKS = Path(os.environ.get("ATL3_NATIVE_BLOCKS",
                             str(_REPO / "products" / "acoustic" / "native_kladder")))

os.environ.setdefault("ATL3_DB_FIG_DIR", str(FIGS))
sys.path.insert(0, str(LIVE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from _style import fs                                 # noqa: E402
import fig_regime_summary_heatmaps_db as hm           # noqa: E402
import fig_chain_heatmap as fch                       # noqa: E402

PANELS = ["regime_heatmap_bias_sep.pdf", "regime_heatmap_spread_diff.pdf"]


def load_blocks(freqs):
    got = {}
    for p in BLOCKS.glob("f*_k*.parquet"):
        m = re.match(r"f(\d+)_k(\d+)\.parquet$", p.name)
        if m:
            got.setdefault(int(m.group(1)), {})[int(m.group(2))] = p
    frames, kmax = [], {}
    for f in freqs:
        byk = got.get(f, {})
        k = 0
        while k in byk:
            k += 1
        kmax[f] = k
        frames += [pd.read_parquet(byk[i]) for i in range(k)]
    if not frames:
        raise SystemExit("no native blocks found")
    return pd.concat(frames, ignore_index=True), kmax


def grids(df, have_freqs, mean_col, std_col):
    """Separations on hm.FREQS, NaN in any frequency not yet run."""
    mon = (df.groupby(["year", "month", "regime", "freq", "interval"], observed=True)
             [[mean_col, std_col]].mean().reset_index())
    sh = (len(hm.INTERVALS), len(hm.FREQS))
    B, S = np.full(sh, np.nan), np.full(sh, np.nan)
    PB, PS = np.full(sh, np.nan), np.full(sh, np.nan)

    def cell(fr, f, iv, rg, c):
        return fr[(fr.freq == f) & (fr.interval == iv) & (fr.regime == rg)][c].dropna().values

    for i, iv in enumerate(hm.INTERVALS):
        for j, f in enumerate(hm.FREQS):
            if f not in have_freqs:
                continue
            w, c = cell(df, f, iv, "Nino", mean_col), cell(df, f, iv, "Nina", mean_col)
            ws, cs = cell(df, f, iv, "Nino", std_col), cell(df, f, iv, "Nina", std_col)
            if not (len(w) and len(c)):
                continue
            B[i, j] = w.mean() - c.mean()
            S[i, j] = ws.mean() - cs.mean()
            mw, mc = cell(mon, f, iv, "Nino", mean_col), cell(mon, f, iv, "Nina", mean_col)
            sw, sc = cell(mon, f, iv, "Nino", std_col), cell(mon, f, iv, "Nina", std_col)
            PB[i, j] = sps.mannwhitneyu(mc, mw, alternative="two-sided")[1]
            PS[i, j] = sps.mannwhitneyu(sc, sw, alternative="two-sided")[1]
    return B, S, PB, PS


def blank_nan_cells(ax, M):
    """pcolormesh already leaves NaN cells unpainted; drop their 'nan' labels."""
    for t in list(ax.texts):
        s = t.get_text()
        if s.lower().startswith("nan") or s.lower() in {"+nan", "-nan"}:
            t.set_text("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freqs", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    df, kmax = load_blocks(a.freqs)
    print(f"native blocks: N per frequency {kmax}")
    print(f"months: {df.drop_duplicates(['year','month']).shape[0]} "
          f"({df.drop_duplicates(['year','month']).groupby('regime').size().to_dict()})")
    print(f"figure frequencies: {hm.FREQS}; blank: "
          f"{[f for f in hm.FREQS if f not in a.freqs]}")

    B, S, PB, PS = grids(df, set(a.freqs), "mean_dB_natmean", "std_dB_natmean")
    Bd, Sd = hm._disp(B), hm._disp(S)
    print(f"bias  max |.| = {np.nanmax(np.abs(B)):.2f} dB (scale {hm.VMAX_BIAS})")
    print(f"spread max |.| = {np.nanmax(np.abs(S)):.2f} dB (scale {hm.VMAX_SPREAD})")
    assert np.nanmax(np.abs(B)) < hm.VMAX_BIAS and np.nanmax(np.abs(S)) < hm.VMAX_SPREAD, \
        "values exceed the published colour scales — rescale before redrawing"

    if a.dry_run:
        fch._print_table("(e) bias separation (dB), NEW", Bd, PB)
        fch._print_table("(f) spread difference (dB), NEW", Sd, PS)
        print("\ndry run — nothing written")
        return

    # keep the previous panels recoverable
    bak = FIGS / "_prev_common_grid"
    bak.mkdir(parents=True, exist_ok=True)
    for n in PANELS:
        if (FIGS / n).exists() and not (bak / n).exists():
            shutil.copy2(FIGS / n, bak / n)
    print(f"previous panels backed up to {bak}")

    # ---- panels (e) and (f): 12 pt geometry (E. Clark, 5 Sep 2026: figure
    # text >= prose size). Cells 0.367 x 0.36 in so a 12 pt '10.2' fits;
    # colourbars HORIZONTAL under each mesh (side bars no longer fit the
    # 3.30 + 2.30 in row); interval labels drop the unit, which moves to the
    # axis label. Canvas widths are the fig_reduced_effect_panels.tex widths.
    W_E = 3.49                               # panel (e) canvas width (fig_reduced_effect_panels.tex)
    LAB, RM, TOP = 1.20, 0.13, 0.08          # in: label column, right margin, top
    AXW = W_E - LAB - RM                     # mesh width 2.16 in -> 0.36 in cells (2 s.f. labels; 12 pt '100' '200' clear of each other)
    CELL_H = 0.27                            # 0.36 -> 0.27: the composite must fit the reprint page
    AXH = CELL_H * len(hm.INTERVALS)         # 2.52 in
    BOT = 0.46                               # x tick labels + "Frequency (Hz)"
    CB_GAP, CB_H, CB_BOT = 0.08, 0.11, 0.49  # colourbar gap, bar height, ticks + "dB" below
    H = TOP + AXH + BOT + CB_GAP + CB_H + CB_BOT
    W_F = RM + AXW + RM                      # panel (f) canvas: mesh + margins (2.30 in)
    y_ax = (CB_BOT + CB_H + CB_GAP + BOT) / H
    y_cb = CB_BOT / H
    ylabels_plain = [iv.replace("-", "\u2013") for iv in hm.INTERVALS]

    def draw(name, M, P, vmax, ticks, ylabels):
        W = W_E if ylabels else W_F
        left = LAB if ylabels else RM
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([left / W, y_ax, AXW / W, AXH / H])
        pc = fch._panel(ax, M, P, ylabels=ylabels, vmax=vmax, unsigned=True, sig=2)
        blank_nan_cells(ax, M)
        if ylabels:
            ax.set_yticklabels(ylabels_plain)
            ax.set_ylabel("Depth interval (m)")
        ax.tick_params(axis="both", labelsize=fs(9.0))
        ax.set_xlabel("Frequency (Hz)", fontsize=fs(10.0))
        cax = fig.add_axes([left / W, y_cb, AXW / W, CB_H / H])
        cb = fig.colorbar(pc, cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.tick_params(labelsize=fs(7.5))
        cb.set_label("dB", fontsize=fs(8.5))
        cb.outline.set_linewidth(0.6)
        hm._save(fig, name)

    draw(PANELS[0], Bd, PB, hm.VMAX_BIAS, [-12, -6, 0, 6, 12], True)
    draw(PANELS[1], Sd, PS, hm.VMAX_SPREAD, [-2, -1, 0, 1, 2], False)
    print(f"panel canvases: (e) {W_E:.2f} x {H:.2f} in, (f) {W_F:.2f} x {H:.2f} in "
          f"-> fig_reduced_effect_panels.tex widths")

    fch._print_table("(e) warm-cold bias separation, NATIVE grid, mean reference "
                     "(dB), raw month-level MW p", Bd, PB)
    fch._print_table("(f) warm-cold spread difference, NATIVE grid, mean reference "
                     "(dB), raw month-level MW p", Sd, PS)


if __name__ == "__main__":
    main()
