"""Consolidated 200 Hz field figure — dB-ANOMALY version (paper metric change).

dB companion to fig_regime_field_consolidated.py (kept unchanged): the paper
has switched from the percentage deviation (tl - ref)/ref * 100 to the
propagation-loss anomaly

    Delta L(r, z) = PL_sample(r, z) - PL_ref(r, z)   [dB],

so panels (b)/(c) here show the per-cell MEDIAN Delta L over each regime's
Run-10 slices (compute_regime_median_field_db.py). Panel (a), the neutral
reference PL field in dB, is unchanged.

Three stacked panels, shared range axis, FULL water column 0-4000 m:
  (a) neutral-median REFERENCE field PL_ref(r,z) in dB — the SI reference
      gallery's 200 Hz panel exactly: CMAPS["tl"] on the shared 50-130 dB
      scale with the white source star at 763 m; own colourbar.
  (b) cold-regime median Delta L (dB)
  (c) warm-regime median Delta L (dB)
Panels (b)/(c) share ONE symmetric dB colour scale (RdBu_r, centred 0,
FIXED at +/-12 dB: the near-surface cold band sits around -10 to -12 dB, so
a fixed +/-12 dB scale shows it without saturating — only 0.3% of cold cells
exceed it (colourbar arrows flag the clip); the data-driven 99th-percentile
scale of the percent figure would be +/-3.5 dB here and would crush the band).

The (a)/(b)/(c) panel labels are placed BELOW each panel, as centred captions.

INPUTS (Run-10, 3.75 m common grid):
  <ATL3_FIELD_DIR>/reference_grids/ref_sd763_f200.npz   (333,1066) PL dB + axes
  <ATL3_FIELD_DIR>/regime_median_field_db_f200.npz      cold/warm (333,1066) dB

ATL3_FIELD_DIR defaults to this repo's own figure_scripts/output/atlantic; the
Run-10 rebuilt artefacts live in the STAGING worktree's output, so reproduce
with:

  ATL3_FIELD_DIR=~/Documents/university/writing/thesis-revised-staging/figure_scripts/output/atlantic \
      MPLBACKEND=Agg .../venvs/marlin3_env/bin/python fig_regime_field_consolidated_db.py

A loud shape/step guard rejects any pre-Run-10 (18.75 m, 213-depth) npz rather
than silently drawing the figure from the superseded grid.

Writes regime_field_consolidated_f200_db.pdf (+ .png) into OUTPUT_ATLANTIC
(the _db suffix keeps the published percent output intact; the paper repo copy
is renamed to the canonical regime_field_consolidated_f200.pdf by the caller,
not here; this script touches no .tex).
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from _style import (fs, CMAPS, CONSTANTS, OUTPUT_ATLANTIC, save_panel, pdf_to_png,
                    style_axes, paper_style)

paper_style("full")
# JASA full-width figure (17 Jul 2026): displays at ~6.3 in (reprint
# figure*) so the canvas is designed to crop to that width
# (6.3 + 0.83 in tight-bbox margin; height scaled to keep the
# previously displayed panel aspect). Fonts then render true.
ZFULL = 4000.0   # full water column (identical flat seabed at 4000 m)
F = 200
SD_M = 763.0     # source depth (m); white star, as in the SI gallery

# Fixed symmetric colour limits for the (b)/(c) Delta L panels (dB); see header.
# Tightened to +/-4 dB so the interior convergence-zone
# banding (+/-1-3 dB) is visible; the near-surface cold band (~-10 dB)
# saturates deliberately (colourbar arrows + caption state the clip).
DL_VMAX_DB = 4.0

# Run-10 artefact dir (defaults to this repo's output; see header for the
# staging-dir invocation that reproduces the published figure).
FIELD_DIR = Path(os.environ.get("ATL3_FIELD_DIR", str(OUTPUT_ATLANTIC)))

ref = np.load(FIELD_DIR / "reference_grids" / f"ref_sd763_f{F}.npz")
# Per-cell MEDIAN regime dB-anomaly fields (same aggregation as the neutral-
# median reference). compute_regime_median_field_db.py.
fld = np.load(FIELD_DIR / f"regime_median_field_db_f{F}.npz")

# axes (range km on x, depth m on y); arrays are (nr, nz) -> transpose for pcolormesh
z = np.asarray(ref["depths"], float)            # (1066,)
r = np.asarray(ref["ranges"], float) / 1e3      # km, (333,)
pl_ref = np.asarray(ref["tl_grid"], float)      # (nr, nz) dB
cold = np.asarray(fld["cold"], float)           # (nr, nz) dB anomaly
warm = np.asarray(fld["warm"], float)
n_cold = int(fld["n_cold"]); n_warm = int(fld["n_warm"])

# Run-10 guard: the published figure is drawn from the 3.75 m common grid
# (333 x 1066). Fail loudly on the superseded 18.75 m (213-depth) products.
_dz = float(np.median(np.diff(z)))
for name, g in (("reference", pl_ref), ("regime field cold", cold),
                ("regime field warm", warm)):
    if g.shape != (333, 1066) or abs(_dz - 3.75) > 1e-6:
        raise SystemExit(
            f"{name} grid is {g.shape} with dz={_dz:g} m — not the Run-10 "
            f"333 x 1066 / 3.75 m product. Point ATL3_FIELD_DIR at the "
            f"Run-10 output (see module header); refusing to draw the "
            f"figure from a superseded grid.")

zc = z                                           # full column, no crop
plc = pl_ref.T                                   # (nz, nr)
cc = cold.T
wc = warm.T

# shared symmetric dB scale for (b)/(c), fixed at +/-DL_VMAX_DB (see header)
pnorm = TwoSlopeNorm(vcenter=0.0, vmin=-DL_VMAX_DB, vmax=DL_VMAX_DB)

# labels go BELOW each panel; extra hspace so a panel's caption clears the
# x-axis / next panel, and extra bottom margin for panel (c)'s caption.
# Plain-word panel labels.
LABEL_TXT = {
    "a": f"(a) Neutral reference at {F} Hz",
    "b": f"(b) Niña (cold), n = {n_cold}",
    "c": f"(c) Niño (warm), n = {n_warm}",
}
# y position (axes fraction, below the axes) for the centred caption.
LBL_Y = -0.30
# panel (c) also carries the shared x-axis label, so its caption sits lower.
LBL_Y_BOTTOM = -0.62

# ATL3_FIG8_FIGSIZE="w,h" (inches) overrides the JASA canvas; the Ocean Science
# two-column paper sets this figure across the full 6.97 in text width.
FIGSIZE = tuple(float(v) for v in os.environ.get("ATL3_FIG8_FIGSIZE", "7.13,7.28").split(","))
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE, sharex=True,
                         gridspec_kw={"hspace": 0.60, "bottom": 0.16, "top": 0.99})

def caption(ax, key, y=LBL_Y):
    # 8.5 pt (2026-07-05, E. Clark review: 10 pt read too big against the
    # ~7 pt axis furniture).
    ax.text(0.5, y, LABEL_TXT[key], transform=ax.transAxes,
            ha="center", va="top", fontsize=fs(8.5))

# (a) reference PL in dB -- the SI reference gallery's 200 Hz panel exactly
# (fig_ref_all_freqs): same colormap, same shared 50-130 dB colour scale,
# same white source star at 763 m, full column. UNCHANGED by the metric switch.
ax = axes[0]
imref = ax.pcolormesh(r, zc, plc, cmap=CMAPS["tl"],
                      vmin=CONSTANTS["pl_full_vmin_db"],
                      vmax=CONSTANTS["pl_full_vmax_db"],
                      shading="auto", rasterized=True)
ax.plot([0], [SD_M], marker="*", ms=9, color="white", mec="black", mew=0.6,
        zorder=10, clip_on=False)
ax.set_ylim(ZFULL, 0)
ax.set_yticks([0, 1000, 2000, 3000, 4000])
ax.set_yticklabels(["0", "1", "2", "3", "4"])
style_axes(ax, xlabel="", ylabel="Depth (km)")
caption(ax, "a")
fig.colorbar(imref, ax=ax, label="$\\mathrm{PL}_{\\mathrm{ref}}$ (dB)", pad=0.012, shrink=0.9)

# (b) cold median Delta L
ax = axes[1]
imc = ax.pcolormesh(r, zc, cc, cmap="RdBu_r", norm=pnorm, shading="auto", rasterized=True)
ax.set_ylim(ZFULL, 0)
ax.set_yticks([0, 1000, 2000, 3000, 4000])
ax.set_yticklabels(["0", "1", "2", "3", "4"])
style_axes(ax, xlabel="", ylabel="Depth (km)")
caption(ax, "b")

# (c) warm median Delta L -- shares the (b)/(c) colourbar
ax = axes[2]
imw = ax.pcolormesh(r, zc, wc, cmap="RdBu_r", norm=pnorm, shading="auto", rasterized=True)
ax.set_ylim(ZFULL, 0)
ax.set_yticks([0, 1000, 2000, 3000, 4000])
ax.set_yticklabels(["0", "1", "2", "3", "4"])
ax.set_xlim(0, float(r.max()))
style_axes(ax, xlabel="Range (km)", ylabel="Depth (km)")
caption(ax, "c", y=LBL_Y_BOTTOM)

# one colourbar PER panel for (b) and (c) (E. Clark, 5 Sep 2026: "don't
# spread the colorbar over b and c, just put one on each"); same fixed
# +/-DL_VMAX_DB scale on both, arrows flag the cells beyond it
for im_, ax_ in ((imc, axes[1]), (imw, axes[2])):
    fig.colorbar(im_, ax=ax_,
                 label="Mean $\\Delta \\mathrm{PL}$ (dB)",  # mean anomaly; symbol = the paper's \dL (TL->PL rename)
                 pad=0.012, shrink=0.9, extend="both")

out = OUTPUT_ATLANTIC / f"regime_field_consolidated_f{F}_db.pdf"
save_panel(fig, out)
pdf_to_png(out)
print(f"saved {out}")
print(f"  panels: ref PL data [{np.nanmin(plc):.0f},{np.nanmax(plc):.0f}] dB on the "
      f"shared {CONSTANTS['pl_full_vmin_db']:.0f}-{CONSTANTS['pl_full_vmax_db']:.0f} dB "
      f"gallery scale; median Delta L cold [{np.nanmin(cc):+.2f},{np.nanmax(cc):+.2f}] dB, "
      f"warm [{np.nanmin(wc):+.2f},{np.nanmax(wc):+.2f}] dB on the fixed "
      f"+/-{DL_VMAX_DB:.0f} dB scale; full column 0-{ZFULL:.0f} m; labels BELOW panels")
