"""fig_spatial_stats.py – Sound-speed difference matrices (mean & σ).

Generates thesis figures:
  3. mean_stats_over_depth.png   – Mean ΔC matrix (mu^(C)) (time × comp_time)
  4. std_stats_over_depth.png    – σ(ΔC) matrix
  5. window_mean_stats_over_time.png – Windowed diagonal mean view
  6. window_std_stats_over_time.png  – Windowed diagonal σ view

and the JGR-paper composite (2026-07-03 merge of paper Figures 2-4):
  constructions_composite.png – full matrices (top row) with the 2005-2010
  windowed-diagonal strips as zoom-callout insets below them; no in-canvas
  panel letters (single-canvas labelling rule, 2026-07-05).

Data: combined_sound_speed_1994_2021.zarr (CMEMS reanalysis)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import xarray as xr
except ImportError:
    print("xarray + zarr required")
    sys.exit(1)

from fig_style import (
    fs,
    COLORS,
    JASA_DOUBLE_COL,
    apply_style,
    save_fig,
    save_subfigures,
    FIGURE_DIR,
    new_figure,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# CORRECTED-STORE OVERRIDE (2026-06-25, T/S-swap correction): ATL3_ZARR_PATH
# repoints the reference store at the corrected sound-speed zarr (Mackenzie on
# in-situ T). The pairwise sigma_dc construction is ~2.6x larger on the
# corrected field, so the colour-bar limits widen when reading it (below).
import os
ZARR_PATH = Path(os.environ.get(
    "ATL3_ZARR_PATH",
    "sound_speed_1994_2021.zarr",
))
_CORRECTED = "CORRECTED" in str(ZARR_PATH)
# DEPOSIT: ATL3_REF_CELL_NPZ points at the shipped extract of the reference
# cell (products/input/single_cell_profiles_11W_0N.npz: daily mean profile of
# the 11-10W / 0-1N cell, 0-1000 m). It stands in for the 58 GB store, which
# is not distributed; the selection below is then the identity.
_REF_CELL_NPZ = Path(os.environ["ATL3_REF_CELL_NPZ"]) if "ATL3_REF_CELL_NPZ" in os.environ else None
if _REF_CELL_NPZ is not None:
    _CORRECTED = True


def _store_available() -> bool:
    return (_REF_CELL_NPZ is not None and _REF_CELL_NPZ.exists()) or ZARR_PATH.exists()


def _open_store() -> "xr.Dataset":
    """The corrected zarr store, or the shipped reference-cell extract wrapped
    as an equivalent single-cell Dataset (same variable, dims and selection)."""
    if _REF_CELL_NPZ is not None and _REF_CELL_NPZ.exists():
        z = np.load(_REF_CELL_NPZ)
        da = xr.DataArray(
            z["sound_speed"][:, :, None, None].astype("float32"),
            dims=("time", "depth", "latitude", "longitude"),
            coords={"time": z["time"], "depth": z["depth"],
                    "latitude": [0.5], "longitude": [-10.5]},
            name="sound_speed").chunk({"time": 512})   # dask-backed, as the zarr store is:
        # the 9497 x 9497 x 35 pairwise difference below is evaluated chunkwise
        print(f"  reference cell from {_REF_CELL_NPZ.name}")
        return da.to_dataset()
    return xr.open_zarr(str(ZARR_PATH), consolidated=False)

# Grid cell for the reference profile (matches figures.py line 254)
REF_LON = slice(-11.0, -10.0)
REF_LAT = slice(0.0, 1.0)
DEPTH_LIMIT = 1000  # m
TIME_RANGE = ("1994-01-01", "2020-01-01")

# Windowed diagonal parameters
WINDOW_YEARS = ("2005-01-01", "2010-01-01")
WINDOW_HALF = 30  # days either side (total window = 61)
DIAGONAL_DAYS = 28  # dashed-line boundary


def _load_ref_and_diff(ds: xr.Dataset):
    """Load reference cell, compute time × comp_time diff matrices."""
    ref = ds.sel(
        longitude=REF_LON,
        latitude=REF_LAT,
        time=slice(*TIME_RANGE),
        depth=slice(0, DEPTH_LIMIT),
    ).mean(dim=("latitude", "longitude"))

    comparison = ref.rename({"time": "comp_time"})
    ref_exp = ref.expand_dims(comp_time=comparison.comp_time)
    # Sign follows main.tex Eq. (2): comparison day t2 MINUS reference day t1.
    # (Was ref_exp - comparison, i.e. t1 - t2, before the 21 Jul 2026
    # notation pass.)
    diff = comparison - ref_exp

    # Depthwise MEAN, mu^(C) (21 Jul 2026): the paper's displayed bulk-shift
    # statistic is the mean of Eq. (3), not the median it used to plot. The
    # median profile difference is retired from the paper entirely.
    mean_over_depth = diff.mean(dim="depth")
    std_over_depth = diff.std(dim="depth")
    return mean_over_depth, std_over_depth


# ---------------------------------------------------------------------------
# Consistent colorbar ranges across all figures. The corrected store carries
# ~2.6x larger sound-speed differences than the swapped store, so the limits
# widen for it (pairwise mean Δc spans ±7.9 m/s at the 1st/99th percentile,
# σ_Δc has median ~3.4 and 95th percentile ~6 m/s for this reference cell).
# The ±6 clip is retained from the median-display era: it clips less of the
# mean (±7.9 at p1/p99) than it did of the median (±11), so the displayed
# dynamic range is if anything better served.
# ---------------------------------------------------------------------------
if _CORRECTED:
    MEAN_VMIN, MEAN_VMAX = -6, 6       # m/s – symmetric for bwr
    STD_VMIN, STD_VMAX = 0, 6          # m/s – σ is non-negative
else:
    MEAN_VMIN, MEAN_VMAX = -2, 2       # m/s – swapped store
    STD_VMIN, STD_VMAX = 0, 2


# ---------------------------------------------------------------------------
# Figure 3 & 4: Full time × time matrices
# ---------------------------------------------------------------------------
def fig_full_matrices() -> None:
    apply_style()
    if not _store_available():
        print(f"⚠  Zarr not found: {ZARR_PATH}")
        return

    ds = _open_store()
    mean_od, std_od = _load_ref_and_diff(ds)

    t0 = mean_od["comp_time"][0].values
    t1 = mean_od["comp_time"][-1].values

    def _mark_window(ax, color):
        """Draw the t1=t2 diagonal and the +-28-day aggregation window."""
        ax.plot([t0, t1], [t0, t1], color=color, lw=0.7, ls="-", alpha=0.7)
        off = np.timedelta64(DIAGONAL_DAYS, "D")
        for s in (+1, -1):
            ax.plot([t0, t1], [t0 + s * off, t1 + s * off],
                    color=color, lw=0.7, ls="--", alpha=0.9)
        ax.set_xlim(t0, t1)
        ax.set_ylim(t0, t1)

    # --- Median ΔC ---
    fig, ax = new_figure(width=JASA_DOUBLE_COL, height=JASA_DOUBLE_COL * 0.85)
    im = ax.imshow(
        mean_od["sound_speed"],
        aspect="auto",
        extent=[t0, t1, t0, t1],
        cmap="bwr",
        vmin=MEAN_VMIN, vmax=MEAN_VMAX,
        origin="lower",
    )
    _mark_window(ax, "black")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\mu^{(C)}\,(t_1,t_2)$ (m$\,$s$^{-1}$)")
    ax.set_xlabel("Reference day $t_1$")
    ax.set_ylabel("Comparison day $t_2$")
    fig.tight_layout()
    save_fig(fig, "mean_stats_over_depth")
    plt.close(fig)

    # --- σ(ΔC) ---
    fig2, ax2 = new_figure(width=JASA_DOUBLE_COL, height=JASA_DOUBLE_COL * 0.85)
    im2 = ax2.imshow(
        std_od["sound_speed"],
        aspect="auto",
        extent=[t0, t1, t0, t1],
        cmap="inferno",
        vmin=STD_VMIN, vmax=STD_VMAX,
        origin="lower",
    )
    _mark_window(ax2, "white")
    cbar2 = fig2.colorbar(im2, ax=ax2)
    cbar2.set_label(r"$\sigma^{(C)}\,(t_1,t_2)$ (m$\,$s$^{-1}$)")
    ax2.set_xlabel("Reference day $t_1$")
    ax2.set_ylabel("Comparison day $t_2$")
    fig2.tight_layout()
    save_fig(fig2, "std_stats_over_depth")
    plt.close(fig2)


# ---------------------------------------------------------------------------
# Figure 5 & 6: Windowed diagonal views
# ---------------------------------------------------------------------------
def _windowed_diagonal(matrix: np.ndarray, half: int) -> np.ndarray:
    """Extract rolling ±half-day diagonal band from a square matrix."""
    N = matrix.shape[0]
    window = 2 * half + 1
    results = np.full((N, window), np.nan)
    for i in range(N):
        left = max(0, i - half)
        right = min(N, i + half + 1)
        start_col = half - (i - left)
        end_col = start_col + (right - left)
        results[i, start_col:end_col] = matrix[i, left:right]
    return results


def fig_windowed_diagonal() -> None:
    apply_style()
    if not _store_available():
        print(f"⚠  Zarr not found: {ZARR_PATH}")
        return

    ds = _open_store()
    mean_od, std_od = _load_ref_and_diff(ds)

    # Crop to window years
    median_w = mean_od.sel(comp_time=slice(*WINDOW_YEARS), time=slice(*WINDOW_YEARS))
    std_w = std_od.sel(comp_time=slice(*WINDOW_YEARS), time=slice(*WINDOW_YEARS))

    half = WINDOW_HALF
    t0 = median_w["comp_time"][0].values
    t1 = median_w["comp_time"][-1].values

    # --- Median windowed ---
    med_vals = median_w["sound_speed"].compute().values
    med_diag = _windowed_diagonal(med_vals, half)

    fig, ax = new_figure(width=JASA_DOUBLE_COL, height=3.5)
    im = ax.imshow(
        np.ma.masked_invalid(med_diag.T),
        aspect="auto",
        extent=[t0, t1, -half, half],
        cmap="bwr",
        vmin=MEAN_VMIN, vmax=MEAN_VMAX,
        interpolation="none",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\mu^{(C)}\,(t_1,t_2)$ (m$\,$s$^{-1}$)")
    ax.set_xlabel("Date")
    ax.set_ylabel(r"$\Delta t$ (days)")
    ax.axhline(DIAGONAL_DAYS, color="black", ls="--", lw=0.8)
    ax.axhline(-DIAGONAL_DAYS, color="black", ls="--", lw=0.8)
    for yr in range(2005, 2010):
        ax.axvline(np.datetime64(f"{yr}-01-01"), color="grey", ls=":", lw=0.8)
    fig.tight_layout()
    save_fig(fig, "window_mean_stats_over_time")
    plt.close(fig)

    # --- σ windowed ---
    std_vals = std_w["sound_speed"].compute().values
    std_diag = _windowed_diagonal(std_vals, half)

    fig2, ax2 = new_figure(width=JASA_DOUBLE_COL, height=3.5)
    im2 = ax2.imshow(
        np.ma.masked_invalid(std_diag.T),
        aspect="auto",
        extent=[t0, t1, -half, half],
        cmap="inferno",
        vmin=STD_VMIN, vmax=STD_VMAX,
        interpolation="none",
    )
    cbar2 = fig2.colorbar(im2, ax=ax2)
    cbar2.set_label(r"$\sigma^{(C)}\,(t_1,t_2)$ (m$\,$s$^{-1}$)")
    ax2.set_xlabel("Date")
    ax2.set_ylabel(r"$\Delta t$ (days)")
    ax2.axhline(DIAGONAL_DAYS, color="white", ls="--", lw=0.8)
    ax2.axhline(-DIAGONAL_DAYS, color="white", ls="--", lw=0.8)
    for yr in range(2005, 2010):
        ax2.axvline(np.datetime64(f"{yr}-01-01"), color="grey", ls=":", lw=0.8)
    fig2.tight_layout()
    save_fig(fig2, "window_std_stats_over_time")
    plt.close(fig2)


# ---------------------------------------------------------------------------
# Paper Figure 2 (JGR): zoom-callout composite of the four construction views
# ---------------------------------------------------------------------------
def fig_constructions_composite() -> None:
    """One-canvas composite replacing paper Figures 2, 3, and 4.

    Top row: the full pairwise single-location matrices, median ΔC (bwr,
    left) and σ(ΔC) (inferno, right), square and side by side, each with
    the t1=t2 diagonal and the ±28-day band lines of the single-panel
    figures.  Bottom row: the 2005-2010 stretch of that band rotated into
    reference-day × Δt strips, one under each matrix.  A lens outline
    marks the 2005-2010 span of the band on each matrix and grey connector
    lines run from its ends to the top corners of the strip below: the
    band, rotated, is the strip.  One horizontal colourbar per column
    serves both panels of the column (identical scales by construction).
    The cross-panel connectors make separate subcaption panels impossible,
    and single-canvas figures carry no in-canvas letters (E. Clark review,
    5 Jul 2026), so the caption identifies panels by position.
    """
    apply_style()
    if not _store_available():
        print(f"⚠  Zarr not found: {ZARR_PATH}")
        return

    import matplotlib.dates as mdates
    from matplotlib.patches import ConnectionPatch, Polygon

    ds = _open_store()
    mean_od, std_od = _load_ref_and_diff(ds)
    med_full = mean_od["sound_speed"].compute()
    std_full = std_od["sound_speed"].compute()

    t0 = med_full["comp_time"][0].values
    t1 = med_full["comp_time"][-1].values

    # Windowed strips: same construction as fig_windowed_diagonal (crop the
    # square matrix to 2005-2010, then extract the ±30-day diagonal band).
    half = WINDOW_HALF
    med_w = med_full.sel(comp_time=slice(*WINDOW_YEARS), time=slice(*WINDOW_YEARS))
    std_w = std_full.sel(comp_time=slice(*WINDOW_YEARS), time=slice(*WINDOW_YEARS))
    w0 = med_w["comp_time"][0].values
    w1 = med_w["comp_time"][-1].values
    med_diag = _windowed_diagonal(med_w.values, half)
    std_diag = _windowed_diagonal(std_w.values, half)

    # --- canvas geometry (inches): two aligned columns, matrices square ---
    W_FIG = 6.0   # the two tight-cropped halves then sum to ~6.5 in, the preprint text width they are included at (5 Sep 2026)
    LM, RM, GAP = 0.46, 0.06, 0.34          # left / right margin, column gap
    W_AX = (W_FIG - LM - RM - GAP) / 2.0    # panel width (both rows)
    H_MAT, H_STRIP, H_CB = W_AX, 1.00, 0.09
    TOP, GAP_V, XTL, CB_PAD, BOT = 0.06, 0.55, 0.55, 0.16, 0.50   # XTL/BOT widened for 13 pt 'Date' + colourbar labels; strip/gap trimmed so the float fits (5 Sep 2026)
    H_FIG = TOP + H_MAT + GAP_V + H_STRIP + XTL + CB_PAD + H_CB + BOT

    def rect(x, y, w, h):
        return [x / W_FIG, y / H_FIG, w / W_FIG, h / H_FIG]

    y_cb = BOT
    y_strip = y_cb + H_CB + CB_PAD + XTL
    y_mat = y_strip + H_STRIP + GAP_V
    x_a, x_b = LM, LM + W_AX + GAP

    # Fonts sized for ~1:1 printing at the AGU text width (the single-panel
    # figures print at 0.58\textwidth and shrink their 11 pt fonts to ~5 pt).
    with plt.rc_context({
        "font.size": fs(9), "axes.labelsize": fs(9),
        "xtick.labelsize": fs(8), "ytick.labelsize": fs(8),
    }):
        fig = plt.figure(figsize=(W_FIG, H_FIG))
        ax_a = fig.add_axes(rect(x_a, y_mat, W_AX, H_MAT))
        ax_b = fig.add_axes(rect(x_b, y_mat, W_AX, H_MAT))
        ax_c = fig.add_axes(rect(x_a, y_strip, W_AX, H_STRIP))
        ax_d = fig.add_axes(rect(x_b, y_strip, W_AX, H_STRIP))
        cax_a = fig.add_axes(rect(x_a, y_cb, W_AX, H_CB))
        cax_b = fig.add_axes(rect(x_b, y_cb, W_AX, H_CB))

        z0f = mdates.date2num(np.datetime64(WINDOW_YEARS[0]))
        z1f = mdates.date2num(np.datetime64(WINDOW_YEARS[1]))
        LENS_HALF = 150.0  # days: visual half-width of the callout lens
        #   (the extracted band is ±30 days; drawn wider so the lens is
        #    legible on a 26-year axis — its 2005/2010 endpoints are exact)

        panels = (
            (ax_a, ax_c, cax_a, med_full.values, med_diag, "bwr",
             MEAN_VMIN, MEAN_VMAX, "black",
             r"$\mu^{(C)}\,(t_1,t_2)$ (m$\,$s$^{-1}$)",
             np.arange(-6, 7, 2)),
            (ax_b, ax_d, cax_b, std_full.values, std_diag, "inferno",
             STD_VMIN, STD_VMAX, "white",
             r"$\sigma^{(C)}\,(t_1,t_2)$ (m$\,$s$^{-1}$)",
             np.arange(0, 7, 1)),
        )
        for ax_m, ax_s, cax, mat, diag, cmap, vmin, vmax, lc, clabel, cticks in panels:
            # --- matrix (top) ----------------------------------------
            im = ax_m.imshow(mat, aspect="auto", extent=[t0, t1, t0, t1],
                             cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
            ax_m.plot([t0, t1], [t0, t1], color=lc, lw=0.6, ls="-", alpha=0.7)
            off = np.timedelta64(DIAGONAL_DAYS, "D")
            for s in (+1, -1):
                ax_m.plot([t0, t1], [t0 + s * off, t1 + s * off],
                          color=lc, lw=0.6, ls="--", alpha=0.9)
            ax_m.set_xlim(t0, t1)
            ax_m.set_ylim(t0, t1)
            ax_m.set_xlabel("Reference day $t_1$")

            # 2005-2010 stretch of the band: the callout lens
            lens = Polygon(
                [(z0f + LENS_HALF, z0f - LENS_HALF),
                 (z1f + LENS_HALF, z1f - LENS_HALF),
                 (z1f - LENS_HALF, z1f + LENS_HALF),
                 (z0f - LENS_HALF, z0f + LENS_HALF)],
                closed=True, facecolor="none", edgecolor=lc, lw=0.8, zorder=5)
            ax_m.add_patch(lens)

            # --- windowed-diagonal strip (bottom) ---------------------
            ax_s.imshow(np.ma.masked_invalid(diag.T), aspect="auto",
                        extent=[w0, w1, -half, half], cmap=cmap,
                        vmin=vmin, vmax=vmax, interpolation="none")
            ax_s.axhline(DIAGONAL_DAYS, color=lc, ls="--", lw=0.7)
            ax_s.axhline(-DIAGONAL_DAYS, color=lc, ls="--", lw=0.7)
            for yr in range(2005, 2010):
                ax_s.axvline(np.datetime64(f"{yr}-01-01"),
                             color="grey", ls=":", lw=0.7)
            ax_s.set_xlabel("Date")

            # one colourbar per column (matrix and strip share the scale)
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.set_label(clabel)
            cb.set_ticks(cticks)

            # connectors: lens ends -> strip top corners (zoom callout).
            # Transform objects, not "data"/"axes fraction" strings: the
            # string path runs float date numbers back through the axis
            # date converter, which mangles them (mpl 3.10).
            for x_src, x_frac in ((z0f, 0.0), (z1f, 1.0)):
                fig.add_artist(ConnectionPatch(
                    xyA=(x_src + LENS_HALF, x_src - LENS_HALF),
                    coordsA=ax_m.transData,
                    xyB=(x_frac, 1.0), coordsB=ax_s.transAxes,
                    color="0.45", lw=0.7, alpha=0.9, zorder=1))

        ax_a.set_ylabel("Comparison day $t_2$")
        ax_b.tick_params(labelleft=False)
        ax_c.set_ylabel(r"$\Delta t$ (days)")
        ax_d.tick_params(labelleft=False)

        # No in-canvas panel letters (E. Clark review, 5 Jul 2026):
        # single-canvas figures carry no (a)-(d) badges; the caption refers
        # to the panels by position and colour scale instead.

        save_fig(fig, "constructions_composite")
        # SUBFIGURE SPLIT: the same canvas cut
        # vertically down the middle of the column gap, so (a) is the mean
        # column and (b) the profile shape column, each keeping its matrix,
        # its strip, the zoom connectors between them and its colourbar. The
        # cut keeps the full height, so the two halves still share the y axes
        # -- the paper must include them at the printed width ratio.
        fig.canvas.draw()
        x_split = 0.5 * (ax_a.get_position().x1 + ax_b.get_position().x0) \
            * fig.get_figwidth()
        save_subfigures(fig, "constructions_composite", x_split=x_split)
        plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fig_full_matrices()
    fig_windowed_diagonal()
    fig_constructions_composite()
    print("Done – spatial stats figures generated.")
