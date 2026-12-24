"""fig_atl3_analysis.py – ATL3 correlation and time-series figures.

Generates thesis figures:
  7.   sound_speed_diff_stats_animation_frame.png – 2×4 spatial snapshot (4 lon slices)
  8.   atl3_temporal_heatmap.png – 2-panel (median + σ) with ATL3 overlay
  9.   atl3regression.png – Scatter of monthly σ(ΔC) vs ATL3 coloured by year (0–1000 m)
  10.  depth_0-25m_regression_colored.png – Per-depth regression (0–25 m)
  11.  depth_50-100m_regression_colored.png – Per-depth regression (50–100 m)
  12.  correlation_lag_analysis_all_years.png – Lag-correlation for multiple depth ranges
  12b. lag_extended_pm12.png – ±12-month variant of 12 (same palette/symbology;
       legend above the axes; supersedes the legacy standalone generator)
  13.  atl3_domain_comparison_0to1000m.png – Full vs ATL3-restricted domain comparison

Data sources:
  - Pre-computed .npz results (0-50m, 50-100m) for time-series heatmaps
  - CSV-based spatial diff stats for ALL depth windows (0-25, 25-50, 50-100,
    100-200, 200-400 m) – used for regression and lag-correlation figures
  - atl3index.txt for the ATL3 climate index
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from scipy import stats as sp_stats

from fig_style import (
    fs,
    COLORS,
    JASA_DOUBLE_COL,
    JASA_SINGLE_COL,
    apply_style,
    save_fig,
    save_subfigures,
    new_figure,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# CORRECTED-STORE OVERRIDE (2026-06-25, T/S-swap correction): ATL3_CSV_DIR
# repoints the sigma_dc spatial-diff CSV directory at the corrected-store
# pipeline output (thesis-revised/figure_scripts/pipeline/data_corrected). The
# corrected CSVs carry the same daily/true-date convention as the legacy set;
# only the sigma_dc magnitudes (and hence the lag-0 correlations) move.
LEGACY_DIR = Path(
    os.environ.get(
        "ATL3_CSV_DIR",
        str(Path(__file__).resolve().parents[2] / "products" / "input"),   # DEPOSIT default
    )
)
_CORRECTED = True   # DEPOSIT: products/input holds the corrected, box-restricted CSVs
_BOX3 = True
ATL3_FILE = LEGACY_DIR / "atl3index.txt"

# Pre-computed NPZ results (only 0-50 exists)
# Abs data is used for correlations; raw (signed) only for the visual heatmap.
EXTERNAL_DATA = Path("data")
NPZ_DEPTH_CONFIGS = {
    "0-50": {
        "npz_globs": [
            "atl_*_abs_allfrom_*_depth_0to50_*_results.npz",
            "atl_*_allfrom_*_depth_1000_*_results.npz",        # legacy
        ],
        "npz_globs_raw": [
            "atl_*_raw_allfrom_*_depth_0to50_*_results.npz",
        ],
        "label": "0–50 m",
    },    "50-100": {
        "npz_globs": [
            "atl_*_abs_allfrom_*_depth_50to100_*_results.npz",
        ],
        "npz_globs_raw": [],
        "label": "50\u2013100 m",
    },}

NUM_DAYS = 9806  # length of the raw windowed npz: 1994-01-30 .. 2020-12-04
# Start date of the WINDOWED (±28-day) per-day zarr stats only: the first day
# with a full window is 1994-01-29/30. Applies to the NPZ heatmap data below —
# NOT to the no-window CSVs, which start 1994-01-01 (see note at CSV configs).
START_DATE = "1994-01-30"

# ---------------------------------------------------------------------------
# CSV-based depth window configs — the authoritative data for regressions
# and lag-correlation. The CSVs carry their own native `day` column starting
# 1994-01-01 (with 26 duplicated 1-January rows inherited from the combined
# zarr); _load_csv_monthly reads those dates directly. A previous comment here
# claimed the CSVs start 1994-01-30 — that was the windowed-analysis start
# date and is wrong for these files; re-stamping the CSVs from it translated
# the legacy lag-correlation figure by +1 month
# (test_latex/FIG6_LAG_INVESTIGATION.md, sections 3a and 8).
# ---------------------------------------------------------------------------
CSV_START_DATE = "1994-01-30"  # legacy constant, UNUSED — kept for history

# Depth windows. The physically-resolved, mutually-disjoint bands
# (0-25 ... 1000-4000 m) are the primary set; the pooled 0-1000 m column is
# retained for continuity but DE-EMPHASISED (an ordinary line, no longer the
# bold "primary result"): the depth-resolved structure is the headline, not
# the full-column aggregate.
# 400-1000 m and 1000-4000 m bands added so the lag/regression analysis spans
# the full water column the propagation model uses (the corrected store reaches
# 5728 m; sigma_dc is small and stable below 1000 m).
CSV_DEPTH_WINDOWS = {
    "0-25m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_0to25m_coarsen_10x20.csv",
        "label": "0–25 m",
        "color": "#D7191C",   # red – shallowest
    },
    "25-50m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_25to50m_coarsen_10x20.csv",
        "label": "25–50 m",
        "color": "#F18F01",   # orange
    },
    "50-100m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_50to100m_coarsen_10x20.csv",
        "label": "50–100 m",
        "color": "#3FA34D",   # green
    },
    "100-200m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_100to200m_coarsen_10x20.csv",
        "label": "100–200 m",
        "color": "#2CA58D",   # teal
    },
    "200-400m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_200to400m_coarsen_10x20.csv",
        "label": "200–400 m",
        "color": "#2E86AB",   # blue
    },
    "400-1000m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_400to1000m_coarsen_10x20.csv",
        "label": "400–1000 m",
        "color": "#5E4FA2",   # purple – deeper
    },
    "1000-4000m": {
        "csv": LEGACY_DIR / "spatial_diff_stats_1000to4000m_coarsen_10x20.csv",
        "label": "1000–4000 m",
        "color": "#9B59B6",   # light purple – deepest, abyssal
    },
    "0-1000m": {
        # "(pooled)" dropped from the label:
        # the whole column is named by its depth range like every other series.
        "csv": LEGACY_DIR / "spatial_diff_stats_0to1000m_coarsen_10x20.csv",
        "label": "0–1000 m",
        "color": "#9E9E9E",   # grey – de-emphasised whole-column series
    },
}

# ---------------------------------------------------------------------------
# Consistent axes for ALL regression scatter plots (reviewer §2.3)
# These match the legacy script: xlim=(-1,1), ylim=(0,1.5)
# ---------------------------------------------------------------------------
ATL3_XLIM = (-1.0, 1.0)
# CORRECTED-STORE OVERRIDE (2026-06-25): the corrected sound speed makes
# sigma_dc ~2.6x larger, so the y-ranges set for the swapped data clip the
# corrected scatter; widen them when reading the corrected CSVs.
SIGMA_YLIM = (0.0, 4.0) if _CORRECTED else (0.0, 1.5)
SIGMA_YLIM_1000 = (0.0, 6.0) if _CORRECTED else (0.0, 3.0)  # 0-1000m, corrected values ~2-5

# ATL3-restricted CSV (lat ±3°) for comparison analysis
CSV_ATL3_RESTRICTED = {
    "0-1000m_atl3": {
        "csv": LEGACY_DIR / "spatial_diff_stats_0to1000m_atl3_coarsen_10x20.csv",
        "label": "0–1000 m (ATL3 ±3°)",
        "color": "#9B2335",  # dark red
    },
}


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def _load_atl3() -> tuple[np.ndarray, np.ndarray]:
    """Load ATL3 index → (datetime64 array, float array)."""
    df = pd.read_csv(ATL3_FILE, sep=r"\s+")
    df["date"] = pd.to_datetime(df[["Year", "Month"]].assign(DAY=1))
    return df["date"].values.astype("datetime64[ns]"), df["ATL3"].values


def _load_atl3_monthly() -> pd.Series:
    """Return ATL3 as a monthly pd.Series, index = month timestamp."""
    dates, vals = _load_atl3()
    s = pd.Series(vals, index=pd.to_datetime(dates))
    s.index = s.index.to_period("M").to_timestamp()
    return s


def _load_npz(depth_key: str, *, prefer_raw: bool = False) -> dict | None:
    """Load a pre-computed npz.

    prefer_raw=True  → try raw (signed) globs first  (for visual heatmap)
    prefer_raw=False → try abs globs first            (for correlations)
    """
    cfg = NPZ_DEPTH_CONFIGS.get(depth_key)
    if cfg is None:
        return None
    if prefer_raw:
        glob_lists = [cfg.get("npz_globs_raw", []), cfg["npz_globs"]]
    else:
        glob_lists = [cfg["npz_globs"]]
    for globs in glob_lists:
        for pattern in globs:
            for base in [EXTERNAL_DATA, LEGACY_DIR]:
                matches = sorted(base.glob(pattern))
                if matches:
                    data = np.load(str(matches[-1]))
                    variant = "raw" if "_raw_" in matches[-1].name else "abs"
                    print(f"  Loaded ({variant}): {matches[-1].name}")
                    return dict(data)
    print(f"  ⚠  No npz found for {depth_key} — skipping")
    return None


def _load_csv_monthly(depth_key: str) -> pd.Series | None:
    """Load CSV depth-window data, resample to monthly σ(Δc)."""
    cfg = CSV_DEPTH_WINDOWS.get(depth_key)
    if cfg is None:
        return None
    csv_path = cfg["csv"]
    if not csv_path.exists():
        print(f"  ⚠  CSV not found for {depth_key}: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    df["day"] = pd.to_datetime(df["day"])
    daily = df.set_index("day")["std"]
    monthly = daily.resample("ME").mean()
    monthly.index = monthly.index.to_period("M").to_timestamp()
    return monthly


def _monthly_regression_csv(
    depth_key: str,
    atl3_monthly: pd.Series,
):
    """Align CSV monthly σ with ATL3, run linear regression.

    Returns (x, y, years, slope, intercept, r, p) or None.
    """
    monthly = _load_csv_monthly(depth_key)
    if monthly is None:
        return None

    common = monthly.index.intersection(atl3_monthly.index)
    x = atl3_monthly.loc[common].values
    y = monthly.loc[common].values

    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    years = common[mask].year

    slope, intercept, r, p, se = sp_stats.linregress(x, y)
    return x, y, years, slope, intercept, r, p


# ---------------------------------------------------------------------------
# Helper: for NPZ-based monthly regression (used only for main 0-50 scatter)
# ---------------------------------------------------------------------------
def _monthly_regression_npz(
    single_std: np.ndarray,
    atl3_monthly: pd.Series,
    start_date: str = START_DATE,
    num_days: int | None = None,
):
    """Resample daily σ from NPZ to monthly, align with ATL3."""
    nd = num_days or len(single_std)
    daily = pd.Series(
        single_std[:nd],
        index=pd.date_range(start_date, periods=nd, freq="D"),
    )
    monthly = daily.resample("ME").mean()
    monthly.index = monthly.index.to_period("M").to_timestamp()

    common = monthly.index.intersection(atl3_monthly.index)
    x = atl3_monthly.loc[common].values
    y = monthly.loc[common].values

    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    years = common[mask].year

    slope, intercept, r, p, se = sp_stats.linregress(x, y)
    return x, y, years, slope, intercept, r, p


# ---------------------------------------------------------------------------
# Figure 7/8: Stacked panels – median/σ time series with ATL3 overlay
# ---------------------------------------------------------------------------
def fig_time_series_with_atl3() -> None:
    apply_style()
    corrected = os.environ.get("ATL3_FIG4_NPZ")
    if corrected:
        # CORRECTED-CONSTRUCTION PRODUCT (E. Clark, 20 Jul 2026 — the Fig 4
        # provenance fix): the plotted npz is now the CAPTION'S statistic —
        # 0-1000 m, the 120 ATL3-box one-degree boxes, all 7,140 spatial
        # pairs at offsets ±28 days — built by pipeline/fig4_window_product.py
        # and gated so the Δt=0 row equals the production daily series
        # (modulo the generator's documented self-pair factor and float32
        # identity noise ≤0.03 m/s). This replaces the legacy 0-50 m
        # full-domain product the published figure plotted. The extended npz
        # spans 1994-2026; the paper figure keeps only centres whose ±28-day
        # windows lie fully inside the paper record (Jan 1994 - Jan 2021),
        # i.e. 1994-01-29 .. 2020-12-04 — no extension-era data enters.
        z = np.load(corrected)
        cal = z["dates"].astype("datetime64[D]")
        n_rec = int(np.searchsorted(cal, np.datetime64("2021-01-01"), "right"))
        i0, i1 = 28, n_rec - 1 - 28
        data = {"results_median": z["top"].T[i0:i1 + 1],
                "results_std": z["bot"].T[i0:i1 + 1]}
        start_date = str(cal[i0])
        assert (str(cal[i0]), str(cal[i1])) == ("1994-01-29", "2020-12-04"), (
            f"unexpected corrected-product span {cal[i0]}..{cal[i1]}"
        )
        # Display scales for the 0-1000 m statistic (P98 of |median|, ~P99.5
        # of σ on the paper window; the legacy 0-50 m scales ±2 / 0-2 do not
        # fit the full-column values).
        med_vmax, std_vmax = 2.5, 5.0
        print(f"  Loaded CORRECTED window product: {corrected}")
    else:
        data = _load_npz("0-50", prefer_raw=True)
        if data is None:
            print("  ⚠  No 0-50m data for time-series figure — skipping")
            return
        # VERIFIED SPAN (2026-07-05): the windowed per-day npz product is
        # exactly 9806 days from 1994-01-30, ending 2020-12-04 — the last day
        # whose ±28-day window fits inside the daily record ending 2021-01-01.
        # Regenerated by generate_raw_npz.py and validated bit-identical
        # against the legacy npz over the full 1994–2019 overlap.
        n_chk = int(data["results_median"].shape[0])
        assert n_chk == NUM_DAYS, (
            f"windowed npz length {n_chk} != NUM_DAYS {NUM_DAYS}; update the "
            "constant and re-check tick/caption span before use"
        )
        start_date = START_DATE
        med_vmax, std_vmax = 2.0, 2.0

    atl3_dates, atl3_vals = _load_atl3()
    n_days = int(data["results_median"].shape[0])
    time_axis = np.datetime64(start_date) + np.arange(n_days).astype("timedelta64[D]")
    print(f"    strips span {time_axis[0]} .. {time_axis[-1]} ({n_days} days)")

    # Use GridSpec with dedicated colorbar columns to prevent overlap.
    # 3-column layout: heatmap | σ-colorbar | ATL3-axis-spacer
    import matplotlib.gridspec as gridspec
    import matplotlib.patheffects as mpe

    # The two strips share the date axis (E. Clark review, 5 Jul 2026):
    # ax1 is created with sharex=ax0, the top strip drops its tick labels
    # (labelbottom=False below) and the reduced hspace closes the gap the
    # top strip's labels used to occupy — the bottom strip alone carries
    # the date ticks and "Date" label.
    fig = plt.figure(figsize=(JASA_DOUBLE_COL, 4))
    gs = gridspec.GridSpec(
        2, 3, width_ratios=[1, 0.025, 0.06], hspace=0.08, wspace=0.05,
        left=0.08, right=0.86, top=0.95, bottom=0.10,
    )
    ax0 = fig.add_subplot(gs[0, 0])
    cax0 = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    cax1 = fig.add_subplot(gs[1, 1])
    # Third column is empty spacer for the twin y-axis label
    for r in range(2):
        fig.add_subplot(gs[r, 2]).set_visible(False)

    # --- Median panel ---
    n_comp = data["results_median"].shape[1]
    mid = n_comp // 2
    med_vals = data["results_median"]

    # Detect if data is signed (raw) or absolute
    is_signed = med_vals.min() < 0
    if is_signed:
        im0 = ax0.imshow(
            med_vals.T, cmap="bwr", vmin=-med_vmax, vmax=med_vmax, aspect="auto",
            extent=[0, n_days, -mid, mid],
        )
        cbar_label_0 = r"$\overline{\mu}^{(C)}$ (m$\,$s$^{-1}$)"
    else:
        im0 = ax0.imshow(
            med_vals.T, cmap="inferno", vmin=0, vmax=3, aspect="auto",
            extent=[0, n_days, -mid, mid],
        )
        cbar_label_0 = r"Median $|\Delta c|$ (m$\,$s$^{-1}$)"

    # Ticks: exact 1-January dates every 3 years, 1994-01 … 2021-01. The
    # x-limits span the full daily record (1994-01-01 .. 2021-01-01) whose
    # ±28-day windows the strips draw on; the strips themselves span the
    # window CENTRES (1994-01-30 .. 2020-12-04), so hairline (<0.3 %)
    # margins remain inside either spine. Positions and labels are set once
    # on the bottom strip (they propagate to the top strip through the
    # shared axis); the top strip keeps its tick marks but shows no labels.
    record_first = np.datetime64("1994-01-01")  # daily record start
    record_last = time_axis[-1] + np.timedelta64(28, "D")  # = 2021-01-01
    x_min_day = int((record_first - np.datetime64(start_date)).astype(int))
    x_max_day = int((record_last - np.datetime64(start_date)).astype(int))
    tick_dates = pd.date_range(str(record_first), str(record_last),
                               freq="3YS-JAN")
    tick_pos = (tick_dates - pd.Timestamp(start_date)).days.values
    tick_labels = list(tick_dates.strftime("%Y"))   # year only (5 Sep 2026): "%Y-%m" labels collided at 13 pt
    ax0.tick_params(labelbottom=False)
    fig.colorbar(im0, cax=cax0, label=cbar_label_0)
    ax0.set_ylabel(r"$\Delta t$ (days)")

    # --- σ panel ---
    std_vals = data["results_std"]
    im1 = ax1.imshow(
        std_vals.T, cmap="inferno", vmin=0, vmax=std_vmax, aspect="auto",
        extent=[0, n_days, -mid, mid],
    )
    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels(tick_labels, fontsize=fs(7))
    # Axis spans the daily record so the 1994-01 and 2021-01 end ticks sit
    # exactly on the spines (shared x → applies to both strips).
    ax1.set_xlim(x_min_day, x_max_day)
    fig.colorbar(im1, cax=cax1, label=r"$\overline{\sigma}^{(C)}$ (m$\,$s$^{-1}$)")
    ax1.set_ylabel(r"$\Delta t$ (days)")
    ax1.set_xlabel("Date")

    # ATL3 overlay on σ panel – draw on separate twin so it gets its own y-axis
    ax_twin = ax1.twinx()
    # Zero line and ±0.4 °C event thresholds on the ATL3 axis (E. Clark
    # line-by-line review, 2026-07-05): black solid zero, red dashed at the
    # +0.4 °C warm (Niño) threshold, blue dashed at the −0.4 °C cold (Niña)
    # threshold. Drawn before (so beneath) the ATL3 line; self-evident on
    # the axis, so the caption does not describe them.
    ax_twin.axhline(0.0, color="black", lw=0.8, ls="-", zorder=2)
    ax_twin.axhline(0.4, color="red", lw=0.8, ls="--", zorder=2)
    ax_twin.axhline(-0.4, color="blue", lw=0.8, ls="--", zorder=2)
    # Threshold-value labels at the right end of the dashed lines (E. Clark
    # review, 5 Jul 2026): "+0.4" hugs the red line from above, "−0.4" the
    # blue line from below, in the line colours at the axis edge — the °C
    # unit is on the twin-axis label. Anchored at the right spine (the gap
    # to the σ colorbar is too narrow for outside placement); a white halo
    # keeps the small text legible over the inferno strip.
    _thr_halo = [mpe.withStroke(linewidth=1.6, foreground="white", alpha=0.9)]
    for _thr, _col in ((0.4, "red"), (-0.4, "blue")):
        ax_twin.annotate(
            f"{_thr:+.1f}".replace("-", "−"),
            xy=(1.0, _thr), xycoords=ax_twin.get_yaxis_transform(),
            xytext=(-3, 2 if _thr > 0 else -2), textcoords="offset points",
            ha="right", va="bottom" if _thr > 0 else "top",
            fontsize=fs(6), color=_col, zorder=4, path_effects=_thr_halo,
        )
    atl3_day_idx = (pd.to_datetime(atl3_dates) - pd.Timestamp(start_date)).days
    # Overlay spans the full-record axis limits (monthly index points exist
    # for every month of the record), not just the strip centres.
    mask_valid = (atl3_day_idx >= x_min_day) & (atl3_day_idx <= x_max_day)
    # White line with a thin black outline so it reads on the bright
    # (yellow) parts of the inferno strip AND as a legend swatch on white;
    # the legend additionally gets a light-grey patch (a plain white swatch
    # on the default white legend face is invisible — visual review S5).
    ax_twin.plot(
        atl3_day_idx[mask_valid], atl3_vals[mask_valid],
        color="white", lw=1.0,
        path_effects=[mpe.withStroke(linewidth=2.2, foreground="black",
                                     alpha=0.85)],
        label=r"ATL3 Index ($^\circ$C)",
    )
    ax_twin.set_ylabel(r"ATL3 Index ($^\circ$C)", fontsize=fs(8))
    ax_twin.legend(loc="lower right", fontsize=fs(7), facecolor="#BDBDBD",   # lower right (E. Clark, 6 Sep 2026)
                   edgecolor="#555555", framealpha=0.9)
    # Shift twin y-axis ticks + label into the spacer column so they
    # don't collide with the σ colorbar.
    ax_twin.spines["right"].set_position(("axes", 1.18))
    ax_twin.yaxis.set_label_coords(1.28, 0.5)

    # Event bars BENEATH the date axis (on the underside of the x axis, so the bars
    # cannot be confused with the σ heatmap): a red segment under every
    # month with ATL3 above +0.4 °C (warm, Niño) and a blue segment under
    # every month below −0.4 °C (cold, Niña), drawn in the margin between
    # the bottom spine and the tick labels (x in data days, y in axes
    # fraction, clip off).
    _bar_tf = ax1.get_xaxis_transform()
    _d = np.asarray(atl3_day_idx, float)
    _v = np.asarray(atl3_vals, float)
    for _i in range(len(_d)):
        if not (mask_valid[_i] and np.isfinite(_v[_i])):
            continue
        if _v[_i] > 0.4:
            _col = "red"
        elif _v[_i] < -0.4:
            _col = "blue"
        else:
            continue
        _w = (_d[_i + 1] - _d[_i]) if _i + 1 < len(_d) else 30.0
        ax1.add_patch(mpatches.Rectangle(
            (_d[_i], -0.045), _w, 0.032, transform=_bar_tf, facecolor=_col,
            edgecolor="none", alpha=0.9, zorder=6, clip_on=False))

    # No in-canvas panel letters (E. Clark review, 5 Jul 2026): single-canvas
    # figures carry no (a)/(b) badges — the caption refers to the strips by
    # position (top/bottom). Supersedes the 3 Jul badge addition.

    save_fig(fig, "atl3_temporal_heatmap")
    # SUBFIGURE SPLIT: the same canvas cut horizontally through the row gap, so the two
    # strips still share the date axis exactly. Both halves keep the full
    # width, so the paper includes them at the SAME width.
    fig.canvas.draw()
    y_split = 0.5 * (ax1.get_position().y1 + ax0.get_position().y0) \
        * fig.get_figheight()
    save_subfigures(fig, "atl3_temporal_heatmap", y_split=y_split)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 9: ATL3 regression scatter (coloured by year) – 0-1000 m from CSV
# ---------------------------------------------------------------------------
def fig_atl3_regression() -> None:
    """Scatter of monthly σ(ΔC) vs ATL3, using 0–1000 m CSV data."""
    apply_style()
    atl3_monthly = _load_atl3_monthly()
    result = _monthly_regression_csv("0-1000m", atl3_monthly)
    if result is None:
        print("  ⚠  No 0-1000m CSV data for ATL3 regression — skipping")
        return

    x, y, years, slope, intercept, r, p = result

    # Single-column canvas (E. Clark, 5 Sep 2026): the paper includes this
    # figure at 3.37 in, so it is DESIGNED at that width and the fonts render
    # at true size (the 6.69 in canvas shrank them to 3.7 pt).
    # ATL3_FIG5_CBAR_BELOW=1 (Ocean Science version, 7 Nov 2026, E. Clark: "the
    # year colorbar dominates the figure"): a horizontal year bar under the axes
    # gives the scatter the full column width; unset, the JASA side bar.
    cbar_below = os.environ.get("ATL3_FIG5_CBAR_BELOW") == "1"
    fig, ax = new_figure(width=JASA_SINGLE_COL, height=3.2 if cbar_below else 2.7)
    sc = ax.scatter(x, y, c=years, cmap="viridis", s=14, edgecolors="none", alpha=0.8)

    # Regression line spanning the fixed x-axis range
    reg_x = np.linspace(ATL3_XLIM[0], ATL3_XLIM[1], 100)
    ax.plot(reg_x, slope * reg_x + intercept, "r-", lw=1.5, label="Linear fit")

    ax.set_xlabel(r"ATL3 Index ($^\circ$C)")
    ax.set_ylabel(r"$\overline{\overline{\sigma}}^{(C)}$ (m$\,$s$^{-1}$)")
    ax.set_xlim(ATL3_XLIM)
    ax.set_ylim(SIGMA_YLIM_1000)
    # Statistics on one line ABOVE the axes (E. Clark, 5 Sep 2026: at 13 pt
    # the in-plot box covered the data). Upper-case P (AMA style, 25 Jul
    # 2026) so it cannot be read as the acoustic pressure p; the depth
    # interval is in the caption.
    if os.environ.get("ATL3_FIG_PNEFF") == "1":
        _, p = _pearson_neff_p(np.asarray(x, float), np.asarray(y, float))
    ax.set_title(f"R = {r:.3f},  P = {p:.1e},  N = {len(x)}".replace("-", "\u2212"),
                 fontsize=fs(11), pad=4)
    # Shaded Niño/Niña thresholds with labels
    ax.axvspan(0.4, ATL3_XLIM[1], color="red", alpha=0.08, zorder=0)
    ax.axvspan(ATL3_XLIM[0], -0.4, color="blue", alpha=0.08, zorder=0)
    ax.text(0.97, 0.03, r"Niño", transform=ax.transAxes, ha="right",   # regime words only: at 13 pt the two labels met mid-axis (5 Sep 2026)
            va="bottom", fontsize=fs(7), color="red", alpha=0.6)
    ax.text(0.03, 0.03, r"Niña", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=fs(7), color="blue", alpha=0.6)
    if cbar_below:
        cbar = fig.colorbar(sc, ax=ax, location="bottom", pad=0.24, fraction=0.05, aspect=30)
    else:
        cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Year")
    fig.tight_layout()
    save_fig(fig, "atl3regression")
    plt.close(fig)
    print(f"    0-1000m: R={r:.3f}, P={p:.3g}, slope={slope:.4f}")


# ---------------------------------------------------------------------------
# Figure 10/11: Per-depth regressions using CSV data (0-50 and 50-100 only)
# Same figure size, same x + y axes for direct comparison
# ---------------------------------------------------------------------------
# Only the two bands that appear as separate figures in the paper
_REGRESSION_DEPTH_KEYS = ["0-1000m", "0-25m", "25-50m", "50-100m", "100-200m", "200-400m"]
# Sub-depth regressions shown as separate paper figures (0-1000m has its own figure):
_PAPER_REGRESSION_KEYS = ["0-25m", "50-100m"]


def fig_depth_regressions() -> None:
    """Regression scatter for the depth windows included in the paper."""
    apply_style()
    atl3_monthly = _load_atl3_monthly()

    for depth_key in _PAPER_REGRESSION_KEYS:
        cfg = CSV_DEPTH_WINDOWS[depth_key]
        result = _monthly_regression_csv(depth_key, atl3_monthly)
        if result is None:
            continue
        x, y, years, slope, intercept, r, p = result

        # Use wider y-range for 0-1000m
        ylim = SIGMA_YLIM_1000 if "1000" in depth_key else SIGMA_YLIM

        fig, ax = new_figure(width=JASA_DOUBLE_COL, height=3.5)
        sc = ax.scatter(x, y, c=years, cmap="viridis", s=18, edgecolors="none", alpha=0.8)

        # Regression line across full fixed x-range
        reg_x = np.linspace(ATL3_XLIM[0], ATL3_XLIM[1], 100)
        ax.plot(reg_x, slope * reg_x + intercept, "r-", lw=1.5)

        ax.set_xlabel(r"ATL3 Index ($^\circ$C)")
        ax.set_ylabel(r"$\sigma_{\Delta c}$ (m$\,$s$^{-1}$)")
        ax.set_xlim(ATL3_XLIM)
        ax.set_ylim(ylim)
        ax.text(
            0.05, 0.95,
            f"{cfg['label']}\nR = {r:.3f}\np = {p:.2g}\nN = {len(x)}",
            transform=ax.transAxes, va="top", fontsize=fs(8),
            bbox=dict(boxstyle="round", fc="white", alpha=0.8),
        )
        # Shaded Niño/Niña thresholds with labels
        ax.axvspan(0.4, ATL3_XLIM[1], color="red", alpha=0.08, zorder=0)
        ax.axvspan(ATL3_XLIM[0], -0.4, color="blue", alpha=0.08, zorder=0)
        ax.text(0.97, 0.03, r"Niño", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=fs(7), color="red", alpha=0.6)
        ax.text(0.03, 0.03, r"Niña", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=fs(7), color="blue", alpha=0.6)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Year")
        fig.tight_layout()
        save_fig(fig, f"depth_{depth_key}_regression_colored")
        plt.close(fig)

        print(f"    {depth_key}: R={r:.3f}, P={p:.3g}, slope={slope:.4f}")


# ---------------------------------------------------------------------------
# Figure 12: Lag-correlation analysis — all 5 CSV depth windows
# ---------------------------------------------------------------------------
def _pearson_naive_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pearson R and its naive two-sided p-value (n-2 degrees of freedom).

    These are the direct, first-principles correlations: no autocorrelation
    or effective-sample adjustment. The lag SHAPE (where the correlation
    peaks) and the deseasonalised check (investigate_deep_lag2.py) carry the
    physical reading; significance here only governs marker styling.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 3:
        return np.nan, np.nan
    r = float(np.corrcoef(x, y)[0, 1])
    if r ** 2 >= 1.0:
        return r, 0.0
    t = r * np.sqrt((n - 2.0) / (1.0 - r ** 2))
    return r, float(2.0 * sp_stats.t.sf(abs(t), n - 2.0))


_NEFF_KMAX = 24  # ACF truncation; pooled-band n_eff is stable 97-124 for K=6..65


def _acf(x: np.ndarray, kmax: int) -> np.ndarray:
    x = np.asarray(x, float)
    x = x - x.mean()
    denom = float(np.sum(x * x))
    return np.array([float(np.sum(x[:-k] * x[k:])) / denom
                     for k in range(1, kmax + 1)])


def _pearson_neff_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pearson R with a serial-correlation-corrected two-sided p-value.

    Effective sample size from the sample autocorrelation functions of BOTH
    series (Bretherton et al. 1999, general form):

        n_eff = n / (1 + 2 sum_{k=1..K} r_x(k) r_y(k)),   K = 24 months,

    with the t-test on n_eff - 2 degrees of freedom. The general form is
    used, not the lag-one AR1 shortcut, because sigma_dc carries a seasonal
    cycle: its ACF oscillates rather than decaying geometrically, so the
    AR1 shortcut projects a long positive tail that the actual r_x*r_y
    products do not have and is over-conservative here (lag-1 n_eff = 85 vs
    general 110 for the pooled band; the estimate is stable in K from 6 to
    65 lags — investigated 2026-07-16, review round 2). The deep bands stay
    non-significant under BOTH estimators, and their correlation is
    unchanged by calendar-month deseasonalisation while remaining
    non-significant, i.e. their direct-p 'significance' was shared
    seasonal-cycle covariation (investigate_deep_lag2.py agrees).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 4 * _NEFF_KMAX // 3:
        return np.nan, np.nan
    r = float(np.corrcoef(x, y)[0, 1])
    if r ** 2 >= 1.0:
        return r, 0.0
    s = float(np.sum(_acf(x, _NEFF_KMAX) * _acf(y, _NEFF_KMAX)))
    neff = n / (1.0 + 2.0 * s)
    dof = max(neff - 2.0, 1.0)
    t = r * np.sqrt(dof / (1.0 - r ** 2))
    return r, float(2.0 * sp_stats.t.sf(abs(t), dof))


def _sig_line_style(pv: float) -> tuple[str, float, float]:
    """SINGLE significance symbology (line form), used everywhere a fitted line
    carries significance. Returns (linestyle, alpha, lw_scale):
      * p < 0.05         -> solid, full       ("significant")
      * 0.05 <= p < 0.1  -> dashed, full       ("less significant")
      * p >= 0.1         -> solid, faint, thin ("not significant")
    The marker counterpart (filled / open / faint circle) is in _sig_class.
    """
    if not np.isfinite(pv):
        return "-", 0.35, 0.7
    if pv < 0.05:
        return "-", 1.0, 1.0
    if pv < 0.1:
        return "--", 1.0, 1.0
    return "-", 0.35, 0.7


def fig_lag_correlation(
    max_lag: int = 6,
    save_name: str = "correlation_lag_analysis_all_years",
    legend_outside: bool = False,
) -> None:
    """Direct ATL3-sigma_dc correlation at lags +/-max_lag months, all depth bands.

    Defaults emit the +/-6-month SI lag figure. fig_lag_correlation_extended()
    reuses this with max_lag=12 / save_name="lag_extended_pm12" /
    legend_outside=True, so the +/-12 long-lag check shares the SAME bands
    (including 25-50 m), palette and 3-tier significance symbology as the
    main lag figure by construction (visual review S10). legend_outside
    places the legend in a strip above the axes, clear of the curves.

    Reports the DIRECT Pearson correlations and their direct p-values for
    the significance classes (E. Clark, 16 Jul 2026 evening: the paper
    carries plain p-values only; the serial-correlation-corrected variant
    _pearson_neff_p is retained as the reserve analysis, results archived in
    RESPONSE_TO_REVIEW_ROUND2.md). The physical reading is carried by the
    lag SHAPE, not by layered significance machinery:
      * a correlation that PEAKS at a specific lag is a forced response with a
        timescale (the upper-ocean bands peak at lag 0 to -1 month: ATL3
        surface forcing drives upper-ocean sound speed over ~a month);
      * a correlation that is roughly CONSTANT across lags is a standing
        relationship between two slowly-varying series (ATL3 lag-1 autocorr
        0.88; the deep sigma_dc is smooth and low-amplitude), i.e. shared slow
        co-variation, not ATL3 dynamically driving the deep ocean. The deep
        bands show this flat-across-lags behaviour, and their correlation
        vanishes when the seasonal cycle is removed (investigate_deep_lag2.py).

    Marker / line scheme — TWO classes only,
    weighted so significance visually dominates:
      * p < 0.05  -> THICK solid line, LARGE filled circles ("significant")
      * p >= 0.05 -> pale thin dashed line, small faint dots ("not significant")
    The former marginal tier (0.05<=p<0.1, dashed+open) is abolished: "I
    wouldn't trust a p-value greater than 0.05 anyway." Insignificant points
    stay drawn (faint) so the record doesn't look like missing data.
    The pooled 0-1000 m column keeps its DISTINCT marker (black squares).
    All bands keep their own colour at every lag so the lag-shape tells the
    story. The legend shows the two classes as neutral-grey exemplars after
    the series block.

    Bands EXCLUDED from the lag figures: the
    1000-4000 m band (deep monthly sigma_dc ~0.5 m/s, an order below the
    upper bands; no oceanographic variability expected below ~1000 m, and
    its slow +6-month alignment invites over-reading) and the 100-200 m
    band (no p<0.05 point anywhere in the scan; its single marginal
    positive point risked being read as cherry-picking). The input-side
    analysis is therefore 0-1000 m; their CSVs remain in CSV_DEPTH_WINDOWS
    for the other figures.
    """
    apply_style()
    # Restrict both series before shifting so a lag never introduces dates
    # outside the 325-month sound speed record.
    atl3_monthly = _load_atl3_monthly().loc["1994-01":"2021-01"]
    DESCRIPTIVE = False
    EXCLUDE_BANDS = {"100-200m", "1000-4000m"}

    # Lag-0 correlations the month-label pipeline must reproduce on every run
    # (guards against any regression of the date handling that produced the
    # legacy +1-month artifact). Three data chains: box3 (differencing
    # restricted to the ATL3 box, E. Clark 17 Jul 2026), corrected 5-degree
    # domain (T/S-swap fix), legacy swapped store.
    if _BOX3 or "box3" in str(LEGACY_DIR):
        expected_lag0 = {"0-1000m": -0.356, "0-25m": -0.285}
    elif _CORRECTED:
        expected_lag0 = {"0-1000m": -0.342, "0-25m": -0.286}
    else:
        expected_lag0 = {"0-1000m": -0.328, "0-25m": -0.265}

    fig, ax = new_figure(width=JASA_DOUBLE_COL, height=3.0)

    POOLED_COLOR = "#000000"  # distinct: pooled 0-1000 m as black squares

    def _sig_class(pv: float) -> int:
        """Two classes (direct Pearson p): 0 = p<0.05 (thick solid, filled),
        2 = otherwise (pale thin dashed, faint dot)."""
        if np.isfinite(pv) and pv < 0.05:
            return 0
        return 2

    all_r: list[float] = []  # every finite R, for the data-driven y-extent
    for depth_key, cfg in CSV_DEPTH_WINDOWS.items():
        if depth_key in EXCLUDE_BANDS:
            continue
        monthly = _load_csv_monthly(depth_key)
        if monthly is None:
            continue

        lags = range(-max_lag, max_lag + 1)
        r_vals: list[float] = []
        p_vals: list[float] = []          # DIRECT naive two-sided p
        for lag in lags:
            shifted = atl3_monthly.shift(lag)
            common = monthly.index.intersection(shifted.dropna().index)
            xv = shifted.loc[common].values
            yv = monthly.loc[common].values
            mask = ~(np.isnan(xv) | np.isnan(yv))
            if int(mask.sum()) < 10:
                r_vals.append(np.nan)
                p_vals.append(np.nan)
                continue
            # Direct Pearson p for the significance classes (E. Clark,
            # 16 Jul 2026 evening: revert to plain p-values in the paper;
            # _pearson_neff_p stays available as the reserve corrected
            # analysis for reviewer response).
            # ATL3_FIG_PNEFF=1 (Ocean Science version, 7 Nov 2026, reviewer
            # request for serial-correlation-aware significance): markers from
            # the effective-sample-size P of _pearson_neff_p; unset, the plain
            # P of the JASA submission.
            if os.environ.get("ATL3_FIG_PNEFF") == "1":
                r, p = _pearson_neff_p(xv[mask], yv[mask])
            else:
                r, p = _pearson_naive_p(xv[mask], yv[mask])
            r_vals.append(r)
            p_vals.append(p)

        lag_list = list(lags)
        all_r.extend(v for v in r_vals if np.isfinite(v))
        sig_lags = [lag_list[j] for j, pv in enumerate(p_vals)
                    if np.isfinite(pv) and pv < 0.05]
        print(f"    {depth_key}: p<0.05 at lags {sig_lags}"
              + (f" (R at 0: {r_vals[lag_list.index(0)]:.3f})"))
        i0 = lag_list.index(0)
        if depth_key in expected_lag0:
            r0 = r_vals[i0]
            assert round(r0, 3) == expected_lag0[depth_key], (
                f"{depth_key}: lag-0 R = {r0:.4f} does not reproduce the "
                f"published {expected_lag0[depth_key]} - month-label "
                f"pipeline regression?"
            )

        is_pooled = depth_key == "0-1000m"
        color = POOLED_COLOR if is_pooled else cfg["color"]
        marker = "s" if is_pooled else "o"
        lw = 2.0 if is_pooled else 1.7
        ms = 5.0 if is_pooled else 4.5
        zorder_base = 6 if is_pooled else 5
        # Descriptive: every point drawn in the full class-0 styling (solid
        # line, filled marker); the two-class encoding remains available by
        # setting DESCRIPTIVE = False.
        classes = ([0] * len(p_vals) if DESCRIPTIVE
                   else [_sig_class(pv) for pv in p_vals])

        # Line segments, two classes: THICK solid where both endpoints are
        # p<0.05; pale thin dashed where either endpoint is not. No band is
        # greyed out by a separate test -- every band keeps its colour so the
        # reader can compare the lag SHAPE across depths.
        for j in range(len(lag_list) - 1):
            if np.isnan(r_vals[j]) or np.isnan(r_vals[j + 1]):
                continue
            cmax = max(classes[j], classes[j + 1])  # worse (higher) class
            if cmax == 0:
                seg_ls, seg_alpha, seg_lw = "-", 1.0, lw
            else:
                seg_ls, seg_alpha, seg_lw = "--", 0.30, 0.7
            ax.plot(
                [lag_list[j], lag_list[j + 1]],
                [r_vals[j], r_vals[j + 1]],
                seg_ls, color=color, lw=seg_lw, alpha=seg_alpha,
                zorder=(zorder_base - 3 if cmax == 2 else zorder_base),
            )

        # Markers: large filled for p<0.05, small faint dot otherwise.
        for j in range(len(lag_list)):
            rv, cl = r_vals[j], classes[j]
            if np.isnan(rv):
                continue
            if cl == 0:        # p < 0.05: large filled
                ax.plot(lag_list[j], rv, marker, color=color, ms=ms,
                        mec="white", mew=0.4, zorder=zorder_base + 2)
            else:              # not significant: small faint dot
                ax.plot(lag_list[j], rv, marker, color=color, ms=ms - 2.2,
                        mec="none", alpha=0.30, zorder=zorder_base - 2)

        # Per-band legend handle in the band's own colour on a solid line.
        ax.plot([], [], marker=marker, color=color, lw=1.4, ms=ms - 0.7,
                mec="white", mew=0.4, linestyle="-", label=cfg["label"])

    # --- reference lines ---
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.axvline(0, color="gray", lw=0.5, ls="--", alpha=0.4)

    # --- axes ---
    ax.set_xlim(-max_lag - 0.5, max_lag + 0.5)
    # Every month up to +/-8; every 2nd month beyond (25 labels would crowd)
    ax.set_xticks(range(-max_lag, max_lag + 1, 2 if max_lag > 8 else 1))
    # Symmetric R axis tightened to the data: +/-0.4 (max |R| = 0.34 at
    # +/-6 months), widened in 0.1 steps only if a longer scan demands it.
    r_max = max((abs(v) for v in all_r), default=0.0)
    r_extent = 0.4 if r_max <= 0.38 else float(np.ceil((r_max + 0.02) * 10) / 10)
    ax.set_ylim(-r_extent, r_extent)
    # Self-defining lag convention; verified by synthetic-signal test — a built-in ATL3-leads-
    # by-3 truth peaks at k=+3 through this exact pairing.
    ax.set_xlabel(r"Lag $\Delta m$ (months): ATL3 in month $m$"
                  r" against $\overline{\overline{\sigma}}^{(C)}$ in month $m+\Delta m$")
    ax.set_ylabel("Pearson correlation, $R$")

    # --- legend: the 6 SERIES (5 bands + pooled) PLUS the two-class
    # significance encoding as neutral-grey exemplar entries drawn exactly
    # as the classes appear on the curves. Column-major fill keeps the grey
    # entries in their own column after the series block.
    depth_handles, depth_labels = ax.get_legend_handles_labels()
    if DESCRIPTIVE:
        handles, labels = depth_handles, depth_labels
    else:
        SIG_GREY = "#595959"  # neutral grey - not a band colour
        sig_handles = [
            Line2D([], [], ls="-", lw=1.7, color=SIG_GREY, marker="o",
                   ms=4.2, mec="white", mew=0.4, label="$p<0.05$"),
            Line2D([], [], ls="--", lw=0.7, alpha=0.30, color=SIG_GREY,
                   marker="o", ms=2.3, mec="none", label=r"$p\geq 0.05$"),
        ]
        handles = depth_handles + sig_handles
        labels = depth_labels + [h.get_label() for h in sig_handles]
    if legend_outside:
        # Legend in a strip ABOVE the axes so it cannot sit on the curves
        # at any lag (S10 fix for the +/-12 variant). 8 entries over 4
        # columns = 2 rows: series fill columns 1-3, the grey significance
        # exemplars occupy column 4 on their own.
        ax.legend(
            handles, labels,
            fontsize=fs(8.5), loc="lower left",
            bbox_to_anchor=(0.0, 1.02, 1.0, 0.16), mode="expand",
            ncol=4, columnspacing=1.0, handletextpad=0.4,
            framealpha=0.9, borderaxespad=0.0,
        )
    else:
        # 8 entries over 3 columns: series fill columns 1-2 (3 rows each),
        # the grey significance exemplars form the third column.
        ax.legend(
            handles, labels,
            fontsize=fs(9.0), loc="upper left", ncol=3,
            columnspacing=1.4, handletextpad=0.5,
            framealpha=0.85,
        )

    fig.tight_layout()
    save_fig(fig, save_name)
    plt.close(fig)


def fig_lag_correlation_extended() -> None:
    """+/-12-month long-lag variant (SI fig:longlag, lag_extended_pm12).

    Same data, bands (including 25-50 m), palette and 3-tier significance
    symbology as fig_lag_correlation; only the lag range, x-tick stride and
    legend placement (above the axes, clear of the curves) differ. This is
    the canonical generator for lag_extended_pm12 — it supersedes the legacy
    standalone thesis-revised/figure_scripts/pipeline/lag_extended_pm12.py,
    whose output lacked the 25-50 m band, used a divergent palette and
    two-state markers, and drew unexplained dotted +/-6-month guides
    (visual review S10).
    """
    fig_lag_correlation(max_lag=12, save_name="lag_extended_pm12",
                        legend_outside=True)


# ---------------------------------------------------------------------------
# Per-band regression grid — the scatter + fitted line behind every lag-0
# point of the lag-correlation figure (Fig 4). One panel per depth window, so
# each correlation in Fig 4 can be traced back to its underlying regression.
# ---------------------------------------------------------------------------
# Order: the seven physically-resolved disjoint bands first (shallow -> deep),
# the pooled 0-1000 m column last (de-emphasised, but shown for completeness).
_BAND_REGRESSION_ORDER = [
    "0-25m", "25-50m", "50-100m", "100-200m",
    "200-400m", "400-1000m", "1000-4000m", "0-1000m",
]


def fig_atl3_band_regressions() -> None:
    """Grid of ATL3 vs sigma_dc regressions, one panel per depth band (lag 0).

    Each panel is the monthly scatter coloured by year with the least-squares
    fit line and R, p, slope, n annotated -- the regression that produces the
    corresponding zero-lag point in the lag-correlation figure. Axes are shared
    so the slopes are directly comparable; the y-range is per-row-free because
    sigma_dc spans ~0.4 m/s (surface) to ~3.4 m/s (pooled column).

    The fitted line carries the same significance symbology as the rest of the
    analysis: solid for p<0.05, dashed for 0.05<=p<0.1, faint for p>=0.1.
    """
    apply_style()
    atl3_monthly = _load_atl3_monthly()

    keys = [k for k in _BAND_REGRESSION_ORDER if k in CSV_DEPTH_WINDOWS]
    ncols = 4
    nrows = int(np.ceil(len(keys) / ncols))

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(JASA_DOUBLE_COL, 2.2 * nrows),
        sharex=True,
    )
    axes = np.atleast_1d(axes).ravel()

    sc = None
    for i, depth_key in enumerate(keys):
        ax = axes[i]
        cfg = CSV_DEPTH_WINDOWS[depth_key]
        result = _monthly_regression_csv(depth_key, atl3_monthly)
        if result is None:
            ax.set_visible(False)
            continue
        x, y, years, slope, intercept, r, p = result

        sc = ax.scatter(x, y, c=years, cmap="viridis", s=10,
                        edgecolors="none", alpha=0.8)
        reg_x = np.linspace(ATL3_XLIM[0], ATL3_XLIM[1], 100)
        # Fitted-line style carries the unified significance symbology:
        # solid p<0.05, dashed 0.05<=p<0.1, faint p>=0.1.
        ls, la, lws = _sig_line_style(p)
        ax.plot(reg_x, slope * reg_x + intercept,
                color=cfg["color"], lw=1.6 * lws, ls=ls, alpha=la, zorder=5)

        ax.set_xlim(ATL3_XLIM)
        # headroom for the annotation
        ymax = float(np.nanmax(y)) * 1.18 + 1e-6
        ax.set_ylim(0, ymax)
        # Niño/Niña regime shading (matches the other ATL3 figures)
        ax.axvspan(0.4, ATL3_XLIM[1], color="red", alpha=0.06, zorder=0)
        ax.axvspan(ATL3_XLIM[0], -0.4, color="blue", alpha=0.06, zorder=0)

        p_str = f"{p:.1g}" if p >= 1e-3 else f"{p:.0e}"
        ax.text(
            0.04, 0.96,
            f"{cfg['label']}\n$R={r:.3f}$\n$p={p_str}$\n"
            f"slope ${slope:+.3f}$\n$n={len(x)}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=fs(6.5),
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.85),
        )
        # axis labels only on the outer edges
        if i % ncols == 0:
            ax.set_ylabel(r"Monthly box-mean $\sigma_{\Delta c}$ (m$\,$s$^{-1}$)", fontsize=fs(8))
        if i >= len(keys) - ncols:
            ax.set_xlabel(r"ATL3 index ($^\circ$C)", fontsize=fs(8))
        ax.tick_params(labelsize=7)

    # hide any unused panels
    for j in range(len(keys), len(axes)):
        axes[j].set_visible(False)

    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes.tolist(), shrink=0.6, pad=0.02,
                            aspect=40)
        cbar.set_label("Year", fontsize=fs(8))
        cbar.ax.tick_params(labelsize=7)

    fig.suptitle(
        "Monthly ATL3 vs sound-speed variability by depth band (zero lag)",
        fontsize=fs(9), y=0.99,
    )
    save_fig(fig, "atl3_band_regressions")
    plt.close(fig)
    print("    band regression grid: "
          + ", ".join(f"{k}" for k in keys))


# ---------------------------------------------------------------------------
# Per-lag regression grids — ONE depth-band grid per integer lag L in -6..+6.
# Each grid is the same eight depth-band panels as fig_atl3_band_regressions,
# but at lag L: sigma_dc(t+L) regressed on ATL3(t), the SAME alignment as
# fig_lag_correlation (shifted = atl3.shift(L); positive L: ATL3 leads
# sigma_dc by L months). To make all 8 bands x 13 lags = 104 panels directly
# comparable, the x-axis (ATL3 index) and y-axis (sigma_dc) limits are computed
# ONCE over every band and every lag and applied to every panel. Deep bands
# therefore sit low in their panels (their sigma_dc is much smaller than the
# surface bands' under a global y-axis) — intended, it shows the magnitude
# hierarchy; the slope is printed prominently in every panel so the deep fits
# stay quantitatively legible even where the line is visually shallow.
# ---------------------------------------------------------------------------
_LAG_GRID_RANGE = range(-6, 7)  # -6 .. +6 months inclusive


def _lag_tag(lag: int) -> str:
    """Filename-safe lag tag: lag_m6 ... lag_0 ... lag_p6."""
    if lag < 0:
        return f"lag_m{abs(lag)}"
    if lag > 0:
        return f"lag_p{lag}"
    return "lag_0"


def _monthly_regression_lagged(
    monthly: pd.Series,
    atl3_monthly: pd.Series,
    lag: int,
):
    """Align sigma_dc(t+lag) with ATL3(t), run linear regression.

    Convention matches fig_lag_correlation exactly: shift ATL3 by ``lag`` and
    intersect with the (unshifted) sigma_dc month index, so the regression
    pairs ATL3 of month m with sigma_dc of month m+lag (positive lag: ATL3
    leads sigma_dc by ``lag`` months). Returns
    (x, y, years, slope, intercept, r, p) or None.
    """
    if monthly is None:
        return None
    shifted = atl3_monthly.shift(lag)
    common = monthly.index.intersection(shifted.dropna().index)
    x = shifted.loc[common].values
    y = monthly.loc[common].values
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    years = common[mask].year
    if len(x) < 3:
        return None
    slope, intercept, r, p, se = sp_stats.linregress(x, y)
    return x, y, years, slope, intercept, r, p


def _compute_global_lag_grid_limits(keys, atl3_monthly):
    """Global x (ATL3) and y (sigma_dc) data ranges over all bands x all lags.

    Computed ONCE so every panel of every per-lag grid shares identical axes.
    Returns (x_lim, y_lim) as padded (min, max) tuples ready for set_xlim/ylim.
    """
    gxmin = gxmax = gymin = gymax = None
    for depth_key in keys:
        monthly = _load_csv_monthly(depth_key)
        if monthly is None:
            continue
        for lag in _LAG_GRID_RANGE:
            res = _monthly_regression_lagged(monthly, atl3_monthly, lag)
            if res is None:
                continue
            x, y = res[0], res[1]
            xmn, xmx = float(np.nanmin(x)), float(np.nanmax(x))
            ymn, ymx = float(np.nanmin(y)), float(np.nanmax(y))
            gxmin = xmn if gxmin is None else min(gxmin, xmn)
            gxmax = xmx if gxmax is None else max(gxmax, xmx)
            gymin = ymn if gymin is None else min(gymin, ymn)
            gymax = ymx if gymax is None else max(gymax, ymx)

    # Symmetric x padding around the ATL3 range so the regime shading still
    # reads; y from 0 (sigma_dc is non-negative) with headroom above the global
    # max for the per-panel annotation box.
    x_pad = 0.18
    x_lim = (
        float(np.floor((gxmin - x_pad) * 10) / 10),
        float(np.ceil((gxmax + x_pad) * 10) / 10),
    )
    # Symmetrise x about zero (ATL3 is an anomaly index) for cleaner reading.
    x_abs = max(abs(x_lim[0]), abs(x_lim[1]))
    x_lim = (-x_abs, x_abs)
    y_lim = (0.0, float(np.ceil((gymax * 1.13) * 10) / 10))
    return x_lim, y_lim


def fig_atl3_band_regressions_per_lag() -> None:
    """Emit one depth-band regression grid per integer lag L in -6..+6.

    Thirteen grids (atl3_band_regressions_lag_m6 ... lag_0 ... lag_p6), each the
    eight depth-band panels of fig_atl3_band_regressions at lag L. ALL 104
    panels share the SAME global x-axis (ATL3 index) and y-axis (sigma_dc),
    computed once over every band and every lag, so any panel is directly
    comparable to any other. Panels are larger than the zero-lag grid; R, p,
    slope and n are annotated in each, points coloured by year, with the
    +/-0.4 degC Nino/Nina regime shading. The fitted line carries the unified
    significance symbology: solid p<0.05, dashed 0.05<=p<0.1, faint p>=0.1.
    No baked super-title — the SI caption describes the lag (review S7).
    """
    apply_style()
    atl3_monthly = _load_atl3_monthly()

    keys = [k for k in _BAND_REGRESSION_ORDER if k in CSV_DEPTH_WINDOWS]
    ncols = 2
    nrows = int(np.ceil(len(keys) / ncols))  # 8 bands -> 2 x 4

    x_lim, y_lim = _compute_global_lag_grid_limits(keys, atl3_monthly)
    print(f"    GLOBAL shared axes (all bands x all lags): "
          f"x={x_lim}, y={y_lim}")

    # Pre-load every band's monthly series once (reused across all 13 lags).
    monthlies = {k: _load_csv_monthly(k) for k in keys}

    for lag in _LAG_GRID_RANGE:
        # Bigger panels than the 4x2 zero-lag grid: a 2x4 layout on a taller
        # canvas gives each panel roughly double the area.
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(JASA_DOUBLE_COL, 2.55 * nrows),
            sharex=True, sharey=True,
        )
        axes = np.atleast_1d(axes).ravel()

        sc = None
        for i, depth_key in enumerate(keys):
            ax = axes[i]
            cfg = CSV_DEPTH_WINDOWS[depth_key]
            res = _monthly_regression_lagged(
                monthlies[depth_key], atl3_monthly, lag,
            )
            if res is None:
                ax.set_visible(False)
                continue
            x, y, years, slope, intercept, r, p = res

            sc = ax.scatter(x, y, c=years, cmap="viridis", s=11,
                            edgecolors="none", alpha=0.8)
            reg_x = np.linspace(x_lim[0], x_lim[1], 100)
            # Fitted-line style carries the unified significance symbology:
            # solid p<0.05, dashed 0.05<=p<0.1, faint p>=0.1.
            ls, la, lws = _sig_line_style(p)
            ax.plot(reg_x, slope * reg_x + intercept,
                    color=cfg["color"], lw=1.8 * lws, ls=ls, alpha=la, zorder=5)

            # SHARED global limits on every panel.
            ax.set_xlim(x_lim)
            ax.set_ylim(y_lim)
            # Nino/Nina regime shading (matches the other ATL3 figures).
            ax.axvspan(0.4, x_lim[1], color="red", alpha=0.06, zorder=0)
            ax.axvspan(x_lim[0], -0.4, color="blue", alpha=0.06, zorder=0)

            p_str = f"{p:.1g}" if p >= 1e-3 else f"{p:.0e}"
            ax.text(
                0.035, 0.965,
                f"{cfg['label']}\n$R={r:.3f}$\n$p={p_str}$\n"
                f"slope ${slope:+.3f}$\n$n={len(x)}$",
                transform=ax.transAxes, va="top", ha="left", fontsize=fs(7.5),
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc",
                          alpha=0.88),
            )
            if i % ncols == 0:
                ax.set_ylabel(r"Monthly box-mean $\sigma_{\Delta c}$ (m$\,$s$^{-1}$)",
                              fontsize=fs(9))
            if i >= len(keys) - ncols:
                ax.set_xlabel(r"ATL3 index ($^\circ$C)", fontsize=fs(9))
            ax.tick_params(labelsize=8)

        for j in range(len(keys), len(axes)):
            axes[j].set_visible(False)

        if sc is not None:
            cbar = fig.colorbar(sc, ax=axes.tolist(), shrink=0.5, pad=0.02,
                                aspect=40)
            cbar.set_label("Year", fontsize=fs(9))
            cbar.ax.tick_params(labelsize=8)

        # No baked super-title: the SI caption carries the lag description
        # (the old title's "lag +1 months" grammar duplicated the caption —
        # visual review S7).
        save_fig(fig, f"atl3_band_regressions_{_lag_tag(lag)}")
        plt.close(fig)
        print(f"    lag {lag:+d} grid -> atl3_band_regressions_"
              f"{_lag_tag(lag)}.pdf/.png")


# ---------------------------------------------------------------------------
# ATL3-restricted vs full-domain comparison (reviewer request)
# ---------------------------------------------------------------------------
def fig_atl3_domain_comparison() -> None:
    """Side-by-side scatter + lag comparison: full domain vs ATL3-restricted (0-1000m)."""
    apply_style()
    atl3_monthly = _load_atl3_monthly()

    # Load full-domain 0-1000m
    full_result = _monthly_regression_csv("0-1000m", atl3_monthly)
    # Load ATL3-restricted 0-1000m
    atl3_cfg = CSV_ATL3_RESTRICTED["0-1000m_atl3"]
    atl3_monthly_csv = _load_csv_monthly_from_path(atl3_cfg["csv"])

    if full_result is None:
        print("  ⚠  No full-domain 0-1000m CSV — skipping comparison")
        return

    fx, fy, fyears, fslope, fint, fr, fp = full_result

    # ATL3-restricted regression
    if atl3_monthly_csv is not None:
        common = atl3_monthly_csv.index.intersection(atl3_monthly.index)
        ax_vals = atl3_monthly.loc[common].values
        ay_vals = atl3_monthly_csv.loc[common].values
        mask = ~(np.isnan(ax_vals) | np.isnan(ay_vals))
        ax_vals, ay_vals = ax_vals[mask], ay_vals[mask]
        a_years = common[mask].year
        aslope, aint, ar, ap, _ = sp_stats.linregress(ax_vals, ay_vals)
    else:
        print("  ⚠  No ATL3-restricted 0-1000m CSV — will plot full-domain only")
        ax_vals = ay_vals = a_years = None
        ar = ap = aslope = aint = float("nan")

    # --- Figure: 2-column scatter comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(JASA_DOUBLE_COL, 3.2), sharey=True)
    ylim = SIGMA_YLIM_1000

    # Left: Full domain
    sc1 = ax1.scatter(fx, fy, c=fyears, cmap="viridis", s=18, edgecolors="none", alpha=0.8)
    reg_x = np.linspace(ATL3_XLIM[0], ATL3_XLIM[1], 100)
    ax1.plot(reg_x, fslope * reg_x + fint, "r-", lw=1.5)
    ax1.set_title("Full domain", fontsize=fs(9))
    ax1.set_xlabel(r"ATL3 Index ($^\circ$C)")
    ax1.set_ylabel(r"$\sigma_{\Delta c}$ (m$\,$s$^{-1}$)")
    ax1.set_xlim(ATL3_XLIM)
    ax1.set_ylim(ylim)
    ax1.text(
        0.05, 0.95,
        f"0\u20131000 m\nR = {fr:.3f}\np = {fp:.2g}\nN = {len(fx)}",
        transform=ax1.transAxes, va="top", fontsize=fs(8),
        bbox=dict(boxstyle="round", fc="white", alpha=0.8),
    )
    # Shaded Niño/Niña thresholds with labels
    ax1.axvspan(0.4, ATL3_XLIM[1], color="red", alpha=0.08, zorder=0)
    ax1.axvspan(ATL3_XLIM[0], -0.4, color="blue", alpha=0.08, zorder=0)
    ax1.text(0.97, 0.03, r"Niño", transform=ax1.transAxes, ha="right", va="bottom",
             fontsize=fs(7), color="red", alpha=0.6)
    ax1.text(0.03, 0.03, r"Niña", transform=ax1.transAxes, ha="left", va="bottom",
             fontsize=fs(7), color="blue", alpha=0.6)

    # Right: ATL3-restricted
    if ax_vals is not None:
        sc2 = ax2.scatter(ax_vals, ay_vals, c=a_years, cmap="viridis", s=18, edgecolors="none", alpha=0.8)
        ax2.plot(reg_x, aslope * reg_x + aint, "r-", lw=1.5)
        ax2.text(
            0.05, 0.95,
            f"0\u20131000 m (ATL3 \u00b13\u00b0)\nR = {ar:.3f}\np = {ap:.2g}\nN = {len(ax_vals)}",
            transform=ax2.transAxes, va="top", fontsize=fs(8),
            bbox=dict(boxstyle="round", fc="white", alpha=0.8),
        )
    ax2.set_title(r"ATL3 region ($\pm$3$^\circ$ lat)", fontsize=fs(9))
    ax2.set_xlabel(r"ATL3 Index ($^\circ$C)")
    ax2.set_xlim(ATL3_XLIM)
    ax2.set_ylim(ylim)
    # Shaded Niño/Niña thresholds with labels
    ax2.axvspan(0.4, ATL3_XLIM[1], color="red", alpha=0.08, zorder=0)
    ax2.axvspan(ATL3_XLIM[0], -0.4, color="blue", alpha=0.08, zorder=0)
    ax2.text(0.97, 0.03, r"Niño", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=fs(7), color="red", alpha=0.6)
    ax2.text(0.03, 0.03, r"Niña", transform=ax2.transAxes, ha="left", va="bottom",
             fontsize=fs(7), color="blue", alpha=0.6)

    # Shared colorbar
    cbar = fig.colorbar(sc1, ax=[ax1, ax2], shrink=0.85, pad=0.02)
    cbar.set_label("Year")

    fig.subplots_adjust(left=0.08, right=0.88, wspace=0.08)
    save_fig(fig, "atl3_domain_comparison_0to1000m")
    plt.close(fig)

    print(f"    Full domain  0-1000m: R={fr:.3f}, P={fp:.3g}")
    if ax_vals is not None:
        print(f"    ATL3 ±3°     0-1000m: R={ar:.3f}, P={ap:.3g}")


def _load_csv_monthly_from_path(csv_path: Path) -> pd.Series | None:
    """Load a CSV file by path (not by depth_key dict lookup)."""
    if not csv_path.exists():
        print(f"  ⚠  CSV not found: {csv_path}")
        return None
    df = pd.read_csv(csv_path)
    df["day"] = pd.to_datetime(df["day"])
    daily = df.set_index("day")["std"]
    monthly = daily.resample("ME").mean()
    monthly.index = monthly.index.to_period("M").to_timestamp()
    return monthly


# ---------------------------------------------------------------------------
# Figure 7: 4-column spatial snapshot – median & σ(ΔC) at several longitudes
# ---------------------------------------------------------------------------
_COMBINED_ZARR = Path(
    "sound_speed_1994_2021.zarr"
)


def fig_spatial_snapshot(ref_day_idx: int = 200, window: int = 28) -> None:
    """2×4 panel figure: median & σ of profile diffs across ATL3 longitudes.

    Computed on-the-fly from the combined zarr by coarsening to the ~1°
    grid (10 lat × 20 lon) used in the original analysis, then comparing
    each (comp_lat, comp_time) against the centre-latitude reference
    profile at four evenly-spaced longitudes.
    """
    import xarray as xr

    apply_style()
    if not _COMBINED_ZARR.exists():
        print("  ⚠  Combined zarr not found — skipping spatial snapshot")
        return

    ds = xr.open_zarr(str(_COMBINED_ZARR), consolidated=False)

    # Coarsen to ~1° (12×12 → 10 lat × 20 lon, boundary="trim")
    coarse = (
        ds["sound_speed"]
        .sel(depth=slice(0, 1000))
        .coarsen(latitude=12, longitude=12, boundary="trim")
        .mean()
    )

    lats = coarse.latitude.values  # ~10
    lons = coarse.longitude.values  # ~20
    n_lat = len(lats)
    ref_lat_idx = n_lat // 2
    lon_indices = np.linspace(0, len(lons) - 1, 4, dtype=int)

    t_lo = max(0, ref_day_idx - window)
    t_hi = min(coarse.sizes["time"], ref_day_idx + window + 1)

    # Load only the small temporal slab we need (fast)
    block = coarse.isel(time=slice(t_lo, t_hi)).values  # (T, D, lat, lon)
    ref_off = ref_day_idx - t_lo
    dt = np.arange(t_lo - ref_day_idx, t_hi - ref_day_idx)
    dlat = lats - lats[ref_lat_idx]

    # Compute per-longitude panels
    med_panels, std_panels, lon_labels = [], [], []
    for li in lon_indices:
        ref_prof = block[ref_off, :, ref_lat_idx, li]  # (D,)
        comp = block[:, :, :, li]                       # (T, D, lat)
        diff = ref_prof[None, :, None] - comp           # broadcast
        med_panels.append(np.median(diff, axis=1))      # (T, lat)
        std_panels.append(np.std(diff, axis=1))
        lon_labels.append(f"{lons[li]:.1f}")

    # ---- Plot with explicit colorbar axes on the right edge ----
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(JASA_DOUBLE_COL, JASA_DOUBLE_COL * 0.5))
    gs = gridspec.GridSpec(
        2, 5,
        width_ratios=[1, 1, 1, 1, 0.04],
        hspace=0.30, wspace=0.10,
        left=0.06, right=0.92, top=0.93, bottom=0.12,
    )
    axes = np.empty((2, 4), dtype=object)
    for r in range(2):
        for c in range(4):
            axes[r, c] = fig.add_subplot(
                gs[r, c],
                sharex=axes[0, 0] if (r, c) != (0, 0) else None,
                sharey=axes[0, 0] if (r, c) != (0, 0) else None,
            )
    cax0 = fig.add_subplot(gs[0, 4])
    cax1 = fig.add_subplot(gs[1, 4])

    im0 = im1 = None
    for col in range(4):
        ax0 = axes[0, col]
        im0 = ax0.imshow(
            med_panels[col].T, aspect="auto",
            extent=[dt[0], dt[-1], dlat[0], dlat[-1]],
            cmap="bwr", vmin=-2.5, vmax=2.5, origin="lower",
        )
        ax0.set_title(fr"$\Theta$ = {lon_labels[col]}")
        if col == 0:
            ax0.set_ylabel(r"$\Delta\lambda$")
        else:
            plt.setp(ax0.get_yticklabels(), visible=False)

        ax1 = axes[1, col]
        im1 = ax1.imshow(
            std_panels[col].T, aspect="auto",
            extent=[dt[0], dt[-1], dlat[0], dlat[-1]],
            cmap="inferno", vmin=0, vmax=3.0, origin="lower",
        )
        if col == 0:
            ax1.set_ylabel(r"$\Delta\lambda$")
        else:
            plt.setp(ax1.get_yticklabels(), visible=False)
        ax1.set_xlabel(r"$\Delta T$ (days)")
        # Hide x-tick labels on top row
        plt.setp(ax0.get_xticklabels(), visible=False)

    fig.colorbar(im0, cax=cax0, label=r"Median $\Delta c$ (m$\,$s$^{-1}$)")
    fig.colorbar(im1, cax=cax1, label=r"$\sigma_{\Delta c}$ (m$\,$s$^{-1}$)")

    save_fig(fig, "sound_speed_diff_stats_animation_frame")
    plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fig_time_series_with_atl3()
    fig_atl3_regression()
    fig_lag_correlation()
    print("Done – ATL3 analysis figures generated.")
