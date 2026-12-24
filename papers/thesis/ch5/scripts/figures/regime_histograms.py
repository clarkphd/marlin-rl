"""regime_histograms.py — distributions of monthly σ(Δc) stratified by ATL3 regime.

Task 2 of SUPERVISOR_FEEDBACK_TASKS.md:
  Niña   : ATL3 ≤ −0.4 °C
  neutral: −0.4 < ATL3 < +0.4 °C
  Niño   : ATL3 ≥ +0.4 °C

Produces one figure with ONE PANEL PER DEPTH INTERVAL (an
overlaid version read as a single bimodal distribution). Panels: the six 0–1000 m sub-intervals plus the pooled
0–1000 m column, on ONE shared x and y scale, three KDEs per panel
(Niña / neutral / Niño) with a median rule per regime. The 1000–4000 m
interval is excluded with the rest of the input-side deep analysis.
Colours match the red/blue ATL3-shading used in the scatter figure. Writes
an adjacent CSV with the per-band sample counts, medians, and IQRs.

Paths mirror `fig_atl3_analysis.py` so the figure is built on the same monthly
resample of the CSV `std` column that underlies the regression figure.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Re-use the thesis figure-style module from fig_atl3_analysis neighbours.
FIG_DIR = Path(__file__).resolve().parent   # DEPOSIT: fig_style.py is alongside
sys.path.insert(0, str(FIG_DIR))
from fig_style import fs, JASA_DOUBLE_COL, apply_style, save_fig  # noqa: E402

# CORRECTED-STORE OVERRIDE (2026-06-25, T/S-swap correction): ATL3_CSV_DIR
# repoints the sigma_dc CSV directory at the corrected-store pipeline output
# (thesis-revised/figure_scripts/pipeline/data_corrected); same daily/true-date
# convention, only the magnitudes move. ATL3_FILE follows the same directory.
LEGACY = Path(os.environ.get("ATL3_CSV_DIR", str(Path(__file__).resolve().parents[2] / "products" / "input")))
ATL3_FILE = LEGACY / "atl3index.txt"

# Panel order: six sub-intervals shallow-to-deep, then the pooled column.
BANDS: list[tuple[str, str]] = [
    ("0–25 m", "0to25m"),
    ("25–50 m", "25to50m"),
    ("50–100 m", "50to100m"),
    ("100–200 m", "100to200m"),
    ("200–400 m", "200to400m"),
    ("400–1000 m", "400to1000m"),
    ("0–1000 m", "0to1000m"),   # "(pooled)" dropped (6 Sep 2026): a label the paper never explains; the whole column is named by its range like the others
]


def band_csv(stub: str) -> Path:
    return LEGACY / f"spatial_diff_stats_{stub}_coarsen_10x20.csv"

# Regime thresholds — Lübbecke & McPhaden (2017), reused by existing paper figs.
THR = 0.4  # °C

REGIMES = ("Nina", "Normal", "Nino")
# Short legend labels only; the thresholds, counts, and medians live in the
# figure caption (moved out of the legend 2026-07-01).
REGIME_LABEL = {
    "Nina": "Niña (cold)",
    "Normal": "Neutral",  # capitalised to match the propagation-figure legends
    "Nino": "Niño (warm)",
}
# Distinct linestyle per regime so the three step outlines stay legible where
# they overlap (redundant with colour, and colour-blind safe).
REGIME_LS = {"Nina": "-", "Normal": "--", "Nino": ":"}
REGIME_LATEX = {
    "Nina": "Niña (ATL3 ≤ −0.4)",
    "Normal": "neutral (|ATL3| < 0.4)",
    "Nino": "Niño (ATL3 ≥ +0.4)",
}
REGIME_COLOR = {
    "Nina":   "#2E86AB",  # cool (blue) – matches atl3regression shading
    "Normal": "#6C757D",  # neutral grey
    "Nino":   "#E74C3C",  # warm (red)  – matches atl3regression shading
}


def load_atl3_monthly() -> pd.Series:
    df = pd.read_csv(ATL3_FILE, sep=r"\s+")
    idx = pd.to_datetime(df[["Year", "Month"]].assign(DAY=1))
    s = pd.Series(df["ATL3"].values, index=idx).sort_index()
    s.index = s.index.to_period("M").to_timestamp()
    return s


def load_monthly_sigma(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path)
    df["day"] = pd.to_datetime(df["day"])
    daily = df.set_index("day")["std"].sort_index()
    monthly = daily.resample("ME").mean()
    monthly.index = monthly.index.to_period("M").to_timestamp()
    return monthly


def classify_regime(atl3: pd.Series) -> pd.Series:
    out = pd.Series(index=atl3.index, dtype=object)
    out[atl3 <= -THR] = "Nina"
    out[(atl3 > -THR) & (atl3 < THR)] = "Normal"
    out[atl3 >= THR] = "Nino"
    return out


def regime_stats(sigma_by_regime: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for reg in REGIMES:
        v = sigma_by_regime[reg]
        rows.append({
            "regime": reg,
            "n_months": int(v.size),
            "median": float(np.median(v)) if v.size else np.nan,
            "q25": float(np.percentile(v, 25)) if v.size else np.nan,
            "q75": float(np.percentile(v, 75)) if v.size else np.nan,
            "mean": float(np.mean(v)) if v.size else np.nan,
            "std": float(np.std(v, ddof=1)) if v.size > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def partition(sigma_monthly: pd.Series, regime: pd.Series) -> dict[str, np.ndarray]:
    common = sigma_monthly.index.intersection(regime.index)
    sigma = sigma_monthly.loc[common]
    reg = regime.loc[common]
    out = {}
    for r in REGIMES:
        v = sigma[reg == r].values
        v = v[~np.isnan(v)]
        out[r] = v
    return out


def _band_span(kdes: dict, data: dict[str, np.ndarray]) -> tuple[float, float]:
    """KDE support span for one band: probe the data extent +-4 kernel
    bandwidths and keep where any regime's density exceeds 0.5 % of the band
    peak, so every curve decays visibly to ~0 without dead space."""
    bw_max = max(float(np.sqrt(k.covariance[0, 0])) for k in kdes.values())
    lo = max(min(float(v.min()) for v in data.values()) - 4.0 * bw_max, 0.0)
    hi = max(float(v.max()) for v in data.values()) + 4.0 * bw_max
    probe = np.linspace(lo, hi, 800)
    dens = np.max([kdes[reg](probe) for reg in REGIMES], axis=0)
    keep = probe[dens > 0.005 * float(dens.max())]
    pad = 0.02 * (float(keep[-1]) - float(keep[0]))
    return max(float(keep[0]) - pad, 0.0), float(keep[-1]) + pad


def main() -> None:
    apply_style()
    atl3 = load_atl3_monthly()
    regime = classify_regime(atl3)

    # Load every band, fit the KDEs, and find the GLOBAL x and y extents so
    # all panels share one scale.
    panels = []
    x_hi_global, y_max_global = 0.0, 0.0
    stats_rows = []
    for band_label, stub in BANDS:
        part = partition(load_monthly_sigma(band_csv(stub)), regime)
        kdes = {reg: stats.gaussian_kde(part[reg]) for reg in REGIMES}
        x0, x1 = _band_span(kdes, part)
        probe = np.linspace(x0, x1, 400)
        y_max = max(float(kdes[reg](probe).max()) for reg in REGIMES)
        x_hi_global = max(x_hi_global, x1)
        y_max_global = max(y_max_global, y_max)
        panels.append((band_label, part, kdes, x0, x1))
        df = regime_stats(part)
        df.insert(0, "depth_band", stub)
        stats_rows.append(df)

    stats_df = pd.concat(stats_rows, ignore_index=True)
    out_csv = LEGACY / "regime_histogram_stats.csv"
    stats_df.to_csv(out_csv, index=False, float_format="%.4f")
    print(f"Saved regime stats → {out_csv}")
    print(stats_df.to_string(index=False))

    # 4 rows x 2 columns, shared x and y; the eighth slot carries the legend.
    fig, axes = plt.subplots(
        4, 2, figsize=(JASA_DOUBLE_COL, JASA_DOUBLE_COL * 0.95),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.14, "wspace": 0.06},
    )
    axf = axes.ravel()
    for ax, (band_label, part, kdes, x0, x1) in zip(axf, panels):
        x_grid = np.linspace(x0, x1, 400)
        for reg in REGIMES:
            ax.plot(x_grid, kdes[reg](x_grid), color=REGIME_COLOR[reg],
                    linestyle=REGIME_LS[reg], linewidth=1.5)
            med = float(np.median(part[reg]))
            ax.plot([med, med], [0.0, float(kdes[reg](med)[0])],
                    color=REGIME_COLOR[reg], ls="-", lw=0.9, alpha=0.7)
        ax.text(0.97, 0.94, band_label, transform=ax.transAxes,
                ha="right", va="top", fontsize=fs(8), color="0.2")
        ax.grid(True, alpha=0.25)

    # One shared scale for every panel.
    axf[0].set_xlim(0.0, x_hi_global * 1.02)
    axf[0].set_ylim(0.0, y_max_global * 1.12)
    axes[3, 0].set_xlabel(r"$\overline{\overline{\sigma}}^{(C)}$ (m$\,$s$^{-1}$)", fontsize=fs(8))
    # One shared y label (5 Sep 2026): at 13 pt a per-panel label overran
    # the neighbouring rows.
    fig.supylabel("Probability density", fontsize=fs(8), x=0.01)
    # The legend occupies the slot beside the pooled panel, so the panel
    # above it (400--1000 m) carries its own x tick labels; the axis label
    # lives on the bottom-left panel only (a label here would sit on the
    # legend).
    axes[2, 1].xaxis.set_tick_params(labelbottom=True)

    # Legend in the unused eighth slot, regime entries only.
    ax_leg = axf[len(panels)]
    ax_leg.axis("off")
    for reg in REGIMES:
        ax_leg.plot([], [], color=REGIME_COLOR[reg], linestyle=REGIME_LS[reg],
                    linewidth=1.8, label=REGIME_LABEL[reg])
    ax_leg.legend(loc="center", frameon=False, fontsize=fs(9.5), handlelength=2.4)

    fig.tight_layout()
    save_fig(fig, "regime_variability_histograms")


if __name__ == "__main__":
    main()
