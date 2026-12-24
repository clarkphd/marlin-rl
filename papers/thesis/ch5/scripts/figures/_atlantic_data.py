"""Shared data loaders for the Atlantic (Chapter 3) figures.

All loaders return real data from
  dev/ssp_investigation/follow_up_work/
which holds the published Chapter 3 analyses.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "products" / "input"   # DEPOSIT default; ATL3_DATA_ROOT overrides
# CORRECTED-RERUN OVERRIDE (2026-06-12, T/S-swap correction pipeline):
# ATL3_DATA_ROOT redirects the input-side CSV root to a directory of
# CORRECTED-store band CSVs (same filenames). atl3index.txt is copied there by
# the pipeline so all loaders keep working. Unset, behaviour is unchanged.
import os as _os
if "ATL3_DATA_ROOT" in _os.environ:
    ROOT = Path(_os.environ["ATL3_DATA_ROOT"])
    print(f"[_atlantic_data] ROOT override: {ROOT}", flush=True)
ATL3 = ROOT / "atl3index.txt"
SPATIAL_FMT = "spatial_diff_stats_{band}_coarsen_10x20.csv"
DEPTH_BANDS = ["0to25m", "25to50m", "50to100m", "100to200m", "200to400m", "0to1000m"]
V9_REGRESSION = ROOT / "v9_regression_stats.csv"
V9_PER_MONTH = ROOT / "mechanism_v9_per_month.csv"
V9_PER_SAMPLE = ROOT / "mechanism_v9_per_sample.csv"
MECHANISM_REG = ROOT / "mechanism_regression_stats.csv"
DEPTH_CORR = ROOT / "depth_correlation_coefficients.csv"
RANGE_DEP_SUMMARY = ROOT / "range_dep_validation_summary.csv"
RANGE_DEP_SAMPLES = ROOT / "range_dep_validation_samples.csv"
REGIME_HIST = ROOT / "regime_histogram_stats.csv"


@lru_cache(maxsize=1)
def load_atl3() -> pd.DataFrame:
    """ATL3 index 1950-present, monthly."""
    df = pd.read_csv(ATL3, sep=r"\s+")
    return df


@lru_cache(maxsize=8)
def load_spatial_band(band: str) -> pd.DataFrame:
    """Per-day σ_Δc within a depth band; date column is 'day'."""
    df = pd.read_csv(ROOT / SPATIAL_FMT.format(band=band))
    df["day"] = pd.to_datetime(df["day"])
    df["year"] = df["day"].dt.year
    df["month"] = df["day"].dt.month
    return df


def monthly_sigma_dc(band: str) -> pd.DataFrame:
    """Aggregate σ_Δc to monthly mean; merge with ATL3 index."""
    df = load_spatial_band(band)
    atl3 = load_atl3()
    monthly = df.groupby(["year", "month"], as_index=False)["std"].mean()
    monthly.rename(columns={"std": "sigma_dc"}, inplace=True)
    # Restrict to 1994-2021 for thesis window
    monthly = monthly[(monthly["year"] >= 1994) & (monthly["year"] <= 2021)]
    monthly = monthly.merge(atl3[["Year", "Month", "ATL3"]],
                            left_on=["year", "month"], right_on=["Year", "Month"])
    return monthly


def regime_class(atl3_value: float, thr: float = 0.4) -> str:
    if atl3_value <= -thr:
        return "Nina"
    elif atl3_value >= thr:
        return "Nino"
    else:
        return "Normal"


def add_regime(df: pd.DataFrame, thr: float = 0.4) -> pd.DataFrame:
    df = df.copy()
    df["regime"] = df["ATL3"].apply(lambda v: regime_class(v, thr))
    return df


@lru_cache(maxsize=1)
def load_v9_per_month() -> pd.DataFrame:
    return pd.read_csv(V9_PER_MONTH)


@lru_cache(maxsize=1)
def load_v9_per_sample() -> pd.DataFrame:
    return pd.read_csv(V9_PER_SAMPLE)


@lru_cache(maxsize=1)
def load_v9_regression() -> pd.DataFrame:
    return pd.read_csv(V9_REGRESSION)


@lru_cache(maxsize=1)
def load_mechanism_regression() -> pd.DataFrame:
    return pd.read_csv(MECHANISM_REG)


@lru_cache(maxsize=1)
def load_depth_corr() -> pd.DataFrame:
    return pd.read_csv(DEPTH_CORR)


@lru_cache(maxsize=1)
def load_regime_hist() -> pd.DataFrame:
    return pd.read_csv(REGIME_HIST)


if __name__ == "__main__":
    for band in DEPTH_BANDS:
        df = load_spatial_band(band)
        print(f"  {band}: {len(df)} days, mean σ = {df['std'].mean():.3f}")
    print("\nATL3 head:")
    print(load_atl3().head())
    print("\nMonthly 0-1000m + ATL3:")
    m = monthly_sigma_dc("0to1000m")
    m = add_regime(m)
    print(m.head())
    print(f"  n={len(m)}, regimes: {m['regime'].value_counts().to_dict()}")
