"""fig_lag_alignment.py - month-alignment demonstration for the ATL3 lag analysis.

Companion to test_latex/FIG6_LAG_INVESTIGATION.md (sections 8-10) and the paper
appendix "Month alignment in the lag analysis" (app:alignment). Supersedes
fig_lag_anchoring.py, whose "anchoring convention" framing was withdrawn: both
series entering Figure 6 are calendar-month means PAIRED BY CALENDAR MONTH, and
the lag analysis slides whole months, so the day-of-month on which either
monthly value is nominally stamped never enters the computation. There was no
alternative "anchoring convention" available; the thesis-era +1-month figure
was a data-alignment error in which sigma_dc values were binned under the
WRONG MONTH LABELS.

This script demonstrates exactly that, in three parts:

(a) INVARIANCE. From the raw daily series with its TRUE dates, build the
    monthly means with their true month labels, stamp both monthly series
    (sigma_dc and ATL3) at the month start, mid-month, and month end - each
    convention applied consistently to BOTH series - and re-run the lag
    correlation through the pipeline's own join. The three lag curves are
    asserted BIT-IDENTICAL (max |delta r| == 0.0, every band, every lag),
    under both join formulations:
      - the production join of fig_atl3_analysis.py / the legacy script
        (timestamps -> to_period("M") month labels -> index intersection,
        lag as a positional shift of the contiguous monthly ATL3 series);
      - the literal timestamp-intersection join on the stamped dates.
    Consistent stamping cancels identically because the day never enters
    the month join.

(b) MISASSIGNMENT MAP. Reconstruct the legacy pipeline's stamped calendar
    exactly as correlation_lag_analysis_csv_only.py (MARLIN2 e9a0404) built
    it: the CSV date column discarded, a contiguous daily index rebuilt as
    pd.date_range("1994-01-30", periods=N, freq="D") over the N=9889 rows
    (which include 26 duplicated 1-January rows), so the offset between true
    and stamped date starts at 29 days and grows by one day at each duplicate
    to 55 days by 2020. For every daily value, tabulate true month vs the
    month it was binned into; for every labelled monthly mean, tabulate its
    composition by true month (full table written to
    test_latex/fig6_investigation/legacy_month_misassignment.csv).
    The legacy join itself was BY MONTH LABEL (both monthly series converted
    to_period("M").to_timestamp() and joined by index intersection; lag as a
    positional shift of ATL3) - identical in form to the production join -
    so the re-stamp acted purely by relabelling values to the wrong months.

(c) TRANSLATION. The legacy lag curve equals the correct curve translated by
    +1 month BECAUSE of that relabelling: a pure label shift of the correct
    monthly series by +1 month reproduces r_correct(k-1) EXACTLY (asserted
    bit-identical), and the legacy reconstruction tracks that translated
    curve to within 0.03-0.04 (the residual is the 29->55-day drift blending
    toward +2 months late in the record). The legacy reconstruction also
    reproduces the thesis-era figure (0-5000 m minimum R=-0.294 at +1 vs
    -0.295 in the 2025 render).

Validation: the correct curve reproduces the published regressions at lag 0
(0-1000 m R=-0.328; 0-25 m R=-0.265) and the 0-25 m trio R=-0.279/-0.265/
-0.214 at k=-1/0/+1.

Figure (lag_alignment_demo.{pdf,png}, copied to BOTH test_latex/figures/ and
thesis-revised/figures/atlantic/): two panels, 0-1000 m band (the primary band
of Figure 6). Left: the three stamping conventions, bit-identical. Right: the
correct curve, the correct curve with its sigma_dc labels shifted +1 month,
and the legacy reconstruction.

Run:  MPLBACKEND=Agg .../MARLIN3/.venv/bin/python fig_lag_alignment.py
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import _style  # noqa: F401  (sets the thesis rc; paper_style overrides below)
from _style import WONG, OUTPUT_ATLANTIC, paper_style, pdf_to_png

# ---------------------------------------------------------------------------
# Paths and data
# ---------------------------------------------------------------------------
# CORRECTED-STORE OVERRIDE (2026-06-25, T/S-swap correction): ATL3_CSV_DIR
# repoints the sigma_dc spatial-diff CSV directory at the corrected-store
# pipeline output (figure_scripts/pipeline/data_corrected). The corrected CSVs
# carry the same daily/true-date convention as the legacy set, so the
# month-alignment demonstration is unchanged in form; only the sigma_dc
# magnitudes (and hence the lag-0 correlations) move to their corrected values.
# fig_atl3_band_structure.py and fig_sigma_dc_monthly.py import LEGACY_DIR from
# here, so the override propagates to them.
LEGACY_DIR = Path(
    os.environ.get(
        "ATL3_CSV_DIR",
        str(Path(__file__).resolve().parents[2] / "products" / "input"),
    )
)
_CORRECTED = True   # DEPOSIT: products/input holds the corrected CSVs
ATL3_FILE = LEGACY_DIR / "atl3index.txt"

# The legacy +1-month misassignment (parts b/c) is a historical property of the
# ORIGINAL 9889-row daily archive (26 duplicated 1-January rows, 29->55-day
# drift). The corrected pipeline CSVs are 9863-row deduped, so that drift cannot
# be reproduced from them; the legacy-bug reconstruction therefore always reads
# the original archive, while the "true"/corrected lag curve uses LEGACY_DIR.
LEGACY_ARCHIVE_DIR = Path(
    str(Path(__file__).resolve().parents[2] / "products" / "input")
)
# Original-archive filenames for the bands the legacy reconstruction needs
# (FIG_BAND 0-1000m for the misassignment map, plus the figure's right panel).
_LEGACY_FILES = {
    "0-25m":   "spatial_diff_stats_0to25m_coarsen_10x20.csv",
    "25-50m":  "spatial_diff_stats_25to50m_coarsen_10x20.csv",
    "0-50m":   "spatial_diff_stats_0to50m_coarsen_10x20.csv",
    "0-1000m": "spatial_diff_stats_0to1000m_coarsen_10x20.csv",
}


def load_legacy_archive_daily(band: str) -> pd.Series:
    """Daily sigma_dc from the ORIGINAL 9889-row archive (with its 26 duplicated
    1-January rows), used only to reproduce the historical legacy re-stamp."""
    df = pd.read_csv(LEGACY_ARCHIVE_DIR / _LEGACY_FILES[band])
    df["day"] = pd.to_datetime(df["day"])
    return df.set_index("day")["std"].sort_index()

BANDS = {
    "0-25m":   ("spatial_diff_stats_0to25m_coarsen_10x20.csv",   "0–25 m"),
    "25-50m":  ("spatial_diff_stats_25to50m_coarsen_10x20.csv",  "25–50 m"),
    "0-50m":   ("spatial_diff_stats_0to50m_coarsen_10x20.csv",   "0–50 m"),
    "0-1000m": ("spatial_diff_stats_0to1000m_coarsen_10x20.csv", "0–1000 m"),
    "0-5000m": ("spatial_diff_stats_0to5000m_coarsen_10x20.csv", "0–5000 m"),
}
# The corrected pipeline did not regenerate the full-column 0-5000 m band (it is
# used only for the thesis-era legacy-figure cross-check, not in the rendered
# figure, whose primary band is 0-1000 m). Drop it under the corrected override.
if _CORRECTED:
    BANDS.pop("0-5000m", None)
FIG_BAND = "0-1000m"  # the band Figure 6 emphasises as the primary result

PAPER_FIG_DIR = Path("/nonexistent")
THESIS_FIG_DIR = Path(
    "/nonexistent"
)
INVESTIGATION_DIR = Path(
    "/nonexistent"
)

MAX_LAG = 6
LAGS = list(range(-MAX_LAG, MAX_LAG + 1))
LEGACY_START = "1994-01-30"  # the transplanted windowed-analysis start date


# ---------------------------------------------------------------------------
# Series construction
# ---------------------------------------------------------------------------
def load_atl3_monthly() -> pd.Series:
    """ATL3 monthly index with month (Period) labels. Source rows are
    Year+Month only - no day-of-month exists in the source."""
    df = pd.read_csv(ATL3_FILE, sep=r"\s+")
    idx = pd.PeriodIndex(year=df["Year"], month=df["Month"], freq="M")
    s = pd.Series(df["ATL3"].values, index=idx)
    # the lag is applied as a positional shift, which requires contiguity
    assert (np.diff(idx.asi8) == 1).all(), "ATL3 monthly index not contiguous"
    return s


def load_sigma_daily(band: str) -> pd.Series:
    """Daily sigma_dc with its TRUE dates (sorted; the 26 duplicated
    1-January rows retained, as both real pipelines retain them)."""
    fn, _ = BANDS[band]
    df = pd.read_csv(LEGACY_DIR / fn)
    df["day"] = pd.to_datetime(df["day"])
    return df.set_index("day")["std"].sort_index()


def monthly_true(daily: pd.Series) -> pd.Series:
    """Calendar-month mean of the daily series under its TRUE dates, labelled
    by month (Period). Identical binning to _load_csv_monthly in
    fig_atl3_analysis.py (resample('ME').mean() then to_period('M'))."""
    m = daily.resample("ME").mean()
    m.index = m.index.to_period("M")
    return m


def monthly_legacy(daily: pd.Series) -> pd.Series:
    """The legacy pipeline's monthly series, reproduced exactly: dates
    discarded, contiguous daily index rebuilt from 1994-01-30, calendar-month
    mean of the MIS-STAMPED days, labelled by (wrong) month."""
    vals = daily.values  # sorted by true date, duplicates adjacent
    stamped = pd.Series(
        vals, index=pd.date_range(LEGACY_START, periods=len(vals), freq="D")
    )
    m = stamped.resample("ME").mean()
    m.index = m.index.to_period("M")
    return m


def stamp(monthly: pd.Series, how: str) -> pd.Series:
    """Attach a day-of-month stamp to a month-labelled monthly series:
    'start' = day 1 (the production convention), 'mid' = day 15,
    'end' = last day of the month."""
    if how == "start":
        idx = monthly.index.to_timestamp()
    elif how == "mid":
        idx = monthly.index.to_timestamp() + pd.Timedelta(days=14)
    elif how == "end":
        idx = monthly.index.to_timestamp(how="end").normalize()
    else:
        raise ValueError(how)
    return pd.Series(monthly.values, index=idx)


# ---------------------------------------------------------------------------
# The lag correlation, in the pipelines' own two (equivalent) formulations
# ---------------------------------------------------------------------------
def r_of_k_month_join(atl3_m: pd.Series, sigma_m: pd.Series):
    """The month-index join used (in timestamp form) by BOTH the production
    pipeline (fig_lag_correlation in fig_atl3_analysis.py) and the legacy
    script (create_correlation_lag_plots): both monthly series carry month
    labels; ATL3 is shifted by k positions (= k whole months on its
    contiguous monthly index); the pair set is the intersection of month
    labels. k > 0 pairs ATL3(m) with sigma(m+k): ATL3 leads."""
    r_vals, p_vals, n_vals = [], [], []
    for lag in LAGS:
        shifted = atl3_m.shift(lag)
        common = sigma_m.index.intersection(shifted.dropna().index)
        xv = shifted.loc[common].values
        yv = sigma_m.loc[common].values
        mask = ~(np.isnan(xv) | np.isnan(yv))
        n = int(mask.sum())
        if n < 10:
            r_vals.append(np.nan), p_vals.append(np.nan), n_vals.append(n)
            continue
        r, pv = sp_stats.pearsonr(xv[mask], yv[mask])
        r_vals.append(r), p_vals.append(pv), n_vals.append(n)
    return np.array(r_vals), np.array(p_vals), np.array(n_vals)


def r_of_k_timestamp_join(atl3_ts: pd.Series, sigma_ts: pd.Series):
    """The literal timestamp-intersection join (the production code path,
    where both series carry month-start timestamps). Used here to confirm
    the day-stamp invariance also holds for stamped-date intersection."""
    r_vals, p_vals, n_vals = [], [], []
    for lag in LAGS:
        shifted = atl3_ts.shift(lag)
        common = sigma_ts.index.intersection(shifted.dropna().index)
        xv = shifted.loc[common].values
        yv = sigma_ts.loc[common].values
        mask = ~(np.isnan(xv) | np.isnan(yv))
        n = int(mask.sum())
        if n < 10:
            r_vals.append(np.nan), p_vals.append(np.nan), n_vals.append(n)
            continue
        r, pv = sp_stats.pearsonr(xv[mask], yv[mask])
        r_vals.append(r), p_vals.append(pv), n_vals.append(n)
    return np.array(r_vals), np.array(p_vals), np.array(n_vals)


def identical(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(a, b, equal_nan=True)


# ---------------------------------------------------------------------------
# (b) The misassignment map
# ---------------------------------------------------------------------------
def misassignment_map(daily: pd.Series) -> pd.DataFrame:
    """Row-by-row reconstruction of the legacy re-stamp. Returns the per-row
    table and prints/writes the month-level composition table. The map is
    identical for every band (all CSVs share the same date column)."""
    true_dates = daily.index
    stamped = pd.date_range(LEGACY_START, periods=len(daily), freq="D")
    off_days = (stamped - true_dates).days
    months_off = (stamped.year * 12 + stamped.month) - (
        true_dates.year * 12 + true_dates.month
    )
    rows = pd.DataFrame(
        {
            "true_date": true_dates,
            "stamped_date": stamped,
            "offset_days": off_days,
            "months_off": months_off,
            "true_month": true_dates.to_period("M"),
            "stamped_month": stamped.to_period("M"),
        }
    )

    n_dup = int(true_dates.duplicated().sum())
    print("\n== (b) misassignment map: the legacy re-stamped calendar ==")
    print(f"rows {len(rows)}, duplicated true dates {n_dup}, "
          f"offset {off_days.min()} -> {off_days.max()} days")
    assert off_days.min() == 29 and off_days.max() == 55
    assert n_dup == 26
    # offset increments exactly at the duplicated rows
    inc_at = np.flatnonzero(np.diff(off_days) == 1) + 1
    assert len(inc_at) == 26 and (np.diff(off_days) >= 0).all()
    dup_pos = np.flatnonzero(true_dates.duplicated())
    assert (inc_at == dup_pos).all(), "offset steps not at the duplicate rows"

    wrong = rows[rows.months_off > 0]
    by_off = rows.months_off.value_counts().sort_index()
    print(f"daily values binned into the WRONG month: {len(wrong)}/{len(rows)} "
          f"({100 * len(wrong) / len(rows):.1f}%)")
    for off, cnt in by_off.items():
        print(f"  binned {off:+d} month(s) late: {cnt} values")

    # month-level: composition of every labelled monthly mean by true month
    comp = (
        rows.groupby("stamped_month")
        .apply(
            lambda g: pd.Series(
                {
                    "n_days": len(g),
                    "n_from_label_month": int((g.months_off == 0).sum()),
                    "n_from_prev_month": int((g.months_off == 1).sum()),
                    "n_from_prev2_month": int((g.months_off == 2).sum()),
                    "majority_months_off": int(g.months_off.mode().iloc[0]),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    comp["frac_wrong_month"] = 1.0 - comp.n_from_label_month / comp.n_days
    n_lab = len(comp)
    maj1 = int((comp.majority_months_off == 1).sum())
    maj2 = int((comp.majority_months_off == 2).sum())
    maj0 = int((comp.majority_months_off == 0).sum())
    pure_prev = int(
        ((comp.n_from_prev_month + comp.n_from_prev2_month) == comp.n_days).sum()
    )
    print(f"labelled monthly means: {n_lab}; majority of days from the "
          f"label's own month: {maj0}; from the PREVIOUS month: {maj1}; "
          f"from TWO months before: {maj2}")
    print(f"labelled means containing NO day of their own month: {pure_prev}")

    # majority-offset transitions along the record
    trans = comp.loc[
        comp.majority_months_off.ne(comp.majority_months_off.shift()),
        ["stamped_month", "majority_months_off"],
    ]
    print("majority-offset transitions (label month: majority offset):")
    for _, t in trans.iterrows():
        print(f"  {t.stamped_month}: +{t.majority_months_off}")

    # boundary crossings of the day offset (one step per duplicated 1 January)
    steps = rows.iloc[inc_at][["true_date", "offset_days"]]
    print("offset growth (one day per duplicated 1-January row):")
    print("  " + ", ".join(
        f"{d.year}:{o}" for d, o in zip(steps.true_date, steps.offset_days)
    ))

    out_csv = INVESTIGATION_DIR / "legacy_month_misassignment.csv"
    comp.to_csv(out_csv, index=False)
    print(f"full per-label composition table -> {out_csv}")
    return rows, comp


# ---------------------------------------------------------------------------
def main() -> None:
    atl3_m = load_atl3_monthly()

    # ---- (a) invariance: three day-stamp conventions, both joins ---------
    print("== (a) invariance: month-start / mid-month / month-end stamps ==")
    results = {}  # (band, scheme) -> (r, p, n)
    for band in BANDS:
        sig_m = monthly_true(load_sigma_daily(band))
        r_true = r_of_k_month_join(atl3_m, sig_m)
        results[(band, "true")] = r_true

        # stamp both series under each convention, run BOTH join forms
        for conv in ("start", "mid", "end"):
            atl3_ts = stamp(atl3_m, conv)
            sig_ts = stamp(sig_m, conv)
            # literal timestamp-intersection join on the stamped dates
            r_ts = r_of_k_timestamp_join(atl3_ts, sig_ts)
            # month-index join after stripping the stamp back to its month
            atl3_back = pd.Series(atl3_ts.values, index=atl3_ts.index.to_period("M"))
            sig_back = pd.Series(sig_ts.values, index=sig_ts.index.to_period("M"))
            r_pj = r_of_k_month_join(atl3_back, sig_back)
            for tag, (r, p, n) in (("ts", r_ts), ("pj", r_pj)):
                assert identical(r, r_true[0]) and identical(p, r_true[1]), (
                    f"{band} {conv} {tag}: differs from true-label curve"
                )
        print(f"  {band:>8}: all 6 stamped recomputations (3 conventions x 2 "
              f"join forms) bit-identical to the month-label curve "
              f"(max |dr| = 0.0)")

    k0 = LAGS.index(0)
    # Lag-0 / trio values reproduced. The corrected store (T/S-swap fix) moves
    # the magnitudes; the swapped (published) values are kept for the legacy set.
    r1000 = results[("0-1000m", "true")][0]
    r25, p25, n25 = results[("0-25m", "true")]
    if _CORRECTED:
        assert round(r1000[k0], 3) == -0.342, f"0-1000m lag0 {r1000[k0]:.4f}"
        assert round(r25[k0], 3) == -0.286, f"0-25m lag0 {r25[k0]:.4f}"
        assert round(r25[k0 - 1], 3) == -0.303 and round(r25[k0 + 1], 3) == -0.237
        assert p25[k0 + 1] < 2.0e-5
    else:
        assert round(r1000[k0], 3) == -0.328, f"0-1000m lag0 {r1000[k0]:.4f}"
        assert round(r25[k0], 3) == -0.265, f"0-25m lag0 {r25[k0]:.4f}"
        assert round(r25[k0 - 1], 3) == -0.279 and round(r25[k0 + 1], 3) == -0.214
        assert round(p25[k0 + 1], 5) == round(1.0e-4, 5) or p25[k0 + 1] < 1.1e-4

    # ---- (b) misassignment map (historical: the ORIGINAL 9889-row archive) -
    rows, comp = misassignment_map(load_legacy_archive_daily(FIG_BAND))

    # ---- (c) translation: legacy == correct relabelled +1 (+ drift) ------
    # The "true" curve is the corrected series (LEGACY_DIR); the "legacy"
    # reconstruction is the historical bug on the ORIGINAL archive.
    print("\n== (c) the legacy curve as a +1-month relabelling ==")
    for band in BANDS:
        sig_m = monthly_true(load_sigma_daily(band))
        r_true, p_true, _ = results[(band, "true")]

        # pure relabelling: identical values, labels shifted +1 month
        relab = pd.Series(sig_m.values, index=sig_m.index + 1)
        r_rel, p_rel, _ = r_of_k_month_join(atl3_m, relab)
        results[(band, "relab")] = (r_rel, p_rel, None)
        # r_relab(k) must equal r_true(k-1) EXACTLY where both are defined
        assert identical(r_rel[1:], r_true[:-1]) and identical(
            p_rel[1:], p_true[:-1]
        ), f"{band}: pure relabelling is not an exact +1 translation"

        # the legacy pipeline reproduced (on the original archive that carries
        # the duplicated-row drift the legacy re-stamp depended on). The
        # residual is checked against the SAME archive's +1 relabelling, so the
        # T/S-swap magnitude difference does not enter (the legacy bug is a
        # date-labelling property, independent of the sound-speed correction).
        legacy_daily = (load_legacy_archive_daily(band) if band in _LEGACY_FILES
                        else load_sigma_daily(band))
        leg_true_m = monthly_true(legacy_daily)
        leg_relab = pd.Series(leg_true_m.values, index=leg_true_m.index + 1)
        r_leg_rel, _, _ = r_of_k_month_join(atl3_m, leg_relab)
        r_leg, p_leg, _ = r_of_k_month_join(atl3_m, monthly_legacy(legacy_daily))
        results[(band, "legacy")] = (r_leg, p_leg, None)
        resid = np.nanmax(np.abs(r_leg - r_leg_rel))
        amin_t = LAGS[int(np.nanargmin(r_true))]
        amin_l = LAGS[int(np.nanargmin(r_leg))]
        print(f"  {band:>8}: argmin {amin_t:+d} -> {amin_l:+d}; "
              f"max |r_legacy - r_relabelled| = {resid:.3f} "
              f"(pure +1 translation is exact; residual = 29->55-day drift)")
        assert resid < 0.05

    # thesis-era reproduction: 0-5000 m minimum -0.294/-0.295 at +1 (swapped
    # set only; the corrected pipeline did not regenerate the 0-5000 m band).
    if "0-5000m" in BANDS:
        r_leg5000 = results[("0-5000m", "legacy")][0]
        assert LAGS[int(np.nanargmin(r_leg5000))] == 1
        assert round(float(np.nanmin(r_leg5000)), 3) in (-0.294, -0.295)
        print(f"  thesis-era figure reproduced: 0-5000 m legacy minimum "
              f"{np.nanmin(r_leg5000):.3f} at +1 (era-3 render: -0.295)")

    # ---- printed truth table (markdown, for FIG6_LAG_INVESTIGATION.md) ----
    print("\n== r(k) by pipeline (k>0: ATL3 leads sigma_dc) ==")
    header = "| band | series | " + " | ".join(f"k={k:+d}" for k in LAGS) + " | argmin |"
    print(header)
    print("|" + "---|" * (len(LAGS) + 3))
    for band in BANDS:
        for scheme, name in [
            ("true", "correct labels (any consistent stamp)"),
            ("legacy", "legacy mis-labelled"),
        ]:
            r = results[(band, scheme)][0]
            cells = " | ".join(f"{v:.3f}" for v in r)
            amin = LAGS[int(np.nanargmin(r))]
            print(f"| {band} | {name} | {cells} | {amin:+d} |")

    print("\n== key values for the text ==")
    for band in ["0-25m", "25-50m", "0-50m", "0-1000m"]:
        r, p, n = results[(band, "true")]
        for k in (-1, 0, 1):
            i = LAGS.index(k)
            print(f"  {band:>8} k={k:+d}: R={r[i]:.3f} p={p[i]:.2e} n={n[i]}")

    # ---- figure ------------------------------------------------------------
    W = paper_style("full")
    fig, axes = plt.subplots(
        1, 2, figsize=(W, 3.05), sharey=True,
        gridspec_kw=dict(left=0.085, right=0.985, top=0.90, bottom=0.16,
                         wspace=0.06),
    )
    r_true, p_true, n_true = results[(FIG_BAND, "true")]
    r_leg = results[(FIG_BAND, "legacy")][0]
    r_rel = results[(FIG_BAND, "relab")][0]
    r_crit = 1.96 / np.sqrt(n_true[k0])

    for ax in axes:
        ax.axhspan(-r_crit, r_crit, color="0.88", zorder=0)
        ax.axhline(0, color="gray", lw=0.5, ls="--", zorder=1)
        ax.axvline(0, color="gray", lw=0.5, ls="--", alpha=0.5, zorder=1)
        ax.set_xlim(-MAX_LAG - 0.5, MAX_LAG + 0.5)
        ax.set_xticks(range(-MAX_LAG, MAX_LAG + 1, 2))
        ax.set_ylim(-0.42, 0.30)

    # left: the three stamping conventions (bit-identical)
    ax = axes[0]
    ax.plot(LAGS, r_true, "-o", color=WONG["blue"], lw=1.4, ms=4.5, zorder=4,
            label="month-start stamps")
    ax.plot(LAGS, r_true, "o", mfc="none", mec="black", mew=0.9, ms=8.5,
            ls="None", zorder=5, label="mid-month stamps")
    ax.plot(LAGS, r_true, "+", color=WONG["vermilion"], mew=1.1, ms=10.5,
            ls="None", zorder=6, label="month-end stamps")
    ax.set_title("Consistent day stamps: identical", fontsize=10)
    ax.set_ylabel("Pearson correlation $R$")
    ax.legend(loc="upper left", frameon=False, fontsize=8,
              handletextpad=0.4, borderaxespad=0.3, labelspacing=0.25)
    ax.text(0.97, 0.03, "max $|\\Delta R| = 0$ (bit-identical)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)

    # right: correct vs legacy (the +1-month relabelling)
    ax = axes[1]
    ax.plot(LAGS, r_true, "-o", color=WONG["blue"], lw=1.4, ms=4.5, zorder=4,
            label="correct month labels")
    ax.plot(LAGS, r_rel, ls=(0, (1, 1.2)), color="black", lw=1.3, zorder=3,
            label="labels shifted $+1$ month (exact)")
    ax.plot(LAGS, r_leg, marker="^", color=WONG["vermilion"], lw=1.0, ms=4.5,
            ls=(0, (4, 2)), zorder=5,
            label="legacy re-stamped calendar")
    # arrow marking the +1-month translation of the minimum
    ymin_t = float(np.nanmin(r_true))
    ax.annotate(
        "", xy=(1.0, ymin_t - 0.04), xytext=(0.0, ymin_t - 0.04),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
    )
    ax.text(1.45, ymin_t - 0.04, "+1 month", ha="left", va="center", fontsize=8)
    ax.set_title("Legacy mis-labelled calendar", fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8,
              handletextpad=0.4, borderaxespad=0.3, labelspacing=0.25)

    fig.supxlabel("Lag $k$ (months; $k>0$: ATL3 leads $\\sigma_{\\Delta c}$)",
                  fontsize=10, y=0.015)

    out_pdf = OUTPUT_ATLANTIC / "lag_alignment_demo.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    out_png = pdf_to_png(out_pdf, dpi=300)

    for dest in (PAPER_FIG_DIR, THESIS_FIG_DIR):
        shutil.copy2(out_pdf, dest / out_pdf.name)
        if out_png is not None:
            shutil.copy2(out_png, dest / out_png.name)
    print(f"\nSaved {out_pdf} and copied to {PAPER_FIG_DIR} and {THESIS_FIG_DIR}")


if __name__ == "__main__":
    main()
