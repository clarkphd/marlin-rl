#!/usr/bin/env python3
"""Numbers added for the Ocean Science version in answer to the JASA-14754
reviews (small adjustments only; the submitted analysis is unchanged).

* Correlations: Pearson R with P and a 95 % Fisher-z interval at the effective
  sample size of the two serially correlated monthly series, general form of
  Bretherton et al. (1999), n_eff = n / (1 + 2 sum_{k=1}^{24} r_x(k) r_y(k)):
  the estimator of _pearson_neff_p in MARLIN3 .../fig_atl3_analysis.py, which
  also sets the markers of Figs 5-6 when ATL3_FIG_PNEFF=1.
* Regime medians: 95 % intervals from a moving-block bootstrap of the monthly
  series (blocks of 9 months, 10,000 resamples, seed 1).
* Seasonal share: variance of the calendar-month means over the total variance.

Input: the shipped products of github.com/clarkphd/atl3-sound-speed-propagation.
Run:   python revision_stats.py [path/to/atl3-sound-speed-propagation]
"""
import math, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as sps

REPO = Path(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else Path(__file__).resolve().parent
INP = Path(os.environ.get("MARLIN_ATL3_REPO", REPO)).expanduser() / "products" / "input"
KMAX, BLOCK, NBOOT, SEED = 24, 9, 10_000, 1

atl3 = pd.read_csv(INP / "atl3index.txt", sep=r"\s+").rename(columns={"Year": "year", "Month": "month"})

def monthly(band):
    d = pd.read_csv(INP / f"spatial_diff_stats_{band}_coarsen_10x20.csv", parse_dates=["day"])
    d["year"], d["month"] = d.day.dt.year, d.day.dt.month
    m = d.groupby(["year", "month"], as_index=False)["std"].mean().merge(atl3[["year", "month", "ATL3"]], on=["year", "month"])
    m = m[(m.year * 100 + m.month >= 199401) & (m.year * 100 + m.month <= 202101)].reset_index(drop=True)
    m["regime"] = np.select([m.ATL3 <= -0.4, m.ATL3 >= 0.4], ["cold", "warm"], "neutral")
    return m

def acf(x, kmax):
    x = np.asarray(x, float) - np.mean(x); v = np.sum(x * x)
    return np.array([np.sum(x[k:] * x[:-k]) / v for k in range(1, kmax + 1)])

def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
    r = float(np.corrcoef(x, y)[0, 1])
    ne = min(n, n / (1 + 2 * float(np.sum(acf(x, KMAX) * acf(y, KMAX)))))
    t = r * math.sqrt((ne - 2) / (1 - r * r)); p = 2 * sps.t.sf(abs(t), ne - 2)
    z = sps.norm.ppf(0.975) / math.sqrt(ne - 3)
    return dict(R=r, P=p, n=n, n_eff=ne, lo=math.tanh(math.atanh(r) - z), hi=math.tanh(math.atanh(r) + z))

def lagged(m, lag):   # positive lag: the index changes first
    s, a = m["std"].values, m.ATL3.values
    if lag > 0: return s[lag:], a[:-lag]
    if lag < 0: return s[:lag], a[-lag:]
    return s, a

def median_intervals(m):
    rng = np.random.default_rng(SEED); n = len(m); v = m["std"].values; g = m.regime.values; out = []
    for _ in range(NBOOT):
        st = rng.integers(0, n - BLOCK + 1, size=math.ceil(n / BLOCK))
        i = np.concatenate([np.arange(s, s + BLOCK) for s in st])[:n]
        a, b = np.median(v[i][g[i] == "cold"]), np.median(v[i][g[i] == "warm"]); out.append((a, b, a - b))
    out = np.array(out); q = lambda c: np.percentile(out[:, c], [2.5, 97.5])
    a, b = np.median(v[g == "cold"]), np.median(v[g == "warm"])
    return dict(cold=a, cold_ci=q(0), warm=b, warm_ci=q(1), diff=a - b, diff_ci=q(2))

if __name__ == "__main__":
    for band in ("0to1000m", "0to25m"):
        m = monthly(band)
        c0 = corr(*lagged(m, 0)); print(f"{band} zero lag: R={c0['R']:.3f} [{c0['lo']:.2f}, {c0['hi']:.2f}] P={c0['P']:.1e} n_eff={c0['n_eff']:.0f}")
        clim = m.groupby("month")["std"].transform("mean"); share = np.var(clim) / np.var(m["std"])
        cd = corr(m["std"] - clim, m.ATL3); print(f"   seasonal share {share:.2f}; deseasonalised R={cd['R']:.3f} [{cd['lo']:.2f}, {cd['hi']:.2f}] P={cd['P']:.1e}")
        mi = median_intervals(m)
        print("   medians cold {:.2f} [{:.2f}, {:.2f}] warm {:.2f} [{:.2f}, {:.2f}] diff {:.2f} [{:.2f}, {:.2f}]".format(
            mi["cold"], *mi["cold_ci"], mi["warm"], *mi["warm_ci"], mi["diff"], *mi["diff_ci"]))
    m = monthly("0to25m")
    for lag in (-1, 1):
        c = corr(*lagged(m, lag)); print(f"0to25m lag {lag:+d}: R={c['R']:.3f} [{c['lo']:.2f}, {c['hi']:.2f}] P={c['P']:.1e}")
    m = monthly("400to1000m"); c = corr(*lagged(m, 1)); print(f"400to1000m lag +1: R={c['R']:.3f} P={c['P']:.2f}")
