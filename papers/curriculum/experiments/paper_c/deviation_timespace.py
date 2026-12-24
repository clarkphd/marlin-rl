"""How the ATL3 sound speed deviation grows with time lag and horizontal separation, and how it varies through the year.

Reads cache/atl3_spacetime.npz (every daily 00:00 CMEMS step, 25 columns) and writes
output/deviation_timespace.json (the numbers) and cache/deviation_timespace_curves.npz (the curves
the figure script draws). Deviation statistics follow the manuscript's convention: profiles on the
uniform 10 m grid so every metre counts once, "full column" is 0 to the deepest valid CMEMS level
(4833 m), "upper 200 m" is 0 to 200 m.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sites  # noqa: E402

CACHE = sites.CACHE
OUT = HERE / "output"
LAGS = [1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365, 450]
SIGMA_TARGET_FULL = 1.44
SIGMA_ENS_FULL = 1.08
SIGMA_ENS_200 = 4.0
UPWELLING_MONTHS = [6, 7, 8, 9]
OTHER_SITES = {"ne_pacific": ("North-east Pacific", 30.0, -140.0), "indian_ocean": ("Central Indian Ocean", -10.0, 80.0)}
ATL3_CENTRE = (0.0, -10.0)


def great_circle_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin(0.5 * (p2 - p1)) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(0.5 * dl) ** 2
    return 6371.0 * 2.0 * math.asin(math.sqrt(a))


def interp_columns(c_levels: np.ndarray, depth: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(time, level, col) at the CMEMS levels -> (time, grid, col) on the uniform grid, NaN below each column's seabed."""
    n_t, _, n_c = c_levels.shape
    out = np.full((n_t, grid.size, n_c), np.nan, np.float32)
    for k in range(n_c):
        valid_lv = ~np.isnan(c_levels[:, :, k]).all(axis=0)
        zk = depth[valid_lv]
        ok_t = ~np.isnan(c_levels[:, valid_lv, k]).any(axis=1)
        mask = grid <= zk[-1] + 1e-6
        for t in np.flatnonzero(ok_t):
            out[t, mask, k] = np.interp(grid[mask], zk, c_levels[t, valid_lv, k])
    return out


def nanstd_pooled(x: np.ndarray, axis) -> np.ndarray:
    return np.nanstd(x, axis=axis)


def first_crossing(lags: np.ndarray, y: np.ndarray, level: float):
    """Smallest lag at which the mean curve reaches level, by log-linear interpolation; None if never."""
    above = np.flatnonzero(y >= level)
    if above.size == 0:
        return None
    i = int(above[0])
    if i == 0:
        return float(lags[0])
    x0, x1, y0, y1 = math.log(lags[i - 1]), math.log(lags[i]), y[i - 1], y[i]
    return float(math.exp(x0 + (level - y0) / (y1 - y0) * (x1 - x0)))


def main(dataset: Path = CACHE / "atl3_spacetime.npz", out_dir: Path = OUT, curves_dir: Path = CACHE) -> None:
    from marlin.ocean.sound_speed import mackenzie_ssp_from_potential as mack

    d = np.load(dataset)
    dates, lat, lon, depth = d["dates"], d["lat"].astype(float), d["lon"].astype(float), d["depth"].astype(float)
    c, T, S = d["c"], d["T"], d["S"]
    gaps = [str(g) for g in d["gaps"]]
    n_t, n_z, n_lat, n_lon = c.shape
    # valid column: deepest level with data in at least one column
    valid_lv = ~np.isnan(c).all(axis=(0, 2, 3))
    z_max = float(depth[valid_lv][-1])
    grid = np.arange(0.0, z_max + 1e-6, sites.DEPTH_GRID_STEP_M)
    m200 = grid <= 200.0
    print(f"{n_t} days, {n_lat * n_lon} columns, valid column to {z_max:.0f} m, {grid.size} grid points")

    # dense daily axis so lags are calendar days even with gaps
    day0 = np.datetime64(dates[0]); day_idx = (np.array(dates, dtype="datetime64[D]") - day0).astype(int)
    n_days = int(day_idx[-1]) + 1
    c_cols = c.reshape(n_t, n_z, n_lat * n_lon)
    C = np.full((n_days, grid.size, n_lat * n_lon), np.nan, np.float32)
    C[day_idx] = interp_columns(c_cols, depth, grid)
    col_depth = [float(grid[~np.isnan(C[:, :, k]).all(axis=0)][-1]) for k in range(C.shape[2])]
    print("column seabed depths on the grid:", sorted(set(col_depth)))

    # ---- a. temporal growth -------------------------------------------------------------
    lags = np.array(LAGS)
    temporal = {"full": {}, "upper200": {}}
    for lag in lags:
        diff = C[lag:] - C[:-lag]                                   # (ref, z, col)
        for key, mask in (("full", slice(None)), ("upper200", m200)):
            dd = diff[:, mask, :]
            per_ref = np.sqrt(np.nanmean((dd - np.nanmean(dd, axis=(1, 2), keepdims=True)) ** 2, axis=(1, 2)))
            per_ref = per_ref[~np.isnan(per_ref)]
            temporal[key][int(lag)] = {
                "mean": float(per_ref.mean()), "p10": float(np.percentile(per_ref, 10)), "p90": float(np.percentile(per_ref, 90)),
                "median": float(np.median(per_ref)), "pooled_rms": float(np.sqrt(np.nanmean(dd ** 2))),
                "pooled_std": float(np.nanstd(dd)), "n_refs": int(per_ref.size)}
        print(f"lag {lag:4d} d  full {temporal['full'][int(lag)]['mean']:.3f}  rms {temporal['full'][int(lag)]['pooled_rms']:.3f}   "
              f"upper200 {temporal['upper200'][int(lag)]['mean']:.3f}")
    mean_full = np.array([temporal["full"][int(l)]["mean"] for l in lags])
    mean_200 = np.array([temporal["upper200"][int(l)]["mean"] for l in lags])
    crossings = {
        "lag_to_sigma_target_full_days": first_crossing(lags, mean_full, SIGMA_TARGET_FULL),
        "lag_to_sigma_ens_full_days": first_crossing(lags, mean_full, SIGMA_ENS_FULL),
        "lag_to_sigma_ens_upper200_days": first_crossing(lags, mean_200, SIGMA_ENS_200),
    }
    print("crossings", crossings)

    # ---- b. spatial growth at zero lag --------------------------------------------------
    cols = [(j, k) for j in range(n_lat) for k in range(n_lon)]
    pair_sep, pair_cls, pairs = [], [], []
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            (j1, k1), (j2, k2) = cols[a], cols[b]
            pairs.append((a, b))
            pair_sep.append(great_circle_km(lat[j1], lon[k1], lat[j2], lon[k2]))
            pair_cls.append((abs(j1 - j2), abs(k1 - k2)) if abs(j1 - j2) >= abs(k1 - k2) else (abs(k1 - k2), abs(j1 - j2)))
    pair_sep = np.array(pair_sep)
    classes = sorted(set(pair_cls), key=lambda ab: math.hypot(*ab))
    Cd = C[day_idx]                                                  # only the days with data
    spatial = []
    for cls in classes:
        idx = [i for i, pc in enumerate(pair_cls) if pc == cls]
        diffs = np.stack([Cd[:, :, pairs[i][0]] - Cd[:, :, pairs[i][1]] for i in idx], axis=2)  # (day, z, pair)
        entry = {"class": list(cls), "separation_km": float(pair_sep[idx].mean()), "n_pairs": len(idx)}
        for key, mask in (("full", slice(None)), ("upper200", m200)):
            dd = diffs[:, mask, :]
            per_day = np.sqrt(np.nanmean((dd - np.nanmean(dd, axis=(1, 2), keepdims=True)) ** 2, axis=(1, 2)))
            per_day = per_day[~np.isnan(per_day)]
            entry[key] = {"mean": float(per_day.mean()), "p10": float(np.percentile(per_day, 10)), "p90": float(np.percentile(per_day, 90)),
                          "pooled_rms": float(np.sqrt(np.nanmean(dd ** 2))), "pooled_std": float(np.nanstd(dd))}
        spatial.append(entry)
        print(f"sep {entry['separation_km']:5.1f} km ({len(idx):2d} pairs)  full {entry['full']['mean']:.3f}  upper200 {entry['upper200']['mean']:.3f}")

    # cross-site at zero lag, patch-mean daily profiles at matched dates
    atl = np.load(CACHE / "atl3_ts_profiles.npz")
    gmask = atl["depths"] <= z_max + 1e-6
    cross = {}
    for slug, (name, slat, slon) in OTHER_SITES.items():
        o = np.load(CACHE / f"{slug}_ts_profiles.npz")
        common = sorted(set(atl["dates"]) & set(o["dates"]))
        ia = [list(atl["dates"]).index(x) for x in common]; io = [list(o["dates"]).index(x) for x in common]
        dd = o["c"][io][:, gmask] - atl["c"][ia][:, gmask]
        per_day = np.std(dd, axis=1); per_day200 = np.std(dd[:, atl["depths"][gmask] <= 200.0], axis=1)
        cross[slug] = {"label": name, "km": great_circle_km(ATL3_CENTRE[0], ATL3_CENTRE[1], slat, slon), "n_dates": len(common),
                       "sigma_full": float(per_day.mean()), "sigma_full_p10": float(np.percentile(per_day, 10)), "sigma_full_p90": float(np.percentile(per_day, 90)),
                       "sigma_full_pooled_std": float(np.std(dd)), "mean_offset_full": float(np.mean(dd)),
                       "sigma_upper200": float(per_day200.mean()), "sigma_upper200_p10": float(np.percentile(per_day200, 10)),
                       "sigma_upper200_p90": float(np.percentile(per_day200, 90))}
        print(slug, cross[slug])

    # ---- c. seasonal cycle of the patch-mean profile about the training median ----------
    tr = np.load(sites.SITES["atl3"]["pool_train"])
    med = tr["median"][tr["depths"] <= z_max + 1e-6]
    assert med.size == grid.size
    Tm = np.nanmean(T.reshape(n_t, n_z, -1), axis=2); Sm = np.nanmean(S.reshape(n_t, n_z, -1), axis=2)
    lat_c = float(np.mean(lat))
    patch = np.full((n_t, grid.size), np.nan)
    for t in range(n_t):
        v = ~(np.isnan(Tm[t]) | np.isnan(Sm[t]))
        if v.sum() < 5:
            continue
        ss = mack(Tm[t, v].astype(float), Sm[t, v].astype(float), depth[v], lat_c)
        patch[t] = np.interp(grid, depth[v], ss)
    dev = patch - med[None, :]
    ok = ~np.isnan(dev).any(axis=1)
    months = np.array([int(x[5:7]) for x in dates])
    per_day_full = np.std(dev, axis=1); per_day_200 = np.std(dev[:, m200], axis=1)
    seasonal = {}
    for mo in range(1, 13):
        mm = ok & (months == mo)
        seasonal[mo] = {"n_days": int(mm.sum()),
                        "full_mean": float(per_day_full[mm].mean()), "full_p10": float(np.percentile(per_day_full[mm], 10)), "full_p90": float(np.percentile(per_day_full[mm], 90)),
                        "full_pooled_std": float(np.std(dev[mm])), "full_mean_offset": float(np.mean(dev[mm])),
                        "upper200_mean": float(per_day_200[mm].mean()), "upper200_p10": float(np.percentile(per_day_200[mm], 10)), "upper200_p90": float(np.percentile(per_day_200[mm], 90)),
                        "upper200_pooled_std": float(np.std(dev[mm][:, m200])), "upper200_mean_offset": float(np.mean(dev[mm][:, m200]))}
        print(f"month {mo:2d}  n {mm.sum():3d}  full {seasonal[mo]['full_mean']:.3f}  upper200 {seasonal[mo]['upper200_mean']:.3f}  pooled200 {seasonal[mo]['upper200_pooled_std']:.3f}")
    u200 = {mo: seasonal[mo]["upper200_mean"] for mo in seasonal}
    full = {mo: seasonal[mo]["full_mean"] for mo in seasonal}
    max_month, min_month = max(u200, key=u200.get), min(u200, key=u200.get)
    max_month_full, min_month_full = max(full, key=full.get), min(full, key=full.get)
    all_days = {"full_mean": float(per_day_full[ok].mean()), "full_pooled_std": float(np.std(dev[ok])),
                "upper200_mean": float(per_day_200[ok].mean()), "upper200_pooled_std": float(np.std(dev[ok][:, m200])), "n_days": int(ok.sum())}
    upw = np.isin(months, UPWELLING_MONTHS) & ok
    season_contrast = {"upwelling_months": UPWELLING_MONTHS,
                       "upper200_mean_upwelling": float(per_day_200[upw].mean()), "upper200_mean_other": float(per_day_200[ok & ~upw].mean()),
                       "full_mean_upwelling": float(per_day_full[upw].mean()), "full_mean_other": float(per_day_full[ok & ~upw].mean())}

    out = {
        "dataset": str(dataset), "n_days": int(n_t), "n_calendar_days": int(n_days), "gaps": gaps,
        "n_columns": int(n_lat * n_lon), "first_date": str(dates[0]), "last_date": str(dates[-1]),
        "valid_column_m": z_max, "grid_step_m": sites.DEPTH_GRID_STEP_M, "n_grid": int(grid.size), "column_seabed_depths_m": sorted(set(col_depth)),
        "definitions": {
            "sigma_dc": "standard deviation over depth (10 m grid, every metre once) of the sound speed difference, pooled over the columns or pairs of the group, one value per reference day; mean, p10, p90 over reference days",
            "pooled_rms": "sqrt of the mean squared difference over all days, depths and columns of the group",
            "pooled_std": "standard deviation of the pooled differences (the manuscript's sigma_ens convention)",
            "full": f"0 to {z_max:.0f} m", "upper200": "0 to 200 m",
            "seasonal": "deviation of each day's patch-mean profile (mean T and S over the 25 columns, then Mackenzie) from the ATL3 training median, std over depth per day, grouped by calendar month",
        },
        "reference_levels": {"sigma_target_full": SIGMA_TARGET_FULL, "sigma_ens_full": SIGMA_ENS_FULL, "sigma_ens_upper200": SIGMA_ENS_200},
        "lag_days": LAGS, "temporal": temporal, **crossings,
        "temporal_at": {str(l): {"full_mean": temporal["full"][l]["mean"], "full_rms": temporal["full"][l]["pooled_rms"],
                                 "upper200_mean": temporal["upper200"][l]["mean"], "upper200_rms": temporal["upper200"][l]["pooled_rms"]} for l in (1, 7, 30, 90, 365)},
        "spatial": spatial, "cross_site": cross,
        "seasonal": seasonal, "seasonal_all_days": all_days, "season_contrast": season_contrast,
        "max_month": max_month, "min_month": min_month, "max_month_full": max_month_full, "min_month_full": min_month_full,
    }
    out_dir.mkdir(exist_ok=True)
    (out_dir / "deviation_timespace.json").write_text(json.dumps(out, indent=1))
    np.savez(curves_dir / "deviation_timespace_curves.npz",
             lags=lags,
             t_full=np.array([[temporal["full"][int(l)][q] for q in ("mean", "p10", "p90", "pooled_rms")] for l in lags]),
             t_200=np.array([[temporal["upper200"][int(l)][q] for q in ("mean", "p10", "p90", "pooled_rms")] for l in lags]),
             sep_km=np.array([e["separation_km"] for e in spatial]),
             s_full=np.array([[e["full"][q] for q in ("mean", "p10", "p90", "pooled_rms")] for e in spatial]),
             s_200=np.array([[e["upper200"][q] for q in ("mean", "p10", "p90", "pooled_rms")] for e in spatial]),
             cross_km=np.array([cross[s]["km"] for s in OTHER_SITES]),
             cross_full=np.array([[cross[s][q] for q in ("sigma_full", "sigma_full_p10", "sigma_full_p90")] for s in OTHER_SITES]),
             cross_200=np.array([[cross[s][q] for q in ("sigma_upper200", "sigma_upper200_p10", "sigma_upper200_p90")] for s in OTHER_SITES]),
             cross_labels=np.array([OTHER_SITES[s][0] for s in OTHER_SITES]),
             months=np.arange(1, 13),
             m_full=np.array([[seasonal[mo][q] for q in ("full_mean", "full_p10", "full_p90", "full_pooled_std")] for mo in range(1, 13)]),
             m_200=np.array([[seasonal[mo][q] for q in ("upper200_mean", "upper200_p10", "upper200_p90", "upper200_pooled_std")] for mo in range(1, 13)]))
    print("wrote", out_dir / "deviation_timespace.json")


if __name__ == "__main__":
    if "--test" in sys.argv:  # synthetic dataset, outputs under /tmp
        main(Path("/tmp/atl3_spacetime_synthetic.npz"), Path("/tmp/devts"), Path("/tmp/devts"))
    else:
        main()
