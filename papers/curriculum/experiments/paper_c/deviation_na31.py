"""How the sound speed deviation in the 1 degree North Atlantic box (30.5 to 31.5 N, 44.5 to 43.5 W) grows with
time lag and horizontal separation, and how it varies through the year.

Reads cache/na31_spacetime.npz (every 6-hourly GLO12 step, 169 columns, built by build_na_spacetime.py) and writes
output/deviation_na31.json (the numbers, 3 decimals) and cache/deviation_na31_curves.npz (the curves a figure
script draws). Statistics follow the manuscript's convention: profiles on the uniform 10 m grid so every metre
counts once, "full column" is 0 to the deepest level valid in every column of the box, "upper 200 m" is 0 to 200 m.

sigma_dc of a group of differences at one reference time is the standard deviation of the pooled differences over
depth and over the columns (or pairs) of the group, so the mean offset is removed once per reference time; the curves
report the mean, 10th and 90th percentiles of sigma_dc across reference times. pooled_rms keeps the offset.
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
from deviation_timespace import first_crossing, great_circle_km  # noqa: E402

CACHE = sites.CACHE
OUT = HERE / "output"
DATASET = CACHE / "na31_spacetime.npz"
LAG_HOURS = [6, 12]
LAG_DAYS = [1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365, 450, 730, 1000]
SIGMA_TARGET_NA = 1.34   # the sound speed chapter's sigma_target for this box (full column)
SIGMA_TARGET_ATL3 = 1.44  # the manuscript's ATL3 forecast-table sigma_target
ENS_MONTHS = 38           # the box ensemble spread is taken over the first 38 months of daily patch means
SEP_EDGES_KM = [7, 10.5, 14, 19, 25, 33, 43, 56, 72, 92, 115, 135, 160]
SPATIAL_STRIDE_DAYS = 5
JOINT_LAGS = [1, 7, 30, 90]
JOINT_SEPS_KM = [0, 9, 50, 100]
PAIR_CHUNK = 400


def interp_weights(levels: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(n_levels, n_grid) linear interpolation matrix, clamped at both ends like np.interp."""
    W = np.zeros((levels.size, grid.size))
    for g, z in enumerate(grid):
        if z <= levels[0]:
            W[0, g] = 1.0
        elif z >= levels[-1]:
            W[-1, g] = 1.0
        else:
            i = int(np.searchsorted(levels, z)) - 1
            f = (z - levels[i]) / (levels[i + 1] - levels[i])
            W[i, g], W[i + 1, g] = 1.0 - f, f
    return W


def stats_over_refs(sum1: np.ndarray, sum2: np.ndarray, n: np.ndarray) -> dict:
    """Per-reference-time pooled std from running sums -> mean, p10, p90, median over references, plus pooled rms."""
    mean = sum1 / n
    var = np.maximum(sum2 / n - mean ** 2, 0.0)
    s = np.sqrt(var)
    return {"mean": float(s.mean()), "p10": float(np.percentile(s, 10)), "p90": float(np.percentile(s, 90)),
            "median": float(np.median(s)), "pooled_rms": float(np.sqrt(sum2.sum() / n.sum())),
            "pooled_std": float(np.sqrt(max(sum2.sum() / n.sum() - (sum1.sum() / n.sum()) ** 2, 0.0))), "n_refs": int(s.size)}


def sigma_of_diff(diff: np.ndarray, m200: np.ndarray) -> dict:
    """diff (ref, z, group) -> full and upper-200 statistics."""
    out = {}
    for key, mask in (("full", slice(None)), ("upper200", m200)):
        dd = diff[:, mask, :].astype(np.float64)
        n = np.full(dd.shape[0], dd.shape[1] * dd.shape[2], float)
        out[key] = stats_over_refs(dd.sum(axis=(1, 2)), (dd ** 2).sum(axis=(1, 2)), n)
    return out


def pair_stats(Ca: np.ndarray, Cb: np.ndarray, pairs: np.ndarray, m200: np.ndarray, lag_steps: int = 0) -> dict:
    """sigma_dc between column a at time t and column b at time t + lag_steps, pooled over the pairs, chunked."""
    n_ref = Ca.shape[0] - lag_steps
    acc = {k: [np.zeros(n_ref), np.zeros(n_ref), np.zeros(n_ref)] for k in ("full", "upper200")}
    for i0 in range(0, len(pairs), PAIR_CHUNK):
        p = pairs[i0:i0 + PAIR_CHUNK]
        d = (Cb[lag_steps:, :, p[:, 1]] - Ca[:n_ref, :, p[:, 0]]).astype(np.float64)   # (ref, z, pair)
        for key, mask in (("full", slice(None)), ("upper200", m200)):
            dd = d[:, mask, :]
            acc[key][0] += dd.sum(axis=(1, 2)); acc[key][1] += (dd ** 2).sum(axis=(1, 2)); acc[key][2] += dd.shape[1] * dd.shape[2]
    return {k: stats_over_refs(*acc[k]) for k in acc}


def round_all(x, nd=3):
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, nd)
    if isinstance(x, dict):
        return {k: round_all(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [round_all(v, nd) for v in x]
    return x


def main(dataset: Path = DATASET, out_dir: Path = OUT, curves_dir: Path = CACHE) -> None:
    d = np.load(dataset)
    times = np.array(d["times"], dtype="datetime64[s]")
    daily = d["daily"]
    lat, lon, depth, c = d["lat"].astype(float), d["lon"].astype(float), d["depth"].astype(float), d["c"]
    n_t, n_z, n_lat, n_lon = c.shape
    n_col = n_lat * n_lon
    n_valid = int(d["n_valid_levels"].min())
    z_max = float(depth[n_valid - 1])
    grid = np.arange(0.0, z_max + 1e-6, sites.DEPTH_GRID_STEP_M)
    m200 = grid <= 200.0
    print(f"{n_t} steps, {n_col} columns, deepest level valid everywhere {z_max:.1f} m, grid 0 to {grid[-1]:.0f} m ({grid.size} points)")

    # every column to the 10 m grid: one interpolation matrix because the first n_valid levels are valid everywhere
    W = interp_weights(depth[:n_valid], grid).astype(np.float32)                      # (lv, grid)
    c_cols = c[:, :n_valid, :, :].reshape(n_t, n_valid, n_col)
    assert not np.isnan(c_cols).any(), "NaN inside the valid column"
    C6 = np.einsum("tlk,lg->tgk", c_cols, W)                                            # (time, grid, col) float32
    del c, c_cols
    Cd = C6[daily]                                                                      # (day, grid, col)
    days = times[daily].astype("datetime64[D]")
    assert np.all(np.diff(days).astype(int) == 1), "daily subset has gaps"
    print(f"{Cd.shape[0]} daily steps from {days[0]} to {days[-1]}")

    # ---- box ensemble spread: daily patch means over the first 38 months about their median -------------------
    patch = Cd.mean(axis=2).astype(np.float64)                                           # (day, grid)
    ens_end = (days[0].astype("datetime64[M]") + np.timedelta64(ENS_MONTHS, "M")).astype("datetime64[D]")
    ens_mask = days < ens_end
    median = np.median(patch[ens_mask], axis=0)
    dev_ens = patch[ens_mask] - median[None, :]
    ens_spread = {"full": float(dev_ens.std()), "upper200": float(dev_ens[:, m200].std()),
                  "n_days": int(ens_mask.sum()), "first_day": str(days[0]), "last_day": str(days[ens_mask][-1]),
                  "full_all_days": float((patch - median[None, :]).std()), "upper200_all_days": float((patch - median[None, :])[:, m200].std())}
    print("box ensemble spread", ens_spread)

    # ---- a. temporal growth --------------------------------------------------------------------------------
    lag_days = [h / 24.0 for h in LAG_HOURS] + [float(x) for x in LAG_DAYS]
    temporal = {"full": [], "upper200": []}
    for h in LAG_HOURS:
        k = h // 6
        st = sigma_of_diff(C6[k:] - C6[:-k], m200)
        for key in temporal:
            temporal[key].append(st[key])
        print(f"lag {h:4d} h  full {st['full']['mean']:.3f}  upper200 {st['upper200']['mean']:.3f}  (refs {st['full']['n_refs']})")
    for lag in LAG_DAYS:
        st = sigma_of_diff(Cd[lag:] - Cd[:-lag], m200)
        for key in temporal:
            temporal[key].append(st[key])
        print(f"lag {lag:4d} d  full {st['full']['mean']:.3f} [{st['full']['p10']:.3f}, {st['full']['p90']:.3f}]  "
              f"upper200 {st['upper200']['mean']:.3f} [{st['upper200']['p10']:.3f}, {st['upper200']['p90']:.3f}]  (refs {st['full']['n_refs']})")
    lags = np.array(lag_days)
    mean_full = np.array([e["mean"] for e in temporal["full"]])
    mean_200 = np.array([e["mean"] for e in temporal["upper200"]])
    crossings = {
        "lag_to_ens_full_days": first_crossing(lags, mean_full, ens_spread["full"]),
        "lag_to_ens_upper200_days": first_crossing(lags, mean_200, ens_spread["upper200"]),
        "lag_to_1p34_full_days": first_crossing(lags, mean_full, SIGMA_TARGET_NA),
        "lag_to_1p44_full_days": first_crossing(lags, mean_full, SIGMA_TARGET_ATL3),
        "lag_to_1p34_upper200_days": first_crossing(lags, mean_200, SIGMA_TARGET_NA),
        "lag_to_1p44_upper200_days": first_crossing(lags, mean_200, SIGMA_TARGET_ATL3),
    }
    print("crossings", crossings)
    lag_label = {0.25: "6h", 0.5: "12h"}
    sigma_at = {}
    for L in (0.25, 1, 7, 30, 90, 365):
        i = int(np.flatnonzero(np.isclose(lags, L))[0])
        sigma_at[lag_label.get(L, f"{int(L)}d")] = {"full": mean_full[i], "upper200": mean_200[i]}

    # ---- b. spatial growth at zero lag ---------------------------------------------------------------------
    col_lat = np.repeat(lat, n_lon); col_lon = np.tile(lon, n_lat)
    ia, ib = np.triu_indices(n_col, k=1)
    sep = np.array([great_circle_km(col_lat[a], col_lon[a], col_lat[b], col_lon[b]) for a, b in zip(ia, ib)])
    pairs_all = np.stack([ia, ib], axis=1)
    print(f"{len(sep)} column pairs, separation {sep.min():.2f} to {sep.max():.1f} km")
    sub = np.arange(0, Cd.shape[0], SPATIAL_STRIDE_DAYS)
    Cs = Cd[sub]
    edges = np.array(SEP_EDGES_KM, float)
    spatial = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (sep >= lo) & (sep < hi)
        if sel.sum() == 0:
            continue
        st = pair_stats(Cs, Cs, pairs_all[sel], m200)
        entry = {"bin_km": [float(lo), float(hi)], "separation_km": float(sep[sel].mean()), "n_pairs": int(sel.sum()), **st}
        spatial.append(entry)
        print(f"sep {entry['separation_km']:6.1f} km ({entry['n_pairs']:5d} pairs)  full {st['full']['mean']:.3f} [{st['full']['p10']:.3f}, {st['full']['p90']:.3f}]  "
              f"upper200 {st['upper200']['mean']:.3f} [{st['upper200']['p10']:.3f}, {st['upper200']['p90']:.3f}]")
    sep_bins = np.array([e["separation_km"] for e in spatial])
    sp_full = np.array([e["full"]["mean"] for e in spatial]); sp_200 = np.array([e["upper200"]["mean"] for e in spatial])

    def at_km(km, y):  # log-linear interpolation of the binned mean curve
        return float(np.interp(math.log(km), np.log(sep_bins), y))

    sigma_at_km = {str(km): {"full": at_km(km, sp_full), "upper200": at_km(km, sp_200)} for km in (9, 50, 100)}

    # ---- c. seasonal cycle of the daily patch mean about the 38-month median ---------------------------------
    dev = patch - median[None, :]
    per_day_full = dev.std(axis=1); per_day_200 = dev[:, m200].std(axis=1)
    months = np.array([int(str(x)[5:7]) for x in days])
    seasonal = {}
    for mo in range(1, 13):
        mm = months == mo
        seasonal[mo] = {"n_days": int(mm.sum()),
                        "full_mean": float(per_day_full[mm].mean()), "full_p10": float(np.percentile(per_day_full[mm], 10)), "full_p90": float(np.percentile(per_day_full[mm], 90)),
                        "full_pooled_std": float(dev[mm].std()), "full_mean_offset": float(dev[mm].mean()),
                        "upper200_mean": float(per_day_200[mm].mean()), "upper200_p10": float(np.percentile(per_day_200[mm], 10)), "upper200_p90": float(np.percentile(per_day_200[mm], 90)),
                        "upper200_pooled_std": float(dev[mm][:, m200].std()), "upper200_mean_offset": float(dev[mm][:, m200].mean())}
        print(f"month {mo:2d}  n {mm.sum():3d}  full {seasonal[mo]['full_mean']:.3f}  upper200 {seasonal[mo]['upper200_mean']:.3f}")
    u200 = {mo: seasonal[mo]["upper200_mean"] for mo in seasonal}; full = {mo: seasonal[mo]["full_mean"] for mo in seasonal}
    max_month, min_month = max(u200, key=u200.get), min(u200, key=u200.get)
    max_month_full, min_month_full = max(full, key=full.get), min(full, key=full.get)
    seasonal_all = {"full_mean": float(per_day_full.mean()), "upper200_mean": float(per_day_200.mean()), "n_days": int(days.size)}

    # ---- d. joint table: lag x separation ------------------------------------------------------------------
    def bin_for(km):
        i = int(np.argmin(np.abs(sep_bins - km)))
        lo, hi = spatial[i]["bin_km"]
        return i, (sep >= lo) & (sep < hi)

    joint = {"lags_days": JOINT_LAGS, "separations_km": JOINT_SEPS_KM, "separation_bin_mean_km": [], "upper200": [], "full": [], "n_pairs": []}
    for km in JOINT_SEPS_KM:
        row200, rowfull = [], []
        if km == 0:
            joint["separation_bin_mean_km"].append(0.0); joint["n_pairs"].append(n_col)
        else:
            i, sel = bin_for(km)
            joint["separation_bin_mean_km"].append(float(sep_bins[i])); joint["n_pairs"].append(int(sel.sum()))
            pr = np.concatenate([pairs_all[sel], pairs_all[sel][:, ::-1]], axis=0)      # both orderings
        for lag in JOINT_LAGS:
            refs = np.arange(0, Cd.shape[0] - lag, SPATIAL_STRIDE_DAYS)
            if km == 0:
                st = sigma_of_diff(Cd[refs + lag] - Cd[refs], m200)
            else:
                st = pair_stats(Cd[refs], Cd[refs + lag], pr, m200)
            row200.append(st["upper200"]["mean"]); rowfull.append(st["full"]["mean"])
        joint["upper200"].append(row200); joint["full"].append(rowfull)
        print(f"joint sep {km:3d} km  upper200 " + "  ".join(f"{v:.3f}" for v in row200) + "   full " + "  ".join(f"{v:.3f}" for v in rowfull))

    out = {
        "dataset": str(dataset), "n_steps": int(n_t), "n_days": int(Cd.shape[0]), "n_columns": n_col,
        "first_time": str(times[0]), "last_time": str(times[-1]),
        "box": {"lat_min": float(lat.min()), "lat_max": float(lat.max()), "lon_min": float(lon.min()), "lon_max": float(lon.max()),
                "lat_spacing_km": great_circle_km(lat[0], lon[0], lat[1], lon[0]), "lon_spacing_km": great_circle_km(lat[6], lon[0], lat[6], lon[1])},
        "valid_column_m": z_max, "n_valid_levels": n_valid, "grid_step_m": sites.DEPTH_GRID_STEP_M, "n_grid": int(grid.size),
        "definitions": {
            "sigma_dc": "standard deviation of the pooled sound speed differences over depth (10 m grid) and over the columns or pairs of the group, one value per reference time; mean, p10, p90, median over reference times",
            "pooled_rms": "sqrt of the mean squared difference over all reference times, depths and columns of the group",
            "full": f"0 to {z_max:.0f} m", "upper200": "0 to 200 m",
            "ens_spread": f"pooled std over the first {ENS_MONTHS} months of the daily patch-mean profiles (mean of c over the 169 columns) about their median",
            "temporal": "6-hourly series for the sub-daily lags, the daily 00:00 subset for the rest",
            "spatial": f"all column pairs at zero lag, binned by great-circle separation, reference days every {SPATIAL_STRIDE_DAYS} days",
            "seasonal": f"per day std over depth of (daily patch mean minus the {ENS_MONTHS}-month median), grouped by calendar month",
            "joint": f"sigma_dc of c(t + lag, x_b) - c(t, x_a) for pairs in the separation bin nearest the named separation (both orderings), reference days every {SPATIAL_STRIDE_DAYS} days",
        },
        "reference_levels": {"sigma_target_na31": SIGMA_TARGET_NA, "sigma_target_atl3": SIGMA_TARGET_ATL3},
        "ens_spread": ens_spread,
        "lag_days": lag_days, "temporal": temporal, "temporal_at": sigma_at, **crossings,
        "spatial": spatial, "sigma_at_km": sigma_at_km,
        "seasonal": seasonal, "seasonal_all_days": seasonal_all,
        "max_month": max_month, "min_month": min_month, "max_month_full": max_month_full, "min_month_full": min_month_full,
        "joint": joint,
    }
    out_dir.mkdir(exist_ok=True)
    (out_dir / "deviation_na31.json").write_text(json.dumps(round_all(out), indent=1))
    np.savez(curves_dir / "deviation_na31_curves.npz",
             lags=lags,
             t_full=np.array([[e[q] for q in ("mean", "p10", "p90", "pooled_rms")] for e in temporal["full"]]),
             t_200=np.array([[e[q] for q in ("mean", "p10", "p90", "pooled_rms")] for e in temporal["upper200"]]),
             sep_km=sep_bins, sep_edges=edges,
             s_full=np.array([[e["full"][q] for q in ("mean", "p10", "p90", "pooled_rms")] for e in spatial]),
             s_200=np.array([[e["upper200"][q] for q in ("mean", "p10", "p90", "pooled_rms")] for e in spatial]),
             months=np.arange(1, 13),
             m_full=np.array([[seasonal[mo][q] for q in ("full_mean", "full_p10", "full_p90", "full_pooled_std")] for mo in range(1, 13)]),
             m_200=np.array([[seasonal[mo][q] for q in ("upper200_mean", "upper200_p10", "upper200_p90", "upper200_pooled_std")] for mo in range(1, 13)]),
             joint_lags=np.array(JOINT_LAGS), joint_seps=np.array(JOINT_SEPS_KM),
             joint_200=np.array(joint["upper200"]), joint_full=np.array(joint["full"]),
             ens_full=ens_spread["full"], ens_200=ens_spread["upper200"], z_max=z_max)
    print("wrote", out_dir / "deviation_na31.json")


if __name__ == "__main__":
    main()
