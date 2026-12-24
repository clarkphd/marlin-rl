"""ATL3 sound speed deviation measured from the 224 patch-mean daily profiles (the pool record).

The within-box space-time download (cache/atl3_spacetime.npz) is pending while the CMEMS service
is down, but the patch-mean record with its dates already gives three of the four quantities the
deviation section needs:

  a. temporal growth of the deviation from every pair of dates (lag binned),
  b. the seasonal cycle of the deviation about the training median, by calendar month,
  c. the cross-site deviation at matched dates against the other nine sites,
  d. (when atl3_spacetime.npz exists) the within-box spatial curve, as in deviation_timespace.py.

Conventions follow the manuscript: profiles on the uniform 10 m grid so every metre counts once,
"full column" is 0 to the deepest valid CMEMS level at ATL3 (4833 m), "upper 200 m" is 0 to
200 m. sigma_dc for a pair of profiles is the standard deviation over depth of their difference
(the mean offset is removed, as in the manuscript's sigma_target table).

Writes output/deviation_atl3_record.json and cache/deviation_atl3_record_curves.npz.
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
from deviation_timespace import first_crossing, great_circle_km, interp_columns  # noqa: E402

CACHE = sites.CACHE
OUT = HERE / "output"
LAG_EDGES = [6, 10, 20, 45, 90, 180, 365, 730, 1310]
SIGMA_TARGET_FULL = 1.44
SIGMA_ENS_FULL = 1.08
SIGMA_ENS_200 = 4.0
ASYMPTOTE_MIN_LAG = 365
UPWELLING_MONTHS = [6, 7, 8, 9]
OTHER_SITES = ["natl"] + [s[1] for s in sites.NINE_SITES]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def site_centre(slug: str) -> tuple[float, float]:
    r = sites.SITES[slug]["region"]
    return 0.5 * (r["lat_min"] + r["lat_max"]), 0.5 * (r["lon_min"] + r["lon_max"])


def valid_column_m(rec) -> float:
    """Deepest CMEMS level with data in the patch-mean record (T_pot is NaN below the seabed)."""
    ok = ~np.isnan(rec["T_pot"]).all(axis=0)
    return float(rec["cmems_depths"][ok][-1])


def stats(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
            "median": float(np.median(x)), "n": int(x.size)}


def temporal_growth(c: np.ndarray, day: np.ndarray, masks: dict) -> tuple[dict, dict]:
    """sigma_dc for every pair of dates, binned by lag. Returns (per-bin table, raw per-pair arrays)."""
    n = c.shape[0]
    i, j = np.triu_indices(n, k=1)
    lag = (day[j] - day[i]).astype(int)
    diff = c[j] - c[i]                                              # (pair, z)
    per_pair = {key: np.std(diff[:, m], axis=1) for key, m in masks.items()}
    edges = np.array(LAG_EDGES, float)
    table = {key: [] for key in masks}
    counts = []
    for b in range(edges.size - 1):
        sel = (lag >= edges[b]) & (lag < edges[b + 1])
        counts.append(int(sel.sum()))
        for key in masks:
            table[key].append(stats(per_pair[key][sel]) if sel.any() else {"mean": np.nan, "p10": np.nan, "p90": np.nan, "median": np.nan, "n": 0})
    raw = {"lag": lag, **per_pair}
    return {"edges": edges, "centres": np.sqrt(edges[:-1] * edges[1:]), "counts": np.array(counts), "table": table}, raw


def main(out_dir: Path = OUT, curves_dir: Path = CACHE) -> dict:
    atl = np.load(CACHE / "atl3_ts_profiles.npz")
    dates = [str(d) for d in atl["dates"]]
    grid = atl["depths"].astype(float)
    z_max = valid_column_m(atl)
    m_full = grid <= z_max + 1e-6
    m_200 = grid <= 200.0
    masks = {"full": m_full, "upper200": m_200}
    c = atl["c"].astype(float)
    day = (np.array(dates, dtype="datetime64[D]") - np.datetime64(dates[0])).astype(int)
    months = np.array([int(d[5:7]) for d in dates])
    stride = np.diff(day)
    print(f"{len(dates)} dates {dates[0]}..{dates[-1]}, stride {stride.min()}..{stride.max()} d (mean {stride.mean():.2f}), "
          f"valid column {z_max:.0f} m ({m_full.sum()} grid points), upper 200 m ({m_200.sum()} points)")

    # ---- reference spreads about the median, on the same columns as the pair statistics -------
    tr = np.load(sites.SITES["atl3"]["pool_train"]); ev = np.load(sites.SITES["atl3"]["pool_eval"])
    assert np.allclose(tr["depths"], grid) and np.allclose(ev["depths"], grid)
    med = tr["median"].astype(float)
    spread = {}
    for key, m in masks.items():
        dev_tr = tr["profiles"][:, m] - med[None, m]
        dev_ev = ev["profiles"][:, m] - med[None, m]
        dev_all = c[:, m] - med[None, m]
        spread[key] = {
            "train_about_train_median_pooled_std": float(np.std(dev_tr)),
            "train_about_train_median_per_profile_std_mean": float(np.std(dev_tr, axis=1).mean()),
            "eval_about_train_median_pooled_std": float(np.std(dev_ev)),
            "eval_about_train_median_per_profile_std_mean": float(np.std(dev_ev, axis=1).mean()),
            "eval_about_train_median_per_profile_std": stats(np.std(dev_ev, axis=1)),
            "all_about_train_median_pooled_std": float(np.std(dev_all)),
        }
    manuscript_ens = {"full": SIGMA_ENS_FULL, "upper200": SIGMA_ENS_200}

    # ---- a. temporal growth from all pairs ---------------------------------------------------
    temporal, raw = temporal_growth(c, day, masks)
    lag = raw["lag"]
    n_pairs = lag.size
    print(f"{n_pairs} pairs, {(lag < LAG_EDGES[0]).sum()} with lag < {LAG_EDGES[0]} d (not binned), "
          f"{(lag >= LAG_EDGES[-1]).sum()} with lag >= {LAG_EDGES[-1]} d")
    print(" lag bin      n     full mean  p10   p90    | upper200 mean  p10   p90")
    for b in range(len(LAG_EDGES) - 1):
        f, u = temporal["table"]["full"][b], temporal["table"]["upper200"][b]
        print(f"{LAG_EDGES[b]:5d}-{LAG_EDGES[b+1]:<5d} {temporal['counts'][b]:5d}   {f['mean']:.3f}  {f['p10']:.3f} {f['p90']:.3f}   |   "
              f"{u['mean']:.3f}  {u['p10']:.3f} {u['p90']:.3f}")
    mean_full = np.array([e["mean"] for e in temporal["table"]["full"]])
    mean_200 = np.array([e["mean"] for e in temporal["table"]["upper200"]])
    centres = temporal["centres"]

    def first_bin(means, level):
        above = np.flatnonzero(means >= level)
        if above.size == 0:
            return None
        b = int(above[0])
        return {"bin_index": b, "bin": [LAG_EDGES[b], LAG_EDGES[b + 1]], "bin_mean": float(means[b]),
                "log_interp_lag_days": first_crossing(centres, means, level)}

    crossings = {
        "lag_bin_to_sigma_target_full": first_bin(mean_full, SIGMA_TARGET_FULL),
        "lag_bin_to_sigma_ens_full": first_bin(mean_full, SIGMA_ENS_FULL),
        "lag_bin_to_sigma_ens_upper200": first_bin(mean_200, SIGMA_ENS_200),
    }
    long = lag > ASYMPTOTE_MIN_LAG
    asymptote = {}
    for key in masks:
        a = float(raw[key][long].mean())
        bins_beyond = [e["mean"] for e, lo in zip(temporal["table"][key], LAG_EDGES[:-1]) if lo >= ASYMPTOTE_MIN_LAG and e["n"] > 0]
        sq_pooled = math.sqrt(2.0) * spread[key]["train_about_train_median_pooled_std"]
        sq_pp = math.sqrt(2.0) * spread[key]["train_about_train_median_per_profile_std_mean"]
        sq_ms = math.sqrt(2.0) * manuscript_ens[key]
        asymptote[key] = {
            "mean_over_pairs_beyond_365d": a, "n_pairs": int(long.sum()), "p10": float(np.percentile(raw[key][long], 10)),
            "p90": float(np.percentile(raw[key][long], 90)), "mean_of_bin_means_beyond_365d": float(np.mean(bins_beyond)),
            "sqrt2_sigma_ens_manuscript": sq_ms, "ratio_to_sqrt2_sigma_ens_manuscript": a / sq_ms,
            "sqrt2_sigma_ens_pooled_same_column": sq_pooled, "ratio_to_sqrt2_sigma_ens_pooled_same_column": a / sq_pooled,
            "sqrt2_sigma_ens_per_profile_same_column": sq_pp, "ratio_to_sqrt2_sigma_ens_per_profile_same_column": a / sq_pp,
        }
        print(f"asymptote {key}: {a:.3f} over {long.sum()} pairs beyond {ASYMPTOTE_MIN_LAG} d; sqrt2 x sigma_ens manuscript {sq_ms:.3f} (ratio {a / sq_ms:.2f}), "
              f"sqrt2 x pooled spread same column {sq_pooled:.3f} (ratio {a / sq_pooled:.2f}), sqrt2 x per-profile spread {sq_pp:.3f} (ratio {a / sq_pp:.2f})")
    print("crossings", json.dumps(crossings))
    # same-season pairs: lag within 30 d of a whole year, to separate the annual cycle from drift
    annual = {}
    for yrs in (1, 2, 3):
        sel = np.abs(lag - 365.25 * yrs) <= 30
        annual[yrs] = {key: stats(raw[key][sel]) for key in masks} if sel.any() else None
    anti = np.abs((lag % 365.25) - 182.6) <= 30
    annual["half_year_offset"] = {key: stats(raw[key][anti]) for key in masks}
    print("same-season pairs (lag within 30 d of n years):", {k: {kk: round(v[kk]["mean"], 3) for kk in v} if v else None for k, v in annual.items()})

    # ---- b. seasonal cycle about the training median ------------------------------------------
    dev = c - med[None, :]
    per_date = {key: np.std(dev[:, m], axis=1) for key, m in masks.items()}
    offset_200 = dev[:, m_200].mean(axis=1)
    seasonal = {}
    for mo in range(1, 13):
        mm = months == mo
        seasonal[mo] = {"month": MONTH_NAMES[mo - 1], "n": int(mm.sum()),
                        "full": stats(per_date["full"][mm]), "upper200": stats(per_date["upper200"][mm]),
                        "upper200_mean_offset": float(offset_200[mm].mean()),
                        "full_pooled_std": float(np.std(dev[mm][:, m_full])), "upper200_pooled_std": float(np.std(dev[mm][:, m_200]))}
        print(f"month {MONTH_NAMES[mo-1]}  n {mm.sum():3d}  full {seasonal[mo]['full']['mean']:.3f}  upper200 {seasonal[mo]['upper200']['mean']:.3f} "
              f"(p10 {seasonal[mo]['upper200']['p10']:.2f} p90 {seasonal[mo]['upper200']['p90']:.2f})  offset200 {seasonal[mo]['upper200_mean_offset']:+.2f}")
    u200 = {mo: seasonal[mo]["upper200"]["mean"] for mo in seasonal}
    full = {mo: seasonal[mo]["full"]["mean"] for mo in seasonal}
    max_month, min_month = max(u200, key=u200.get), min(u200, key=u200.get)
    max_month_full, min_month_full = max(full, key=full.get), min(full, key=full.get)
    upw = np.isin(months, UPWELLING_MONTHS)
    season_contrast = {"upwelling_months": UPWELLING_MONTHS,
                       "upper200_mean_upwelling": float(per_date["upper200"][upw].mean()), "upper200_mean_other": float(per_date["upper200"][~upw].mean()),
                       "full_mean_upwelling": float(per_date["full"][upw].mean()), "full_mean_other": float(per_date["full"][~upw].mean())}
    # by year as well, so a trend is not mistaken for a season
    years = np.array([int(d[:4]) for d in dates])
    by_year = {int(y): {key: stats(per_date[key][years == y]) for key in masks} for y in sorted(set(years))}
    print("max/min month upper200:", MONTH_NAMES[max_month - 1], MONTH_NAMES[min_month - 1], "; full:", MONTH_NAMES[max_month_full - 1], MONTH_NAMES[min_month_full - 1])
    print("season contrast", season_contrast)
    print("by year upper200 mean:", {y: round(v["upper200"]["mean"], 3) for y, v in by_year.items()})

    # ---- c. cross-site deviation at matched dates -------------------------------------------
    lat0, lon0 = site_centre("atl3")
    cross = {}
    for slug in OTHER_SITES:
        o = np.load(CACHE / f"{slug}_ts_profiles.npz")
        od = [str(d) for d in o["dates"]]
        common = [d for d in dates if d in set(od)]
        ia = [dates.index(d) for d in common]; io = [od.index(d) for d in common]
        og = o["depths"].astype(float)
        zo = valid_column_m(o)
        z_common = min(z_max, zo)
        slat, slon = site_centre(slug)
        entry = {"label": sites.SITES[slug]["label"], "site_class": sites.SITES[slug]["site_class"], "centre": [slat, slon],
                 "km": great_circle_km(lat0, lon0, slat, slon), "n_dates": len(common), "valid_column_m": zo, "common_column_m": z_common}
        for key, z_top in (("full", z_common), ("upper200", min(200.0, z_common)), ("upper50", min(50.0, z_common))):
            ma = grid <= z_top + 1e-6
            mo_ = og <= z_top + 1e-6
            assert ma.sum() == mo_.sum() and np.allclose(grid[ma], og[mo_])
            dd = o["c"][io][:, mo_] - c[ia][:, ma]
            per_day = np.std(dd, axis=1)
            entry[f"sigma_{key}"] = float(per_day.mean())
            entry[f"sigma_{key}_p10"] = float(np.percentile(per_day, 10))
            entry[f"sigma_{key}_p90"] = float(np.percentile(per_day, 90))
            entry[f"sigma_{key}_pooled_std"] = float(np.std(dd))
            entry[f"mean_offset_{key}"] = float(np.mean(dd))
            entry[f"column_{key}_m"] = z_top
        cross[slug] = entry
        print(f"{slug:14s} {entry['km']:7.0f} km  column {z_common:6.0f} m  full {entry['sigma_full']:.3f}  upper200 ({entry['column_upper200_m']:.0f} m) "
              f"{entry['sigma_upper200']:.3f}  upper50 {entry['sigma_upper50']:.3f}  offset full {entry['mean_offset_full']:+.1f}")
    heldout = {"n_eval": int(ev["profiles"].shape[0]), "first_eval_date": dates[sites.N_TRAIN], "last_eval_date": dates[-1]}
    for key in masks:
        heldout[f"sigma_{key}"] = spread[key]["eval_about_train_median_per_profile_std_mean"]
        heldout[f"sigma_{key}_p10"] = spread[key]["eval_about_train_median_per_profile_std"]["p10"]
        heldout[f"sigma_{key}_p90"] = spread[key]["eval_about_train_median_per_profile_std"]["p90"]
        heldout[f"sigma_{key}_pooled_std"] = spread[key]["eval_about_train_median_pooled_std"]
    print("held-out block about the training median:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in heldout.items()})

    # ---- d. within-box spatial curve, when the space-time cube exists ---------------------------
    spacetime = CACHE / "atl3_spacetime.npz"
    within_box = "pending (CMEMS down)"
    spatial_arrays = {}
    if spacetime.exists():
        within_box = within_box_curve(spacetime, masks_200=200.0)
        spatial_arrays = within_box.pop("_arrays")
        print("within-box classes:", [(round(e["separation_km"], 1), round(e["full"]["mean"], 3), round(e["upper200"]["mean"], 3)) for e in within_box["spatial"]])
    else:
        print("within-box spatial curve:", within_box)

    out = {
        "source": str(CACHE / "atl3_ts_profiles.npz"), "n_dates": len(dates), "first_date": dates[0], "last_date": dates[-1],
        "stride_days": {"min": int(stride.min()), "max": int(stride.max()), "mean": float(stride.mean())},
        "valid_column_m": z_max, "grid_step_m": sites.DEPTH_GRID_STEP_M, "n_grid_full": int(m_full.sum()), "n_grid_upper200": int(m_200.sum()),
        "definitions": {
            "sigma_dc": "standard deviation over depth (10 m grid, every metre once) of the difference between two profiles; the mean offset is removed",
            "temporal": "all pairs of the 224 patch-mean dates, lag = later minus earlier date in days, binned; mean, p10, p90, median and count over the pairs in the bin",
            "asymptote": f"mean sigma_dc over all pairs with lag > {ASYMPTOTE_MIN_LAG} d, compared with sqrt(2) times the ensemble spread about the training median (two independent draws)",
            "seasonal": "std over depth of (patch-mean profile minus training median) per date, grouped by calendar month over the whole record",
            "cross_site": "sigma_dc between the ATL3 patch-mean profile and the other site's patch-mean profile on the same date, on the column 0 to min(valid columns) (full), 0 to min(200 m, valid column) (upper200) and 0 to 50 m (upper50); mean over dates",
            "heldout": "per-profile std over depth of (held-out profile minus training median), mean over the 45 held-out profiles, and the pooled std",
            "full": f"0 to {z_max:.0f} m", "upper200": "0 to 200 m",
        },
        "reference_levels": {"sigma_target_full": SIGMA_TARGET_FULL, "sigma_ens_full": SIGMA_ENS_FULL, "sigma_ens_upper200": SIGMA_ENS_200},
        "ensemble_spread_same_columns": spread,
        "lag_bin_edges_days": LAG_EDGES, "lag_bin_centres_days": [float(x) for x in centres], "pair_counts": [int(x) for x in temporal["counts"]],
        "n_pairs_total": int(n_pairs), "n_pairs_below_first_edge": int((lag < LAG_EDGES[0]).sum()),
        "temporal": {key: temporal["table"][key] for key in masks},
        "temporal_full_mean": [float(x) for x in mean_full], "temporal_upper200_mean": [float(x) for x in mean_200],
        **crossings, "asymptote": asymptote, "same_season_pairs": annual,
        "seasonal": seasonal, "max_month": max_month, "min_month": min_month, "max_month_full": max_month_full, "min_month_full": min_month_full,
        "season_contrast": season_contrast, "by_year": by_year,
        "cross_site": cross, "heldout_vs_train_median": heldout,
        "within_box": within_box,
    }
    out_dir.mkdir(exist_ok=True)
    (out_dir / "deviation_atl3_record.json").write_text(json.dumps(out, indent=1, default=_json_default))
    q = ("mean", "p10", "p90", "median", "n")
    np.savez(curves_dir / "deviation_atl3_record_curves.npz",
             lag_edges=np.array(LAG_EDGES, float), lag_centres=centres, pair_counts=temporal["counts"],
             t_full=np.array([[e[k] for k in q] for e in temporal["table"]["full"]]),
             t_200=np.array([[e[k] for k in q] for e in temporal["table"]["upper200"]]),
             pair_lag=lag, pair_full=raw["full"], pair_upper200=raw["upper200"],
             months=np.arange(1, 13),
             m_full=np.array([[seasonal[mo]["full"][k] for k in q] + [seasonal[mo]["full_pooled_std"]] for mo in range(1, 13)]),
             m_200=np.array([[seasonal[mo]["upper200"][k] for k in q] + [seasonal[mo]["upper200_pooled_std"]] for mo in range(1, 13)]),
             date_full=per_date["full"], date_upper200=per_date["upper200"], date_month=months, date_year=years,
             cross_slugs=np.array(OTHER_SITES), cross_labels=np.array([cross[s]["label"] for s in OTHER_SITES]),
             cross_class=np.array([cross[s]["site_class"] for s in OTHER_SITES]),
             cross_km=np.array([cross[s]["km"] for s in OTHER_SITES]),
             cross_column_m=np.array([cross[s]["common_column_m"] for s in OTHER_SITES]),
             cross_full=np.array([[cross[s][f"sigma_full{x}"] for x in ("", "_p10", "_p90")] for s in OTHER_SITES]),
             cross_200=np.array([[cross[s][f"sigma_upper200{x}"] for x in ("", "_p10", "_p90")] for s in OTHER_SITES]),
             cross_50=np.array([[cross[s][f"sigma_upper50{x}"] for x in ("", "_p10", "_p90")] for s in OTHER_SITES]),
             heldout_full=np.array([heldout["sigma_full"], heldout["sigma_full_p10"], heldout["sigma_full_p90"]]),
             heldout_200=np.array([heldout["sigma_upper200"], heldout["sigma_upper200_p10"], heldout["sigma_upper200_p90"]]),
             **spatial_arrays)
    print("wrote", out_dir / "deviation_atl3_record.json", "and", curves_dir / "deviation_atl3_record_curves.npz")
    return out


def within_box_curve(path: Path, masks_200: float = 200.0) -> dict:
    """Spatial growth at zero lag inside the ATL3 box, per separation class, as in deviation_timespace.py."""
    d = np.load(path)
    dates, lat, lon, depth, c = d["dates"], d["lat"].astype(float), d["lon"].astype(float), d["depth"].astype(float), d["c"]
    n_t, n_z, n_lat, n_lon = c.shape
    valid_lv = ~np.isnan(c).all(axis=(0, 2, 3))
    z_max = float(depth[valid_lv][-1])
    grid = np.arange(0.0, z_max + 1e-6, sites.DEPTH_GRID_STEP_M)
    m200 = grid <= masks_200
    C = interp_columns(c.reshape(n_t, n_z, n_lat * n_lon), depth, grid)
    cols = [(j, k) for j in range(n_lat) for k in range(n_lon)]
    pair_sep, pair_cls, pairs = [], [], []
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            (j1, k1), (j2, k2) = cols[a], cols[b]
            pairs.append((a, b))
            pair_sep.append(great_circle_km(lat[j1], lon[k1], lat[j2], lon[k2]))
            dj, dk = abs(j1 - j2), abs(k1 - k2)
            pair_cls.append((max(dj, dk), min(dj, dk)))
    pair_sep = np.array(pair_sep)
    classes = sorted(set(pair_cls), key=lambda ab: math.hypot(*ab))
    spatial = []
    for cls in classes:
        idx = [i for i, pc in enumerate(pair_cls) if pc == cls]
        diffs = np.stack([C[:, :, pairs[i][0]] - C[:, :, pairs[i][1]] for i in idx], axis=2)
        entry = {"class": list(cls), "separation_km": float(pair_sep[idx].mean()), "n_pairs": len(idx)}
        for key, mask in (("full", slice(None)), ("upper200", m200)):
            dd = diffs[:, mask, :]
            per_day = np.sqrt(np.nanmean((dd - np.nanmean(dd, axis=(1, 2), keepdims=True)) ** 2, axis=(1, 2)))
            per_day = per_day[~np.isnan(per_day)]
            entry[key] = {**stats(per_day), "pooled_rms": float(np.sqrt(np.nanmean(dd ** 2))), "pooled_std": float(np.nanstd(dd))}
        spatial.append(entry)
    arrays = {"sep_km": np.array([e["separation_km"] for e in spatial]),
              "s_full": np.array([[e["full"][k] for k in ("mean", "p10", "p90", "pooled_rms")] for e in spatial]),
              "s_200": np.array([[e["upper200"][k] for k in ("mean", "p10", "p90", "pooled_rms")] for e in spatial])}
    return {"dataset": str(path), "n_days": int(n_t), "n_columns": int(n_lat * n_lon), "first_date": str(dates[0]), "last_date": str(dates[-1]),
            "valid_column_m": z_max, "spatial": spatial, "_arrays": arrays}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
