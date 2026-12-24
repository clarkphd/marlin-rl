#!/usr/bin/env python
"""Build a site's CMEMS sound speed ensemble, time-blocked split, seabed and sediment record.

Replicates ``SSPMismatchSampler.build_from_region`` (which built the ATL3 pool on
10 Jul 2026) date for date, but also keeps each date's patch-mean potential
temperature and salinity at the CMEMS levels so that sigma_target can be computed
from the same ensemble (``sigma_target.py``).

Outputs in experiments/paper_c/cache/:
  <site>_ts_profiles.npz   dates, cmems_depths, T_pot, S (patch means per date), depths, c
  <site>_pool_full.npz     depths, profiles, median           (paper_b/cache layout)
  <site>_train_tb.npz      first N_TRAIN profiles, median of the training block
  <site>_eval_tb.npz       last N_EVAL profiles, median = training-block median
  gebco_<site>_subset.nc   GEBCO 2024 subset with a 0.05 deg margin (what RealOcean reads)
  <site>_site_report.json  spreads, seabed statistics, sediment class, dates

With ``--check`` the rebuilt pool is compared with the archived pool of the site
(ATL3: paper_b/cache/atl3_pool_full.npz) and nothing is overwritten in paper_b.

Usage:
  python experiments/paper_c/build_site_ensemble.py --site natl
  python experiments/paper_c/build_site_ensemble.py --site atl3 --check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sites  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("paper_c.sites")


def pool_dates(year: int, n_days: int) -> list[datetime]:
    """The date list of SSPMismatchSampler.build_from_region, verbatim."""
    window_days = 4 * 365
    end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
    start_date = end_date - timedelta(days=window_days - 1)
    stride_days = 1.0 if n_days <= 1 else (window_days - 1) / (n_days - 1)
    return [start_date + timedelta(days=int(round(i * stride_days))) for i in range(n_days)]


def download_profiles(region: dict, dates: list[datetime], target_depths: np.ndarray):
    import copernicusmarine as cm
    from marlin.ocean.sound_speed import mackenzie_ssp_from_potential as mack

    lat_c = 0.5 * (region["lat_min"] + region["lat_max"])
    kept_dates, T_list, S_list, c_list, D_ref = [], [], [], [], None
    for i, date in enumerate(dates):
        date_str = date.strftime("%Y-%m-%d")
        t0 = time.time()
        try:
            ds_t = cm.open_dataset(
                dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i", variables=["thetao"],
                minimum_latitude=region["lat_min"], maximum_latitude=region["lat_max"],
                minimum_longitude=region["lon_min"], maximum_longitude=region["lon_max"],
                start_datetime=date_str, end_datetime=date_str)
            ds_s = cm.open_dataset(
                dataset_id="cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i", variables=["so"],
                minimum_latitude=region["lat_min"], maximum_latitude=region["lat_max"],
                minimum_longitude=region["lon_min"], maximum_longitude=region["lon_max"],
                start_datetime=date_str, end_datetime=date_str)
            T = ds_t["thetao"].isel(time=0).mean(dim=["latitude", "longitude"]).values
            S = ds_s["so"].isel(time=0).mean(dim=["latitude", "longitude"]).values
            D = ds_t["depth"].values
            ds_t.close(); ds_s.close()
        except Exception as exc:  # noqa: BLE001
            log.warning("Skipping day %s: %s", date_str, str(exc)[:120])
            continue
        valid = ~(np.isnan(T) | np.isnan(S))
        if valid.sum() < 5:
            log.warning("Skipping day %s: fewer than 5 valid levels", date_str)
            continue
        if D_ref is None:
            D_ref = D
        ss = mack(T[valid], S[valid], D[valid], lat_c)
        c_list.append(np.interp(target_depths, D[valid], ss))
        T_list.append(T); S_list.append(S); kept_dates.append(date_str)
        log.info("%3d/%d %s  %d valid levels  %.1fs", i + 1, len(dates), date_str, valid.sum(), time.time() - t0)
    if not c_list:
        raise RuntimeError("no profiles downloaded")
    return kept_dates, D_ref, np.array(T_list), np.array(S_list), np.array(c_list)


def spreads(profiles: np.ndarray, median: np.ndarray, depths: np.ndarray) -> dict:
    dev = profiles - median[None, :]
    return {
        "full_column_m_s": float(np.std(dev)),
        "upper_200m_m_s": float(np.std(dev[:, depths <= 200.0])),
        "column_3900m_m_s": float(np.std(dev[:, depths <= 3900.0])),
        "column_4924m_m_s": float(np.std(dev[:, depths <= 4924.0])),
        "n": int(profiles.shape[0]),
    }


def seabed_record(site: dict, out_nc: Path) -> dict:
    import xarray as xr
    from marlin.data.gebco import gebco_to_depth

    reg = site["region"]
    src = site["gebco_subset"] if Path(site["gebco_subset"]).exists() and site["gebco_subset"] != out_nc else sites.GEBCO_FULL
    ds = xr.open_dataset(src)
    lat_var = "lat" if "lat" in ds else "latitude"
    lon_var = "lon" if "lon" in ds else "longitude"
    m = 0.05
    sub = ds.sel({lat_var: slice(reg["lat_min"] - m, reg["lat_max"] + m),
                  lon_var: slice(reg["lon_min"] - m, reg["lon_max"] + m)})
    if not out_nc.exists():
        sub.to_netcdf(out_nc)
        log.info("wrote %s", out_nc)
    inner = sub.sel({lat_var: slice(reg["lat_min"], reg["lat_max"]),
                     lon_var: slice(reg["lon_min"], reg["lon_max"])})
    depth = gebco_to_depth(np.asarray(inner["elevation"].values, dtype=float))
    water = depth[depth > 0]
    return {
        "source": str(src),
        "subset": str(out_nc),
        "n_cells": int(depth.size),
        "land_fraction": float(np.mean(depth <= 0)),
        "min_depth_m": float(water.min()),
        "max_depth_m": float(water.max()),
        "median_depth_m": float(np.median(water)),
        "mean_depth_m": float(water.mean()),
        "std_depth_m": float(water.std()),
    }


def sediment_record(site: dict) -> dict:
    from marlin.ocean.sediment import SedimentDB, properties_for_code

    reg = site["region"]
    db = SedimentDB()
    lats = np.linspace(reg["lat_min"], reg["lat_max"], 21)
    lons = np.linspace(reg["lon_min"], reg["lon_max"], 21)
    codes = [db.code_at(la, lo) for la in lats for lo in lons]
    codes = [c for c in codes if c is not None]
    counts = {int(c): codes.count(c) for c in set(codes)}
    mode = max(counts, key=counts.get) if counts else None
    props = properties_for_code(mode) if mode is not None else None
    centre = db.get_properties(0.5 * (reg["lat_min"] + reg["lat_max"]), 0.5 * (reg["lon_min"] + reg["lon_max"]))
    return {
        "code_counts": counts,
        "modal_code": mode,
        "modal_class": None if props is None else props.name,
        "modal_properties": None if props is None else {"density": props.density, "ssr": props.ssr, "attenuation": props.attenuation, "phi": props.phi},
        "centre_class": centre.name,
        "centre_properties": {"density": centre.density, "ssr": centre.ssr, "attenuation": centre.attenuation},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=sorted(sites.SITES))
    ap.add_argument("--check", action="store_true", help="compare with the archived pool, write nothing into paper_b")
    ap.add_argument("--skip-download", action="store_true", help="reuse <site>_ts_profiles.npz")
    args = ap.parse_args()
    site = sites.SITES[args.site]
    reg = site["region"]
    cache = sites.CACHE
    cache.mkdir(parents=True, exist_ok=True)
    z_max = float(site.get("depth_grid_max_m", sites.DEPTH_GRID_MAX_M))
    depths = np.arange(0.0, z_max + sites.DEPTH_GRID_STEP_M / 2, sites.DEPTH_GRID_STEP_M)

    ts_path = cache / f"{args.site}_ts_profiles.npz"
    if args.skip_download and ts_path.exists():
        d = np.load(ts_path, allow_pickle=True)
        dates, D, T, S, c = list(d["dates"]), d["cmems_depths"], d["T_pot"], d["S"], d["c"]
    else:
        dates, D, T, S, c = download_profiles(reg, pool_dates(sites.POOL_YEAR, sites.POOL_N_DAYS), depths)
        np.savez(ts_path, dates=np.array(dates), cmems_depths=D, T_pot=T, S=S, c=c, depths=depths,
                 region=json.dumps(reg))
        log.info("wrote %s (%d profiles)", ts_path, len(dates))

    n = c.shape[0]
    n_train = sites.N_TRAIN if n == sites.N_TRAIN + sites.N_EVAL else int(round(n * sites.N_TRAIN / (sites.N_TRAIN + sites.N_EVAL)))
    train, evalp = c[:n_train], c[n_train:]
    med_train = np.median(train, axis=0)
    med_full = np.median(c, axis=0)

    report = {
        "site": args.site, "label": site["label"], "region": reg,
        "ground_size_km": {
            "north_south": 111.32 * (reg["lat_max"] - reg["lat_min"]),
            "east_west": 111.32 * np.cos(np.radians(0.5 * (reg["lat_min"] + reg["lat_max"]))) * (reg["lon_max"] - reg["lon_min"]),
        },
        "pool": {"n_dates_requested": sites.POOL_N_DAYS, "n_profiles": int(n),
                 "first_date": dates[0], "last_date": dates[-1],
                 "n_train": int(n_train), "n_eval": int(n - n_train),
                 "train_last_date": dates[n_train - 1], "eval_first_date": dates[n_train],
                 "train_months": round((datetime.fromisoformat(dates[n_train - 1]) - datetime.fromisoformat(dates[0])).days / 30.44, 1),
                 "eval_months": round((datetime.fromisoformat(dates[-1]) - datetime.fromisoformat(dates[n_train])).days / 30.44, 1)},
        "spread_full_about_full_median": spreads(c, med_full, depths),
        "spread_train_about_train_median": spreads(train, med_train, depths),
        "spread_eval_about_train_median": spreads(evalp, med_train, depths),
        "cmems_valid_column_m": float(np.nanmax(np.where(np.all(np.isfinite(T), axis=0), D, np.nan))),
    }

    if args.check and Path(site["pool_full"]).exists():
        ref = np.load(site["pool_full"])
        same_n = ref["profiles"].shape[0] == n
        diff = float(np.max(np.abs(ref["profiles"] - c))) if same_n else None
        report["check_against_archived"] = {
            "archived": str(site["pool_full"]), "same_count": bool(same_n), "max_abs_diff_m_s": diff,
            "archived_spread_full": float(np.std(ref["profiles"] - ref["median"][None, :])),
        }
        log.info("CHECK: archived n=%d rebuilt n=%d max|diff|=%s", ref["profiles"].shape[0], n, diff)
    else:
        dates_arr = np.array(dates)
        np.savez(site["pool_full"], depths=depths, profiles=c, median=med_full, dates=dates_arr)
        np.savez(site["pool_train"], depths=depths, profiles=train, median=med_train, dates=dates_arr[:n_train])
        np.savez(site["pool_eval"], depths=depths, profiles=evalp, median=med_train, dates=dates_arr[n_train:])
        log.info("wrote %s, %s, %s", site["pool_full"], site["pool_train"], site["pool_eval"])

    out_nc = Path(site["gebco_subset"])
    report["seabed"] = seabed_record(site, out_nc)
    report["sediment"] = sediment_record(site)
    report["dates"] = dates
    rep_path = cache / f"{args.site}_site_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", rep_path)
    print(json.dumps({k: v for k, v in report.items() if k != "dates"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
