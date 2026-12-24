#!/usr/bin/env python
"""sigma_target: CMEMS temperature and salinity RMSD propagated through Mackenzie.

Implements Eqs. (sigma_c) and (sigma_target) of the Paper C manuscript with
``SSPMismatchSampler.compute_sigma_target_from_rmsd``:
    sigma_c(z) = 1/2 |c(T+sT, S+sS, z) - c(T-sT, S-sS, z)|,
    sigma_target = sqrt( mean over the column of sigma_c^2 ).
The mean profiles are the time mean over a site's training block of the
patch-mean CMEMS profiles saved by build_site_ensemble.py, converted to in-situ
temperature before Mackenzie (CMEMS serves potential temperature).

Also reproduces the 1.34 m/s figure of the standalone Paper C draft from the
T7 CMEMS cache of the 31 N, 44 W box used by
dev/sim_to_real/sampling_scripts/fig13_sound_speed_rmsd_from_ts.py, with that
script's own recipe (layer-thickness-weighted mean of |c(T+sT,S+sS) - c(T,S)| at
the layer midpoints, potential temperature fed to Mackenzie directly).

Writes experiments/paper_c/output/sigma_target.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sites  # noqa: E402

from marlin.ocean.sound_speed import insitu_temperature, mackenzie_ssp  # noqa: E402
from marlin.ocean.ssp_sampler import SSPMismatchSampler  # noqa: E402
import paths  # noqa: E402  (every location; see paths.py)

T7_CACHE = paths.SSP_CACHE / "ssp_cache_86201020a336"  # 30.5-31.5 N, 44.5-43.5 W


def rmsd_on_levels(depths: np.ndarray, table: str):
    mids = np.array([0.5 * (a + b) for a, b in sites.RMSD_LAYERS])
    return (np.interp(depths, mids, sites.RMSD_T[table]), np.interp(depths, mids, sites.RMSD_S[table]))


def columns(depths: np.ndarray, z_valid: float) -> dict:
    cols = {"valid_column": (float(depths[0]), float(z_valid)), "upper_200m": (float(depths[0]), 200.0)}
    for z in (3900.0, 4924.0):
        if z <= z_valid:
            cols[f"column_{int(z)}m"] = (float(depths[0]), z)
    return cols


def site_sigma(T_pot: np.ndarray, S: np.ndarray, depths: np.ndarray, lat: float) -> dict:
    """All sigma_target variants for one mean profile pair (T_pot, S) on CMEMS levels."""
    valid = np.isfinite(T_pot) & np.isfinite(S)
    z, Tp, Sv = depths[valid], T_pot[valid], S[valid]
    Ti = insitu_temperature(Tp, Sv, z, lat)
    out = {"valid_column_m": float(z[-1]), "n_levels": int(z.size)}
    for table in ("hindcast", "forecast"):
        sT, sS = rmsd_on_levels(z, table)
        for tname, Tm in (("insitu", Ti), ("potential", Tp)):
            c_plus = mackenzie_ssp(Tm + sT, Sv + sS, z)
            c_minus = mackenzie_ssp(Tm - sT, Sv - sS, z)
            sigma_c = 0.5 * np.abs(c_plus - c_minus)
            rec = {"sigma_c_profile_m_s": {f"{d:.0f}": float(s) for d, s in zip(z, sigma_c)}}
            for cname, (z0, z1) in columns(z, z[-1]).items():
                rec[cname] = SSPMismatchSampler.compute_sigma_target_from_rmsd(Tm, Sv, z, sT, sS, z_min=z0, z_max=z1)
            out[f"{table}_{tname}"] = rec
    return out


def fig13_recipe(T_pot: np.ndarray, S: np.ndarray, depths: np.ndarray) -> dict:
    """The dev-script recipe behind the 1.34 m/s figure, for the record."""
    mids = np.array([0.5 * (a + b) for a, b in sites.RMSD_LAYERS])
    thick = np.array([b - a for a, b in sites.RMSD_LAYERS], dtype=float)
    valid = np.isfinite(T_pot) & np.isfinite(S)
    Tm = np.interp(mids, depths[valid], T_pot[valid])
    Sm = np.interp(mids, depths[valid], S[valid])
    out = {}
    for table in ("hindcast", "forecast"):
        sT, sS = np.array(sites.RMSD_T[table]), np.array(sites.RMSD_S[table])
        c_mean = mackenzie_ssp(Tm, Sm, mids)
        offset = np.abs(mackenzie_ssp(Tm + sT, Sm + sS, mids) - c_mean)
        direct = mackenzie_ssp(sT, sS, mids)  # the script's "direct RMSD" sanity variant
        out[table] = {
            "mean_offset_layer_weighted_m_s": float(np.sum(offset * thick) / thick.sum()),
            "direct_layer_weighted_m_s": float(np.sum(direct * thick) / thick.sum()),
            "mean_offset_rms_layer_weighted_m_s": float(np.sqrt(np.sum(offset**2 * thick) / thick.sum())),
        }
    return out


def main() -> int:
    out = {}
    # 1. Reproduction of the 1.34 m/s figure (31 N, 44 W, 1 deg box, full CMEMS period in the cache).
    if (T7_CACHE.parent / (T7_CACHE.name + "_temp.nc")).exists():
        import xarray as xr
        dt = xr.open_dataset(T7_CACHE.parent / (T7_CACHE.name + "_temp.nc"))
        dsal = xr.open_dataset(T7_CACHE.parent / (T7_CACHE.name + "_sal.nc"))
        Tm = dt["thetao"].mean(dim=("time", "latitude", "longitude"), skipna=True).values.astype(float)
        Sm = dsal["so"].mean(dim=("time", "latitude", "longitude"), skipna=True).values.astype(float)
        D = dt["depth"].values.astype(float)
        meta = json.loads((T7_CACHE.parent / (T7_CACHE.name + "_metadata.json")).read_text())
        out["reproduction_31N_44W"] = {
            "cache": str(T7_CACHE), "region": {k: meta[k] for k in ("lat_min", "lat_max", "lon_min", "lon_max")},
            "period": [meta["start_date"], meta["end_date"]], "n_times": meta["n_times"],
            "fig13_recipe": fig13_recipe(Tm, Sm, D),
            "paper_equation": site_sigma(Tm, Sm, D, 31.0),
        }
    else:
        out["reproduction_31N_44W"] = "T7 cache not mounted"

    # 2. Sites from the paper_c ensembles (training block only).
    for key, site in sites.SITES.items():
        ts = sites.CACHE / f"{key}_ts_profiles.npz"
        if not ts.exists():
            out[key] = "no ts_profiles (run build_site_ensemble.py)"
            continue
        d = np.load(ts, allow_pickle=True)
        n = d["c"].shape[0]
        n_train = sites.N_TRAIN if n == sites.N_TRAIN + sites.N_EVAL else int(round(n * sites.N_TRAIN / (sites.N_TRAIN + sites.N_EVAL)))
        Tm = np.nanmean(d["T_pot"][:n_train], axis=0)
        Sm = np.nanmean(d["S"][:n_train], axis=0)
        lat = 0.5 * (site["region"]["lat_min"] + site["region"]["lat_max"])
        out[key] = {
            "region": site["region"], "n_train_dates": int(n_train),
            "dates": [str(d["dates"][0]), str(d["dates"][n_train - 1])],
            "fig13_recipe": fig13_recipe(Tm, Sm, d["cmems_depths"]),
            "paper_equation": site_sigma(Tm, Sm, d["cmems_depths"], lat),
        }

    (sites.HERE / "output").mkdir(exist_ok=True)
    path = sites.HERE / "output" / "sigma_target.json"
    path.write_text(json.dumps(out, indent=2))

    def show(label, rec):
        if isinstance(rec, str):
            print(f"{label}: {rec}"); return
        pe = rec["paper_equation"]
        print(f"\n{label}  (valid column {pe['valid_column_m']:.0f} m)")
        print("  fig13 recipe, layer-weighted mean |dc| (hindcast / forecast): "
              f"{rec['fig13_recipe']['hindcast']['mean_offset_layer_weighted_m_s']:.3f} / "
              f"{rec['fig13_recipe']['forecast']['mean_offset_layer_weighted_m_s']:.3f} m/s")
        for k in ("hindcast_insitu", "forecast_insitu", "hindcast_potential"):
            cols = {c: v for c, v in pe[k].items() if c != "sigma_c_profile_m_s"}
            print(f"  paper Eq, {k:20s}: " + "  ".join(f"{c}={v:.3f}" for c, v in cols.items()))

    for k, v in out.items():
        show(k, v)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
