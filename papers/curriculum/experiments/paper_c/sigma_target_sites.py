#!/usr/bin/env python
"""Per-site forecast-error sigma_target for the ten Paper C sites.

The published CMEMS GLO12 forecast RMSD of temperature and salinity by depth
layer (sites.RMSD_T/RMSD_S["forecast"], layers sites.RMSD_LAYERS), propagated
through the Mackenzie equation, gives the sound-speed error profile and the
chapter's scalar (Eqs. sigma_c and sigma_target of the sound-speed chapter,
``SSPMismatchSampler.compute_sigma_target_from_rmsd``):

    sigma_c(z) = 1/2 |c(T+sT, S+sS, z) - c(T-sT, S-sS, z)|,
    sigma_target = sqrt( 1/(z_max - z_min) * integral of sigma_c^2 dz ).

The mean profiles are the time mean over a site's training block of the
patch-mean CMEMS profiles saved by build_site_ensemble.py (<site>_ts_profiles.npz),
converted from potential to in-situ temperature before Mackenzie, as in
sigma_target.py. Three columns are evaluated for every site, each with z_max set
to the deepest CMEMS level inside the column so that the denominator is the real
span of the integral (compute_sigma_target_from_rmsd masks the levels at or above
z_max but divides by z_max - z_min, so a z_max between levels understates the value):

* ``sigma_target_m_s``      the site's valid CMEMS column (deepest level with valid T and S),
* ``sigma_target_wet_m_s``  the wet column, min(valid column, median GEBCO seabed of the box),
* ``sigma_target_200m_m_s`` the upper ocean, min(200 m, valid column).

The data live in the checkout that holds experiments/paper_c/cache; run this
script with that checkout as the working directory (``--root`` overrides it) and
the result is written beside the data, to experiments/paper_c/output/sigma_target_sites.json,
which sites.ocean_block(observed="forecast") reads for ssp_mismatch.sigma_target.
Sanity: ATL3 (forecast table, in-situ temperature, valid column) is 1.44 m/s, the
value of the existing sigma_target.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sites  # noqa: E402
from sigma_target import rmsd_on_levels  # noqa: E402

from marlin.ocean.sound_speed import insitu_temperature  # noqa: E402
from marlin.ocean.ssp_sampler import SSPMismatchSampler  # noqa: E402

SITE_ORDER = ["atl3", "natl", "ne_pacific", "indian_ocean", "celtic_sea", "nw_australia",
              "grand_banks", "north_sea", "yellow_sea", "persian_gulf"]
TABLE = "forecast"
UPPER_M = 200.0

METHOD = (
    "sigma_c(z) = 1/2 |c(T+sT,S+sS,z) - c(T-sT,S-sS,z)| with the Mackenzie equation on the CMEMS levels of the "
    "training-block time mean of the patch-mean profiles (<site>_ts_profiles.npz, first N_TRAIN dates), potential "
    "temperature converted to in-situ (TEOS-10) before Mackenzie; sT, sS the CMEMS GLO12 FORECAST RMSD layer table "
    "(sites.RMSD_T/RMSD_S['forecast']) interpolated at the layer midpoints; sigma_target = sqrt(mean of sigma_c^2 over "
    "the column, trapezoidal), SSPMismatchSampler.compute_sigma_target_from_rmsd with z_min = the first level and z_max "
    "= the deepest level inside the column so the denominator is the real span. Columns: valid CMEMS column (deepest "
    "level with valid T and S), wet column min(valid, median GEBCO seabed), upper ocean min(200 m, valid)."
)


def data_root(root: str | None) -> Path:
    """The checkout holding experiments/paper_c/cache: --root, else the working directory, else this checkout."""
    if root:
        return Path(root).resolve()
    rel = Path("experiments") / "paper_c" / "cache"
    if (Path.cwd() / rel).is_dir():
        return Path.cwd()
    return sites.REPO


def training_mean(ts_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[str]]:
    """Time-mean potential temperature and salinity over the training block, on the CMEMS levels."""
    d = np.load(ts_path, allow_pickle=True)
    n = d["c"].shape[0]
    n_train = sites.N_TRAIN if n == sites.N_TRAIN + sites.N_EVAL else int(round(n * sites.N_TRAIN / (sites.N_TRAIN + sites.N_EVAL)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # levels below the valid column are NaN on every date
        T_pot = np.nanmean(d["T_pot"][:n_train], axis=0).astype(float)
        S = np.nanmean(d["S"][:n_train], axis=0).astype(float)
    depths = np.asarray(d["cmems_depths"], dtype=float)
    return T_pot, S, depths, int(n_train), [str(d["dates"][0]), str(d["dates"][n_train - 1])]


def deepest_level_at_most(depths: np.ndarray, cap: float) -> float:
    """The deepest level not below ``cap``: the z_max that makes the denominator the real span."""
    inside = depths[depths <= cap]
    if inside.size < 2:
        raise ValueError(f"fewer than two levels at or above {cap} m")
    return float(inside[-1])


def site_sigma(key: str, root: Path) -> dict:
    site = sites.SITES[key]
    cache = root / "experiments" / "paper_c" / "cache"
    T_pot, S, depths, n_train, dates = training_mean(cache / f"{key}_ts_profiles.npz")
    report = json.loads((cache / f"{key}_site_report.json").read_text())

    valid = np.isfinite(T_pot) & np.isfinite(S)
    z, Tp, Sv = depths[valid], T_pot[valid], S[valid]
    lat = 0.5 * (site["region"]["lat_min"] + site["region"]["lat_max"])
    Ti = insitu_temperature(Tp, Sv, z, lat)
    sT, sS = rmsd_on_levels(z, TABLE)

    valid_m = float(z[-1])
    report_valid = float(report["cmems_valid_column_m"])
    if abs(report_valid - valid_m) > 1.0:
        print(f"  warning: {key} valid column from data {valid_m:.2f} m differs from site_report {report_valid:.2f} m")
    seabed_m = float(report["seabed"]["median_depth_m"])
    wet_m = min(valid_m, seabed_m)
    upper_m = min(UPPER_M, valid_m)

    def sigma(cap: float) -> tuple[float, float]:
        z_max = deepest_level_at_most(z, cap)
        return SSPMismatchSampler.compute_sigma_target_from_rmsd(Ti, Sv, z, sT, sS, z_min=float(z[0]), z_max=z_max), z_max

    s_valid, z_valid = sigma(valid_m)
    s_wet, z_wet = sigma(wet_m)
    s_upper, z_upper = sigma(upper_m)
    return {
        "sigma_target_m_s": s_valid,
        "sigma_target_wet_m_s": s_wet,
        "sigma_target_200m_m_s": s_upper,
        "valid_column_m": valid_m,
        "wet_column_m": wet_m,
        "n_levels": int(z.size),
        "table": TABLE,
        "temperature": "insitu",
        "median_seabed_m": seabed_m,
        "integration_z_max_m": {"valid": z_valid, "wet": z_wet, "200m": z_upper},
        "n_train_dates": n_train,
        "train_dates": dates,
        "latitude": lat,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="checkout holding experiments/paper_c/cache (default: the working directory if it does, else this one)")
    args = ap.parse_args()
    root = data_root(args.root)

    out: dict = {"_method": METHOD}
    for key in SITE_ORDER:
        ts = root / "experiments" / "paper_c" / "cache" / f"{key}_ts_profiles.npz"
        if not ts.exists():
            print(f"{key}: no ts_profiles at {ts} (run build_site_ensemble.py)")
            continue
        out[key] = site_sigma(key, root)

    out_dir = root / "experiments" / "paper_c" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sigma_target_sites.json"
    path.write_text(json.dumps(out, indent=2))

    print(f"\nsigma_target per site: {TABLE} RMSD table, in-situ temperature, training-block mean (m/s)")
    print(f"{'site':14s} {'valid_m':>8s} {'wet_m':>8s} {'z200_m':>7s} {'n_lev':>5s} {'valid':>7s} {'wet':>7s} {'0-200m':>7s}")
    for key in SITE_ORDER:
        r = out.get(key)
        if not isinstance(r, dict):
            continue
        print(f"{key:14s} {r['integration_z_max_m']['valid']:8.1f} {r['integration_z_max_m']['wet']:8.1f} "
              f"{r['integration_z_max_m']['200m']:7.1f} {r['n_levels']:5d} {r['sigma_target_m_s']:7.3f} "
              f"{r['sigma_target_wet_m_s']:7.3f} {r['sigma_target_200m_m_s']:7.3f}")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
