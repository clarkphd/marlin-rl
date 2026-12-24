"""Site definitions for the Paper C multi-site protocol.

A site is a geographic patch with its own CMEMS ensemble, seabed and
sediment. The two sites of the paper share one ground size (about
44 km x 44 km): ATL3 is 0.4 x 0.4 deg at the equator, and NATL is
0.4 deg of latitude by 0.5 deg of longitude at 36.5 N, because a degree
of longitude there is only 0.80 of a degree of latitude. The paper text
of 5 Oct 2026 still says "0.4 x 0.4 deg" for NATL; see the Day 1 report.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
PAPER_B_CACHE = REPO / "experiments" / "paper_b" / "cache"
#: The global GEBCO_2024 grid (sub-ice topography, netCDF, https://www.gebco.net). Only the cut-outs in cache/ are needed to rebuild.
GEBCO_FULL = Path(os.environ.get("MARLIN_GEBCO", "GEBCO_2024_sub_ice_topo.nc")).expanduser()

# Pool construction, identical to experiments/paper_b (SSPMismatchSampler.build_from_region
# with year=2025 and n_days=250: 250 dates at a fixed stride across 2022-01-01..2025-12-31,
# of which the ones before the CMEMS analysis start on 2022-06-01 are skipped -> 224).
POOL_YEAR = 2025
POOL_N_DAYS = 250
# Time-blocked split used for ATL3 on 10 Jul 2026: first 179 profiles train, last 45 held out.
N_TRAIN = 179
N_EVAL = 45
# Simulation depth grid of the ATL3 pool (vertical_m = 10, 0..5720 m).
DEPTH_GRID_MAX_M = 5720.0
DEPTH_GRID_STEP_M = 10.0

import math
import os
import os


def _box(lat: float, lon: float) -> dict:
    """The 44 km box of the system paper's transfer test: 0.4 deg of latitude, longitude scaled by 1/cos(lat)."""
    dl = 0.2 / math.cos(math.radians(lat))
    return {"lat_min": lat - 0.2, "lat_max": lat + 0.2, "lon_min": lon - dl, "lon_max": lon + dl}


# The nine comparison sites of the system paper (experiments/paper_a/evaluate_transfer_sites.py),
# grouped shallow / shelf / deep. The pool depth grid stops a few hundred metres below the
# deepest seabed of the box on shelf and shallow sites so the PE grid stays short.
NINE_SITES = [
    ("Southern North Sea", "north_sea", 54.0, 3.0, "shallow", 200.0),
    ("Yellow Sea", "yellow_sea", 35.0, 123.0, "shallow", 200.0),
    ("Persian Gulf", "persian_gulf", 26.5, 52.0, "shallow", 200.0),
    ("Celtic Sea", "celtic_sea", 49.5, -7.5, "shelf", 600.0),
    ("Grand Banks", "grand_banks", 45.0, -51.0, "shelf", 600.0),
    ("North-west Australia", "nw_australia", -19.5, 117.0, "shelf", 600.0),
    ("North-east Pacific", "ne_pacific", 30.0, -140.0, "deep", DEPTH_GRID_MAX_M),
    ("Central Indian Ocean", "indian_ocean", -10.0, 80.0, "deep", DEPTH_GRID_MAX_M),
]

SITES = {
    "atl3": {
        "label": "ATL3 (central equatorial Atlantic)",
        "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
        "gebco_subset": PAPER_B_CACHE / "gebco_atl3_subset.nc",
        "pool_full": PAPER_B_CACHE / "atl3_pool_full.npz",
        "pool_train": PAPER_B_CACHE / "atl3_train_tb.npz",
        "pool_eval": PAPER_B_CACHE / "atl3_eval_tb.npz",
        "flat_depth_m": 4924.0,
    },
    "natl": {
        "label": "NATL (mid-latitude North Atlantic)",
        "region": {"lat_min": 36.3, "lat_max": 36.7, "lon_min": -39.75, "lon_max": -39.25},
        "gebco_subset": CACHE / "gebco_natl_subset.nc",
        "pool_full": CACHE / "natl_pool_full.npz",
        "pool_train": CACHE / "natl_train_tb.npz",
        "pool_eval": CACHE / "natl_eval_tb.npz",
        "flat_depth_m": None,  # set from the GEBCO median by build_site_ensemble.py
    },
}
for _name, _slug, _lat, _lon, _cls, _zmax in NINE_SITES:
    SITES[_slug] = {
        "label": f"{_name} ({_cls})",
        "site_class": _cls,
        "region": _box(_lat, _lon),
        "gebco_subset": CACHE / f"gebco_{_slug}_subset.nc",
        "pool_full": CACHE / f"{_slug}_pool_full.npz",
        "pool_train": CACHE / f"{_slug}_train_tb.npz",
        "pool_eval": CACHE / f"{_slug}_eval_tb.npz",
        "flat_depth_m": None,
        "depth_grid_max_m": _zmax,
    }
SITES["atl3"]["site_class"] = "deep"
SITES["natl"]["site_class"] = "deep"

# CMEMS GLO12 quality-assessment RMSD layer tables (Drevillon et al. 2023),
# as used by dev/sim_to_real/sampling_scripts/fig13_sound_speed_rmsd_from_ts.py.
RMSD_LAYERS = [(0, 5), (5, 100), (100, 300), (300, 800), (800, 2000), (2000, 5000)]
RMSD_T = {
    "hindcast": [0.51, 0.79, 0.72, 0.39, 0.18, 0.28],
    "forecast": [0.59, 0.94, 0.86, 0.48, 0.20, 0.28],
}
RMSD_S = {
    "hindcast": [0.36, 0.21, 0.12, 0.064, 0.033, 0.009],
    "forecast": [0.39, 0.24, 0.15, 0.077, 0.037, 0.009],
}


def site_report(site: str) -> dict:
    import json
    return json.loads((CACHE / f"{site}_site_report.json").read_text())


# Per-site forecast-error sigma_target (sigma_target_sites.py): the FORECAST RMSD table with
# in-situ temperature over the site's valid CMEMS column.
SIGMA_TARGET_SITES = Path("experiments") / "paper_c" / "output" / "sigma_target_sites.json"


def forecast_sigma_target(site: str) -> float:
    """The site's sigma_target (m/s) for observed = 'forecast' or 'selected', from sigma_target_sites.json.

    The file is looked for relative to the repository root, then relative to the
    working directory (the data checkout, as the pool path is resolved), and a
    missing file or site is an error rather than a silent default.
    """
    import json
    candidates = [REPO / SIGMA_TARGET_SITES, Path.cwd() / SIGMA_TARGET_SITES]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"observed = 'forecast' needs {SIGMA_TARGET_SITES} (tried {candidates[0]} and {candidates[1]}); "
            "run experiments/paper_c/sigma_target_sites.py from the checkout that holds the site caches"
        )
    table = json.loads(path.read_text())
    if site not in table or "sigma_target_m_s" not in table[site]:
        present = sorted(k for k in table if not k.startswith("_"))
        raise KeyError(f"site {site!r} has no sigma_target_m_s in {path}; sites present: {present}")
    value = float(table[site]["sigma_target_m_s"])
    if not value > 0.0:
        raise ValueError(f"sigma_target_m_s for {site!r} in {path} is {value}, not > 0")
    return value


def ocean_block(site: str, scale: float, pool: str = "pool_train", range_dependent: bool = False,
                observed: str = "median", lag_days_max: float | None = None, lag_days_min: float = 1.0,
                real_seabed: bool = False) -> dict:
    """Mismatch-ocean config block for a site, in the layout of paper_b's ATL3_OCEAN.

    Range-independent (default): flat seabed at the site's median GEBCO depth.
    ``range_dependent=True``: the real GEBCO seabed from the site's subset file,
    for propagation mode ``full`` (the Range-dependent setting). Either way the
    blended profile at severity ``scale`` is drawn from the named pool on a 1 km
    horizontal grid, and shelf and shallow sites cut the vertical grid a few
    hundred metres below their deepest seabed.
    """
    s = SITES[site]
    rep = site_report(site) if (s["flat_depth_m"] is None or range_dependent) else None
    depth = s["flat_depth_m"] if s["flat_depth_m"] is not None else rep["seabed"]["median_depth_m"]
    if range_dependent or real_seabed:
        # The real GEBCO seabed: along the bearing in the Range-dependent setting, and for the
        # platform's seabed clamp and the seabed observation in the Range-independent setting
        # (whose field is solved over a flat seabed at the box's median depth).
        seabed = {"gebco_path": str(Path(s["gebco_subset"]).resolve().relative_to(REPO)), "bathymetry": {"type": "gebco"}}
    else:
        seabed = {"gebco_path": None, "bathymetry": {"type": "flat", "depth_m": float(depth)}}
    obs = {"observed_profile": observed}
    if observed == "lagged":
        obs.update({"lag_days_min": float(lag_days_min), "lag_days_max": float(lag_days_max)})
    # Only the forecast-error estimates ('forecast', 'selected') set sigma_target (the error
    # spread); the other modes leave it None, so an archived pool is never histogram-matched.
    sigma_target = forecast_sigma_target(site) if observed in ("forecast", "selected") else None
    z_max = s.get("depth_grid_max_m")
    extra = {"max_depth_m": float(z_max)} if z_max is not None and z_max < DEPTH_GRID_MAX_M else {}
    return {
        "type": "mismatch",
        "region": dict(s["region"]),
        "time": {"year": 2025, "month": 6, "day": 15},
        **seabed,
        **extra,
        "ssp_mismatch": {
            "enabled": True,
            "sigma_target": sigma_target,
            "n_profiles": POOL_N_DAYS,
            "profile_cache": str(Path(s[pool]).resolve().relative_to(REPO)),
            "mismatch_scale": float(scale),
            **obs,
        },
        "resolution": {"horizontal_m": 1000.0},
    }
