"""The nine comparison sites and the search task moved to each of them.

The sites span shallow, shelf and deep water (Table S1 of the paper). Each is
the ATL3 box moved to the site: 0.4 degrees of latitude, the longitude span
scaled by 1/cos(latitude) so the box stays 44 km square, with the site's
GEBCO seabed and its CMEMS temperature and salinity on :data:`DATE`.
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import paths
from .numerics import converged

DATE = {"year": 2025, "month": 6, "day": 15, "hour": 0}

# (name, slug, latitude, longitude, depth class)
SITES = [
    ("Southern North Sea", "north_sea", 54.0, 3.0, "shallow"),
    ("Yellow Sea", "yellow_sea", 35.0, 123.0, "shallow"),
    ("Persian Gulf", "persian_gulf", 26.5, 52.0, "shallow"),
    ("Celtic Sea", "celtic_sea", 49.5, -7.5, "shelf"),
    ("Grand Banks", "grand_banks", 45.0, -51.0, "shelf"),
    ("North-west Australia", "nw_australia", -19.5, 117.0, "shelf"),
    ("ATL3", "atl3", 0.0, -10.0, "deep"),
    ("North-east Pacific", "ne_pacific", 30.0, -140.0, "deep"),
    ("Central Indian Ocean", "indian_ocean", -10.0, 80.0, "deep"),
]

_GEBCO_HINT = (
    "Download the GEBCO_2024 global grid (sub-ice topography, netCDF) from "
    "https://www.gebco.net and point MARLIN_GEBCO at the file."
)


def gebco_global() -> str:
    """Path of the global GEBCO grid, or an error that says how to get it."""
    return str(paths.require(paths.GEBCO_GLOBAL, _GEBCO_HINT))


def box(lat: float, lon: float) -> dict:
    """The 44 km box centred on (``lat``, ``lon``) as a ``region`` block."""
    dl = 0.2 / math.cos(math.radians(lat))
    return {"lat_min": lat - 0.2, "lat_max": lat + 0.2, "lon_min": lon - dl, "lon_max": lon + dl}


def seabed_range(lat: float, lon: float) -> tuple[float, float, float]:
    """Shallowest, median and deepest GEBCO seabed depth (m) of the site's box."""
    from marlin.data.gebco import gebco_to_depth, load_gebco_bathymetry

    b = box(lat, lon)
    _, _, elev = load_gebco_bathymetry(
        gebco_global(), b["lat_min"], b["lat_max"], b["lon_min"], b["lon_max"]
    )
    d = gebco_to_depth(np.asarray(elev, dtype=float))
    return float(np.nanmin(d)), float(np.nanmedian(d)), float(np.nanmax(d))


def site_cfg(
    eff: dict, lat: float, lon: float, z_src: float, z_start: float, d_max: float
) -> dict:
    """The training environment ``eff`` moved to a site, in the Range-dependent setting.

    ``z_src`` and ``z_start`` are the source and platform start depths (reduced
    where the water is too shallow for the ATL3 values); ``d_max`` is the
    deepest seabed of the box.
    """
    cfg = json.loads(json.dumps(eff))
    oc = cfg["ocean"]
    oc["type"] = "real"
    # Cut the vertical grid 500 m below the deepest seabed of shallow and shelf
    # sites; the deep sites keep every level, as ATL3 does.
    oc["max_depth_m"] = float(d_max + 500.0) if d_max < 3000.0 else None
    oc["region"] = box(lat, lon)
    oc["time"] = dict(DATE)
    oc["gebco_path"] = gebco_global()
    oc["bathymetry"] = {"type": "gebco"}
    oc["ssp_mismatch"] = {"enabled": False}
    cfg["propagation"]["mode"] = "full"
    cfg["source"]["random_depth_m"] = float(z_src)
    cfg["platform"]["random_depth_m"] = float(z_start)
    return converged(cfg)
