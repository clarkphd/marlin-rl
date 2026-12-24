"""How far each comparison site's environment is from the training scenario
(ATL3, flat 4924 m seabed, median training profile, clay): the table of
environment differences of the nine sites.

For each of the nine sites of the transfer evaluation (same 44 km box, CMEMS
field of 15 June 2025, GEBCO seabed) this step reports
  seabed: median depth, its difference from the training plane, relief
          (standard deviation and range over the box);
  sediment: the dominant HFEVA class of the box and its share, with the
          sound-speed ratio the half space takes;
  profile: root-mean-square (RMS) difference between the box-median
          sound-speed profile and the training profile over the site's water
          column and over 0-200 m, the sound-channel axis depth, and the
          spatial spread of sound speed across the box (mean over depth of
          the standard deviation across the horizontal grid).

Reads the stored environment of the first training run, the training profiles
shipped with the repository (``paths.PROFILE_POOL``), the global GEBCO grid
and the CMEMS field of each site (downloaded on first use). Writes
``transfer_sites/site_differences.json`` and ``site_differences_rows.tex``
(one table row per site).

Light: nine ocean models are built; nothing is propagated.

    python -m experiments.paper_a run eval-environment-differences
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter

import numpy as np

from .. import paths
from ..runs import RESULTS, STAGE, seed_dirs, stored_env_config
from ..sites import SITES, box, seabed_range, site_cfg
from .transfer_sites import OUT

_TRAIN_DEPTH_M = 4924.0  # the flat seabed of the training scenario


def _dominant_class(lat: float, lon: float) -> tuple[str, float, float]:
    """Most common sediment class on a 9 x 9 grid over the box, its share and its sound-speed ratio."""
    from marlin.ocean.sediment import SedimentDB

    db = SedimentDB()
    b = box(lat, lon)
    names, ssr = [], {}
    for la in np.linspace(b["lat_min"], b["lat_max"], 9):
        for lo in np.linspace(b["lon_min"], b["lon_max"], 9):
            p = db.get_properties(float(la), float(lo))
            label = "Clay (no data)" if p.name.startswith("Deep Ocean Clay") else p.name
            names.append(label)
            ssr[label] = p.ssr
    name, n = Counter(names).most_common(1)[0]
    return name, n / len(names), ssr[name]


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run eval-environment-differences",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    import logging

    logging.disable(logging.WARNING)
    from marlin.config.loader import load_config
    from marlin.ocean.factory import create_ocean

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    eff = stored_env_config(dirs[0], STAGE)
    pool = np.load(paths.PROFILE_POOL)
    z_train, c_train = (
        np.asarray(pool["depths"], dtype=float),
        np.asarray(pool["median"], dtype=float),
    )
    axis_train = float(z_train[int(np.argmin(c_train))])

    out = {}
    for name, slug, lat, lon, cls in SITES:
        d_min, d_med, d_max = seabed_range(lat, lon)
        z_src = min(500.0, math.floor(0.5 * d_min))
        z_start = min(100.0, math.floor(0.25 * d_min))
        ocean = create_ocean(load_config(site_cfg(eff, lat, lon, z_src, z_start, d_max)).ocean)
        bathy = np.asarray(ocean._bathy_2d, dtype=float)
        ss = np.asarray(ocean.sound_speeds, dtype=float)  # (Nx, Ny, Nz)
        z = np.asarray(ocean.z_vals, dtype=float)
        water = z <= float(np.median(bathy))  # the site's water column
        c_site = np.median(ss, axis=(0, 1))  # box-median profile
        c_ref = np.interp(z, z_train, c_train)
        diff = c_site - c_ref
        rms_col = float(np.sqrt(np.mean(diff[water] ** 2)))
        top = z <= 200.0
        rms_top = float(np.sqrt(np.mean(diff[top] ** 2)))
        spread = float(
            np.mean(np.std(ss, axis=(0, 1))[water])
        )  # horizontal spread, mean over the water column
        spread_max = float(np.max(np.ptp(ss, axis=(0, 1))[water]))
        axis = float(z[int(np.argmin(c_site[water]))]) if water.sum() > 1 else float("nan")
        sed_name, sed_frac, sed_ssr = _dominant_class(lat, lon)
        out[slug] = {
            "name": name,
            "class": cls,
            "seabed_median_m": float(np.median(bathy)),
            "seabed_std_m": float(np.std(bathy)),
            "seabed_min_m": float(bathy.min()),
            "seabed_max_m": float(bathy.max()),
            "seabed_median_diff_m": float(np.median(bathy) - _TRAIN_DEPTH_M),
            "sediment_class": sed_name,
            "sediment_share": sed_frac,
            "sediment_ssr": sed_ssr,
            "profile_rms_column_ms": rms_col,
            "profile_rms_0_200_ms": rms_top,
            "profile_max_abs_column_ms": float(np.max(np.abs(diff[water]))),
            "channel_axis_m": axis,
            "channel_axis_train_m": axis_train,
            "spread_mean_ms": spread,
            "spread_max_ms": spread_max,
            "source_depth_m": z_src,
            "start_depth_m": z_start,
        }
        print(
            f"  {name:22s} depth median {np.median(bathy):6.0f} m (std {np.std(bathy):4.0f}); {sed_name} ({sed_frac * 100:.0f}%, ssr {sed_ssr:.2f}); "
            f"profile RMS {rms_col:5.1f} m/s column, {rms_top:5.1f} m/s 0-200 m; axis {axis:.0f} m; spread {spread:.2f} m/s",
            flush=True,
        )
        del ocean
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "site_differences.json").write_text(json.dumps(out, indent=2))
    rows = []
    for _, slug, _, _, _ in SITES:
        s = out[slug]
        axis = (
            f"{s['channel_axis_m']:.0f}"
            if s["channel_axis_m"] < s["seabed_median_m"] - 50
            else "--"
        )
        rows.append(
            f"    {s['name']} & {s['seabed_median_m']:.0f} & {s['seabed_std_m']:.0f} & {s['sediment_class']} ({s['sediment_ssr']:.2f}) & "
            f"{s['profile_rms_column_ms']:.1f} & {s['profile_rms_0_200_ms']:.1f} & {axis} & {s['spread_mean_ms']:.2f} \\\\"
        )
    paths.write_table_rows(OUT, "site_differences_rows.tex", "\n".join(rows) + "\n    \\hline\n")
    print("  wrote site_differences.json and site_differences_rows.tex", flush=True)


if __name__ == "__main__":
    main()
