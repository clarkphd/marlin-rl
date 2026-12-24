"""Cut the GEBCO seabed around ATL3 out of the global grid.

The Range-dependent setting and the environment figures read the seabed
from ``cache/gebco_atl3_subset.nc``: latitude -3.5 to 3.5, longitude -20.5
to 0.5 of the GEBCO_2024 grid (sub-ice topography;
doi:10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f). The global file is 7.5 GB
and is not downloaded automatically: get the netCDF from
https://www.gebco.net and point ``MARLIN_GEBCO`` at it.
"""

from __future__ import annotations

import argparse

from .. import paths

LAT = (-3.5, 3.5)
LON = (-20.5, 0.5)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fetch-gebco-atl3",
        description=__doc__.split("\n")[0],
    )
    ap.add_argument("--force", action="store_true", help="rewrite the subset if it exists")
    args = ap.parse_args(argv)

    import xarray as xr

    if paths.GEBCO_ATL3.exists() and not args.force:
        print(f"{paths.GEBCO_ATL3} exists (use --force to rewrite)")
        return
    source = paths.require(
        paths.GEBCO_GLOBAL,
        "Download the GEBCO_2024 global grid (sub-ice topography, netCDF) from "
        "https://www.gebco.net and point MARLIN_GEBCO at the file.",
    )
    with xr.open_dataset(source) as ds:
        subset = ds.sel(lat=slice(*LAT), lon=slice(*LON)).load()
    paths.GEBCO_ATL3.parent.mkdir(parents=True, exist_ok=True)
    subset.to_netcdf(paths.GEBCO_ATL3)
    depth = -subset["elevation"].sel(lat=slice(-0.2, 0.2), lon=slice(-10.2, -9.8))
    print(
        f"wrote {paths.GEBCO_ATL3}: {subset.sizes['lat']} x {subset.sizes['lon']} cells; "
        f"ATL3 box seabed {float(depth.min()):.0f}-{float(depth.max()):.0f} m"
    )


if __name__ == "__main__":
    main()
