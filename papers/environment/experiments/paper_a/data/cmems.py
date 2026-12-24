"""Download the CMEMS temperature and salinity around ATL3 used by the environment figures.

Daily fields of the Copernicus Marine global analysis and forecast
(GLOBAL_ANALYSISFORECAST_PHY_001_024), 2022-07-01 to 2026-06-30, every depth
level, centred on the ATL3 box (0 N, 10 W). Two windows:

``atl3``
    1.6 degrees square: the sound-speed volumes, profiles and statistics.
``atl3-wide``
    2.6 degrees of longitude: a 70 km square domain needs a radial out to
    its diagonal (99 km), which the narrow window does not reach.

Each window is written as ``temp.nc`` and ``sal.nc`` under
``$MARLIN_CACHE_DIR/ssp_data/`` (default ``~/.cache/marlin``). A free
Copernicus Marine account is needed (``copernicusmarine login``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .. import paths

DATASETS = {
    "temp.nc": ("cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m", "thetao"),
    "sal.nc": ("cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m", "so"),
}
WINDOWS = {
    "atl3": (paths.CMEMS_WINDOW, (-10.8, -9.2)),
    "atl3-wide": (paths.CMEMS_WIDE_WINDOW, (-11.3, -8.7)),
}


def fetch(window: str) -> Path:
    """Download one window; returns its directory."""
    import copernicusmarine as cm

    out, (lon_min, lon_max) = WINDOWS[window]
    out.mkdir(parents=True, exist_ok=True)
    for filename, (dataset_id, variable) in DATASETS.items():
        print(f"fetching {variable} ({window}) ...", flush=True)
        cm.subset(
            dataset_id=dataset_id,
            variables=[variable],
            output_filename=filename,
            minimum_latitude=-0.8,
            maximum_latitude=0.8,
            minimum_longitude=lon_min,
            maximum_longitude=lon_max,
            minimum_depth=0.0,
            maximum_depth=6000.0,
            start_datetime="2022-07-01T00:00:00",
            end_datetime="2026-06-30T23:59:59",
            output_directory=str(out),
            overwrite=True,
        )
    print(f"wrote {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fetch-cmems", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--window", choices=[*WINDOWS, "all"], default="all")
    args = ap.parse_args(argv)
    for window in WINDOWS if args.window == "all" else [args.window]:
        fetch(window)


if __name__ == "__main__":
    main()
