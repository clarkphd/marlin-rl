"""CMEMS (Copernicus Marine) data download helpers.

Uses the ``copernicusmarine`` Python API to fetch temperature and salinity
fields, which are then converted to sound-speed profiles via the Mackenzie
equation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.sound_speed import mackenzie_ssp_from_potential

logger = logging.getLogger(__name__)

# CMEMS product / dataset IDs (Global Ocean Physics Analysis & Forecast)
_PRODUCT = "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m"
_PRODUCT_SAL = "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m"


@dataclass
class CMEMSData:
    """Container for downloaded CMEMS ocean data."""

    latitudes: NDArray
    longitudes: NDArray
    depths: NDArray
    temperature: NDArray  # (time, depth, lat, lon)
    salinity: NDArray  # (time, depth, lat, lon)
    times: NDArray  # datetime64 array
    sound_speed: NDArray  # (time, depth, lat, lon) via Mackenzie


def download_cmems_ssp(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    depth_max: float = 6000.0,
    start_date: str | None = None,
    end_date: str | None = None,
    output_dir: str | Path = "cmems_data",
    username: str | None = None,
    password: str | None = None,
) -> CMEMSData:
    """Download temperature & salinity from CMEMS and compute SSP.

    Parameters
    ----------
    lat_min, lat_max, lon_min, lon_max
        Geographic bounding box (degrees).
    depth_max
        Maximum depth to download (m).
    start_date, end_date
        ISO-8601 date strings (e.g. ``"2024-01-01"``).  If *None*, the
        latest available day is used.
    output_dir
        Directory for caching NetCDF downloads.
    username, password
        CMEMS credentials.  If *None*, relies on ``~/.copernicusmarine`` or
        environment variables ``COPERNICUSMARINE_SERVICE_USERNAME`` /
        ``COPERNICUSMARINE_SERVICE_PASSWORD``.

    Returns
    -------
    CMEMSData
        Container with lat/lon/depth grids, T, S, and SSP.
    """
    try:
        import copernicusmarine as cm
    except ImportError as e:
        raise ImportError(
            "Install the copernicusmarine package:\n"
            "  pip install copernicusmarine\n"
            "or: poetry add copernicusmarine"
        ) from e

    import xarray as xr

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Downloading CMEMS data: lat=[%.2f, %.2f], lon=[%.2f, %.2f], depth<%.0f m",
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        depth_max,
    )

    common = dict(
        minimum_latitude=lat_min,
        maximum_latitude=lat_max,
        minimum_longitude=lon_min,
        maximum_longitude=lon_max,
        minimum_depth=0.0,
        maximum_depth=depth_max,
        output_directory=str(output_dir),
        force_download=True,
    )
    if start_date:
        common["start_datetime"] = start_date + "T00:00:00"
    if end_date:
        common["end_datetime"] = end_date + "T23:59:59"
    if username:
        common["username"] = username
    if password:
        common["password"] = password

    # Download temperature
    logger.info("Fetching temperature (thetao)...")
    temp_files = cm.subset(
        dataset_id=_PRODUCT,
        variables=["thetao"],
        **common,
    )

    # Download salinity
    logger.info("Fetching salinity (so)...")
    sal_files = cm.subset(
        dataset_id=_PRODUCT_SAL,
        variables=["so"],
        **common,
    )

    # Load NetCDFs
    ds_temp = xr.open_dataset(temp_files)
    ds_sal = xr.open_dataset(sal_files)

    lats = ds_temp["latitude"].values
    lons = ds_temp["longitude"].values
    depths = ds_temp["depth"].values
    times = ds_temp["time"].values

    T = ds_temp["thetao"].values  # (time, depth, lat, lon)
    S = ds_sal["so"].values

    # Fill NaN with nearest
    T = np.nan_to_num(T, nan=np.nanmean(T))
    S = np.nan_to_num(S, nan=np.nanmean(S))

    # Broadcast depth and latitude for Mackenzie. thetao is POTENTIAL
    # temperature; the wrapper converts it to in-situ (TEOS-10) first.
    D_bc = depths[np.newaxis, :, np.newaxis, np.newaxis] * np.ones_like(T)
    lat_bc = lats[np.newaxis, np.newaxis, :, np.newaxis] * np.ones_like(T)
    ssp = mackenzie_ssp_from_potential(T, S, D_bc, lat_bc)

    logger.info(
        "Downloaded %d time steps, %d depth levels, grid %dx%d",
        len(times),
        len(depths),
        len(lats),
        len(lons),
    )

    return CMEMSData(
        latitudes=lats,
        longitudes=lons,
        depths=depths,
        temperature=T,
        salinity=S,
        times=times,
        sound_speed=ssp,
    )


def compute_median_ssp(data: CMEMSData) -> NDArray:
    """Compute the time-averaged (median) SSP at each spatial point.

    Returns
    -------
    NDArray
        Shape (depth, lat, lon).
    """
    return np.median(data.sound_speed, axis=0)
