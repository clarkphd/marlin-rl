"""GEBCO bathymetry loading and interpolation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def load_gebco_bathymetry(
    path: str | Path,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> tuple[NDArray, NDArray, NDArray]:
    """Load a GEBCO NetCDF file and extract a regional subset.

    Parameters
    ----------
    path
        Path to a GEBCO ``*.nc`` file.
    lat_min, lat_max, lon_min, lon_max
        Geographic bounding box (degrees).

    Returns
    -------
    lats, lons, elevation
        1-D lat/lon axes and 2-D elevation array (m, negative = below sea
        level).
    """
    try:
        import xarray as xr
    except ImportError as e:
        raise ImportError("xarray is required for GEBCO loading") from e

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GEBCO file not found: {path}")

    ds = xr.open_dataset(path)
    elev_var = "elevation" if "elevation" in ds else list(ds.data_vars)[0]
    lat_var = "lat" if "lat" in ds else "latitude"
    lon_var = "lon" if "lon" in ds else "longitude"

    lats = ds[lat_var].values
    lons = ds[lon_var].values

    lat_mask = (lats >= lat_min) & (lats <= lat_max)
    lon_mask = (lons >= lon_min) & (lons <= lon_max)

    subset = ds[elev_var].sel({lat_var: lat_mask, lon_var: lon_mask}).values
    lats_sub = lats[lat_mask]
    lons_sub = lons[lon_mask]

    logger.info(
        "Loaded GEBCO subset: %d×%d (lat %.2f–%.2f, lon %.2f–%.2f)",
        len(lats_sub),
        len(lons_sub),
        lats_sub[0],
        lats_sub[-1],
        lons_sub[0],
        lons_sub[-1],
    )

    return lats_sub, lons_sub, subset


def gebco_to_depth(elevation: NDArray) -> NDArray:
    """Convert GEBCO elevation (positive up) to depth (positive down).

    Land pixels (elevation > 0) are clipped to zero depth.
    """
    return np.maximum(-elevation, 0.0)


def interpolate_bathymetry(
    lats: NDArray,
    lons: NDArray,
    depth: NDArray,
    x_vals: NDArray,
    y_vals: NDArray,
    origin_lat: float,
    origin_lon: float,
    metres_per_deg_lat: float = 111_320.0,
    metres_per_deg_lon: float | None = None,
) -> NDArray:
    """Interpolate GEBCO bathymetry onto a local Cartesian grid.

    Parameters
    ----------
    lats, lons
        GEBCO coordinate axes.
    depth
        Depth array (lat×lon), positive down.
    x_vals, y_vals
        Local-frame grid axes (m).
    origin_lat, origin_lon
        Origin in geographic coordinates.
    metres_per_deg_lat, metres_per_deg_lon
        Conversion factors.

    Returns
    -------
    NDArray
        Interpolated depth on the (x, y) grid.
    """
    from scipy.interpolate import RegularGridInterpolator

    if metres_per_deg_lon is None:
        metres_per_deg_lon = metres_per_deg_lat * np.cos(np.radians(origin_lat))

    # Convert lat/lon to local (x, y) in metres
    local_y = (lats - origin_lat) * metres_per_deg_lat
    local_x = (lons - origin_lon) * metres_per_deg_lon

    interp = RegularGridInterpolator(
        (local_y, local_x),
        depth,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )

    yy, xx = np.meshgrid(y_vals, x_vals, indexing="ij")
    pts = np.column_stack([yy.ravel(), xx.ravel()])
    result = interp(pts).reshape(yy.shape).T  # back to (Nx, Ny)

    # Fill any NaN at edges with nearest valid
    if np.any(np.isnan(result)):
        mask = np.isnan(result)
        result[mask] = np.nanmean(result)

    return result


def sample_on_utm_grid(
    lats: NDArray,
    lons: NDArray,
    depth: NDArray,
    x_vals: NDArray,
    y_vals: NDArray,
    easting_offset: float,
    northing_offset: float,
    zone_number: int,
) -> NDArray:
    """Sample a (lat, lon) depth grid at the nodes of a local UTM grid.

    Each node ``(x, y)`` is converted to geographic coordinates with the same
    signed-northing UTM convention the ocean model uses for its hydrography
    and sediment, and the depth is interpolated linearly there. Nodes that
    fall outside the supplied grid are extrapolated from its edge.

    Returns
    -------
    NDArray
        Depth on the ``(Nx, Ny)`` grid, positive down.
    """
    from scipy.interpolate import RegularGridInterpolator

    from marlin.ocean.real import signed_to_latlon

    interp = RegularGridInterpolator(
        (np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)),
        np.asarray(depth, dtype=float),
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    out = np.empty((len(x_vals), len(y_vals)), dtype=np.float64)
    for i, x in enumerate(x_vals):
        pts = np.array(
            [
                signed_to_latlon(
                    float(x) + easting_offset, float(y) + northing_offset, zone_number
                )
                for y in y_vals
            ],
            dtype=float,
        )
        out[i, :] = interp(pts)
    return out
