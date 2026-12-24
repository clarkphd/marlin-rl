"""Read data files into layers.

NetCDF and Zarr need ``pip install marlin-open[data]``; CSV needs nothing.
Geographic coordinates are converted to the local frame of the scenario.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from marlin.core.frame import Frame
from marlin.data.layers import LAYERS, GridLayer, PointLayer

_LON = ("longitude", "lon", "x")
_LAT = ("latitude", "lat", "y")
_DEPTH = ("depth", "lev", "z", "deptht")
_TIME = ("time", "t")


def _find(names: Any, candidates: tuple[str, ...], wanted: str | None) -> str | None:
    if wanted is not None:
        return wanted
    lowered = {str(n).lower(): str(n) for n in names}
    return next((lowered[c] for c in candidates if c in lowered), None)


@LAYERS.register("file")
def grid_from_file(
    path: str,
    variable: str,
    frame: Frame,
    start_time: str | None = None,
    lon: str | None = None,
    lat: str | None = None,
    depth: str | None = None,
    time: str | None = None,
    scale: float = 1.0,
    units: str | None = None,
) -> GridLayer:
    """A :class:`GridLayer` from one variable of a NetCDF or Zarr dataset.

    The dataset is cut to the frame (with a one-cell border) before it is
    read. ``start_time`` (ISO 8601) is the instant that episode time 0
    refers to; it defaults to the first time in the file. ``scale``
    multiplies the values, for unit conversion.
    """
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("reading NetCDF or Zarr needs: pip install marlin-open[data]") from exc
    opener = xr.open_zarr if str(path).rstrip("/").endswith(".zarr") else xr.open_dataset
    with opener(path) as dataset:
        array = dataset[variable]
        lon_name = _find(array.dims, _LON, lon)
        lat_name = _find(array.dims, _LAT, lat)
        if lon_name is None or lat_name is None:
            raise ValueError(f"cannot find longitude and latitude among {array.dims}")
        depth_name = _find(array.dims, _DEPTH, depth)
        time_name = _find(array.dims, _TIME, time)
        array = array.sortby([lon_name, lat_name])
        step_lon = float(np.abs(np.diff(array[lon_name].values)).max(initial=0.0))
        step_lat = float(np.abs(np.diff(array[lat_name].values)).max(initial=0.0))
        array = array.sel(
            {
                lon_name: slice(frame.lon_min - step_lon, frame.lon_max + step_lon),
                lat_name: slice(frame.lat_min - step_lat, frame.lat_max + step_lat),
            }
        )
        order = [lon_name, lat_name] + [n for n in (depth_name, time_name) if n is not None]
        array = array.transpose(*order)
        x, _ = frame.to_local(array[lon_name].values, np.full(array[lon_name].size, frame.lat_min))
        _, y = frame.to_local(np.full(array[lat_name].size, frame.lon_min), array[lat_name].values)
        times_s = None
        if time_name is not None:
            stamps = array[time_name].values.astype("datetime64[s]")
            origin = stamps[0] if start_time is None else np.datetime64(start_time, "s")
            times_s = (stamps - origin).astype(float)
        return GridLayer(
            x,
            y,
            array.values.astype(float) * scale,
            depths_m=None if depth_name is None else array[depth_name].values,
            times_s=times_s,
            units=units if units is not None else str(array.attrs.get("units", "")),
            source=f"{Path(path).name}:{variable}",
        )


@LAYERS.register("csv")
def points_from_csv(
    path: str,
    value: str,
    frame: Frame,
    lon: str = "longitude",
    lat: str = "latitude",
    depth: str | None = None,
    units: str = "",
    **options: Any,
) -> PointLayer:
    """A :class:`PointLayer` from a CSV file with one observation per row."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no rows")
    x, y = frame.to_local([float(r[lon]) for r in rows], [float(r[lat]) for r in rows])
    columns = [x, y]
    if depth is not None:
        columns.append(np.array([float(r[depth]) for r in rows]))
    return PointLayer(
        np.column_stack(columns),
        [float(r[value]) for r in rows],
        units=units,
        source=f"{Path(path).name}:{value}",
        **options,
    )
