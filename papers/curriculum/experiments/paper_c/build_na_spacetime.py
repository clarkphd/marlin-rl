"""Build the North Atlantic box (30.5 to 31.5 N, 44.5 to 43.5 W) space-time sound speed dataset from the T7 CMEMS cache.

The cache (ssp_cache_86201020a336_temp.nc / _sal.nc) holds every 6-hourly GLO12 step from
1 June 2022 00:00 to 1 December 2025 00:00 (5117 steps) on 50 levels and a 13 x 13 grid of
columns about 9 km apart. This is the reference patch of the standalone sound speed chapter.

Writes experiments/paper_c/cache/na31_spacetime.npz with keys
  times   ISO strings of every 6-hourly step
  daily   boolean, True at the 00:00 steps (the daily subset)
  lat, lon, depth   CMEMS coordinates (depth = the 50 level centres)
  c       (time, depth, lat, lon) float32 in-situ Mackenzie sound speed, NaN below the seabed
  n_valid_levels    (lat, lon) number of valid levels per column
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sites  # noqa: E402
import paths  # noqa: E402  (every location; see paths.py)

SRC = paths.SSP_CACHE
STEM = "ssp_cache_86201020a336"
OUT = sites.CACHE / "na31_spacetime.npz"
CHUNK = 250  # time steps per conversion chunk (gsw works in float64)


def main(out: Path = OUT) -> None:
    import xarray as xr
    from marlin.ocean.sound_speed import mackenzie_ssp_from_potential as mack

    ds_t = xr.open_dataset(SRC / f"{STEM}_temp.nc")
    ds_s = xr.open_dataset(SRC / f"{STEM}_sal.nc")
    assert np.array_equal(ds_t.time.values, ds_s.time.values), "thetao and so time axes differ"
    assert np.array_equal(ds_t.depth.values, ds_s.depth.values)
    times = ds_t.time.values.astype("datetime64[s]")
    lat = ds_t.latitude.values.astype(np.float64)
    lon = ds_t.longitude.values.astype(np.float64)
    depth = ds_t.depth.values.astype(np.float64)
    n_t, n_z, n_lat, n_lon = ds_t.thetao.shape
    print(f"{n_t} steps from {times[0]} to {times[-1]}, {n_z} levels, {n_lat} x {n_lon} columns")

    step = np.unique(np.diff(times).astype("timedelta64[h]").astype(int))
    print("time steps (h):", step)
    hours = (times.astype("datetime64[h]") - times.astype("datetime64[D]")).astype(int)
    daily = hours == 0
    print(f"{daily.sum()} daily 00:00 steps")

    c = np.full((n_t, n_z, n_lat, n_lon), np.nan, np.float32)
    z4 = depth[None, :, None, None]
    lat4 = lat[None, None, :, None]
    t0 = time.time()
    for i0 in range(0, n_t, CHUNK):
        i1 = min(n_t, i0 + CHUNK)
        T = ds_t.thetao.isel(time=slice(i0, i1)).values.astype(np.float64)
        S = ds_s.so.isel(time=slice(i0, i1)).values.astype(np.float64)
        valid = ~(np.isnan(T) | np.isnan(S))
        with np.errstate(invalid="ignore"):
            cc = mack(T, S, z4, lat4)
        cc[~valid] = np.nan
        c[i0:i1] = cc.astype(np.float32)
        print(f"  {i1}/{n_t}  {time.time() - t0:.0f} s", flush=True)

    # the seabed mask must not change with time; a column is valid at a level if every step has data there
    valid_any = ~np.isnan(c).all(axis=0)                 # (z, lat, lon)
    valid_all = ~np.isnan(c).any(axis=0)
    if not np.array_equal(valid_any, valid_all):
        n_bad = int((valid_any & ~valid_all).sum())
        print(f"WARNING: {n_bad} (level, column) cells have data on some steps only; keeping NaN where missing")
    n_valid = valid_any.sum(axis=0)
    print("valid levels per column: min", n_valid.min(), "max", n_valid.max())
    print(f"deepest level valid in every column: {depth[n_valid.min() - 1]:.1f} m")
    print("sound speed range", np.nanmin(c), np.nanmax(c))

    out.parent.mkdir(exist_ok=True)
    np.savez(out, times=np.array([str(t) for t in times]), daily=daily, lat=lat, lon=lon, depth=depth, c=c,
             n_valid_levels=n_valid, source=np.array(str(SRC / STEM)))
    print("wrote", out, f"{out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
