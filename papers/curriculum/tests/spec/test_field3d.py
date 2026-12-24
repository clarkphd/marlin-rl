"""Range-dependent 3-D water.

A mismatch ocean with ``ssp_mismatch.field_3d_cache`` takes, at every reset, the 3-D sound speed field of the truth's
date (not that date's pool profile copied into every column), and a propagation slice through it holds the field
constant over intervals of at most ``field_3d_range_step_m`` so that PyRAM re-initialises once per interval.
Synthetic pool and field: a 0.05-degree box at the equator, a known east-west gradient on top of each date's profile.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from marlin.config.schema import OceanConfig
from marlin.ocean.mismatch import MismatchOcean

GRAD = 40.0  # m/s per degree of longitude (about 0.36 m/s per km at the equator)
LON_C = -9.975


def _write(tmp_path, n_dates: int = 6):
    rng = np.random.default_rng(7)
    depths = np.arange(0.0, 520.0, 20.0)
    profiles = 1500.0 + rng.normal(0.0, 1.5, size=(n_dates, depths.size))
    dates = np.array([f"2024-01-{d + 1:02d}" for d in range(n_dates)])
    pool = tmp_path / "pool.npz"
    np.savez(pool, depths=depths, profiles=profiles, median=np.median(profiles, axis=0), dates=dates)
    lat = np.arange(-0.10, 0.1501, 0.05)
    lon = np.arange(-10.10, -9.8499, 0.05)
    c = profiles[:, None, None, :] + GRAD * (lon[None, None, :, None] - LON_C) + 0.0 * lat[None, :, None, None]
    field = tmp_path / "field3d.npz"
    np.savez(field, dates=dates, lat=lat, lon=lon, depths=depths, c=c.astype(np.float32))
    return pool, field, profiles, dates


def _ocean(pool, field=None, **extra) -> MismatchOcean:
    sm = {"enabled": True, "profile_cache": str(pool), "mismatch_scale": 1.0, "observed_profile": "true", **extra}
    if field is not None:
        sm.update(field_3d_cache=str(field), field_3d_range_step_m=2000.0)
    cfg = OceanConfig(
        type="mismatch",
        region={"lat_min": 0.0, "lat_max": 0.05, "lon_min": -10.0, "lon_max": -9.95},
        domain={"x_km": 5.0, "y_km": 5.0, "z_m": 500.0},
        resolution={"horizontal_m": 1000.0, "vertical_m": 20.0},
        bathymetry={"type": "flat", "depth_m": 480.0},
        sediment={"type": "uniform"},
        ssp_mismatch=sm,
    )
    return MismatchOcean(cfg)


@pytest.fixture(autouse=True)
def _no_service(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "copernicusmarine", None)  # nothing may be fetched
    monkeypatch.setenv("MARLIN_CACHE_DIR", str(tmp_path / "empty_cache"))


def test_the_water_is_the_truth_dates_3d_field(tmp_path):
    pool, field, profiles, dates = _write(tmp_path)
    ocean = _ocean(pool, field)
    ocean.resample_ssp(seed=11)
    d = ocean.last_draw
    i = int(d["true_index"])
    assert d["field_3d_date"] == dates[i]
    ss = ocean.sound_speeds
    # east-west gradient at every depth, none north-south
    east_west = ss[-1, :, :] - ss[0, :, :]
    assert np.all(east_west > 0.5)
    # (the UTM grid is not exactly aligned with longitude: moving north shifts it by a hair)
    np.testing.assert_allclose(ss[:, -1, :] - ss[:, 0, :], 0.0, atol=1e-3)
    # every column is the date's profile plus the gradient at the node's longitude: the mean column is the profile
    np.testing.assert_allclose(ss.mean(axis=(0, 1)), profiles[i], atol=0.2)
    # the slice no longer takes the single-profile fast path
    assert getattr(ocean, "_range_independent_profile", None) is None


def test_a_slice_is_held_constant_over_each_interval(tmp_path):
    pool, field, _, _ = _write(tmp_path)
    ocean = _ocean(pool, field)
    ocean.resample_ssp(seed=3)
    sl = ocean.get_slice((100.0, 2500.0), (4900.0, 2500.0), resolution=10.0)  # 4.8 km due east
    distinct = np.unique(sl.sound_speeds, axis=0)
    assert distinct.shape[0] == 3  # ceil(4800 / 2000) intervals
    args = sl.prepare_for_pyram()
    assert args["cw"].shape[1] == 3 and args["rp_ss"][0] == 0.0
    # the profile rises eastward along the slice, as the field does
    first, last = sl.sound_speeds[0], sl.sound_speeds[-1]
    assert np.all(last - first > 0.5)


def test_without_the_cache_the_field_stays_one_profile(tmp_path):
    pool, _, profiles, _ = _write(tmp_path)
    ocean = _ocean(pool)
    ocean.resample_ssp(seed=11)
    i = int(ocean.last_draw["true_index"])
    np.testing.assert_array_equal(ocean.sound_speeds, np.broadcast_to(profiles[i], ocean.sound_speeds.shape))
    assert getattr(ocean, "_ssp_range_step_m", None) is None
    sl = ocean.get_slice((100.0, 2500.0), (4900.0, 2500.0), resolution=10.0)
    assert sl.prepare_for_pyram()["cw"].shape[1] == 1


def test_a_blended_water_is_refused(tmp_path):
    pool, field, _, _ = _write(tmp_path)
    with pytest.raises(ValueError, match="mismatch_scale"):
        _ocean(pool, field, mismatch_scale=0.5)


def test_a_field_missing_a_pool_date_is_refused(tmp_path):
    pool, field, _, dates = _write(tmp_path)
    d = dict(np.load(field))
    d["dates"] = np.array([x.replace("2024", "2023") for x in d["dates"]])
    np.savez(field, **d)
    with pytest.raises(ValueError, match="no field"):
        _ocean(pool, field)
