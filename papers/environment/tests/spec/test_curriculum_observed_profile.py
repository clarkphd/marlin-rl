"""Conformance tests for curriculum-training / Requirement: The observed profile is the median, the true profile or a dated estimate from the same record."""  # noqa: E501 — the traceability test needs the requirement title on one line

from __future__ import annotations

import numpy as np
import pytest

from marlin.config.loader import load_config
from marlin.ocean import create_ocean


def _pool(path, with_dates: bool = True, n: int = 60):
    rng = np.random.default_rng(5)
    depths = np.arange(0.0, 1000.0 + 5.0, 10.0)
    base = 1500.0 + 0.016 * depths - 20.0 * np.exp(-depths / 300.0)
    profiles = base[None, :] + rng.normal(0.0, 2.0, (n, 1)) * np.exp(-depths / 150.0)[None, :]
    extra = {}
    if with_dates:
        extra["dates"] = (np.datetime64("2023-01-01") + 6 * np.arange(n)).astype(str)
    np.savez(path, depths=depths, profiles=profiles, median=np.median(profiles, axis=0), **extra)
    return str(path)


def _ocean(pool, **mismatch):
    block = {
        "type": "mismatch",
        "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
        "gebco_path": None,
        "bathymetry": {"type": "flat", "depth_m": 900.0},
        "resolution": {"horizontal_m": 2000.0},
        "ssp_mismatch": {
            "enabled": True,
            "profile_cache": pool,
            "mismatch_scale": 1.0,
            **mismatch,
        },
    }
    return create_ocean(load_config({}, overrides={"ocean": block}).ocean)


class TestObservedProfile:
    def test_true_profile_is_observed_when_there_is_no_mismatch(self, tmp_path):
        ocean = _ocean(_pool(tmp_path / "p.npz"), observed_profile="true")
        for seed in range(5):
            ocean.resample_ssp(seed)
            assert np.array_equal(ocean.get_conditioning_ssp(), ocean._range_independent_profile)
            assert ocean.last_draw["estimate_index"] is None

    def test_median_is_observed_by_default(self, tmp_path):
        ocean = _ocean(_pool(tmp_path / "p.npz"))
        ocean.resample_ssp(3)
        assert np.array_equal(ocean.get_conditioning_ssp(), ocean.get_median_ssp())

    def test_dated_estimate_comes_from_the_same_record_at_a_known_lag(self, tmp_path):
        pool = _pool(tmp_path / "p.npz")
        d = np.load(pool)
        dates = d["dates"].astype("datetime64[D]")
        ocean = _ocean(pool, observed_profile="lagged", lag_days_min=5.0, lag_days_max=40.0)
        lags = []
        for seed in range(40):
            ocean.resample_ssp(seed)
            draw = ocean.last_draw
            i, j, lag = draw["true_index"], draw["estimate_index"], draw["lag_days"]
            assert j is not None and j != i
            gap = abs(float((dates[i] - dates[j]).astype("timedelta64[D]").astype(float)))
            assert 5.0 <= gap <= 40.0
            assert lag == pytest.approx(gap)
            assert np.array_equal(ocean.get_conditioning_ssp(), d["profiles"][j])
            assert not np.array_equal(
                ocean.get_conditioning_ssp(), ocean._range_independent_profile
            )
            lags.append(gap)
        assert len(set(lags)) > 3

    def test_lagged_configuration_needs_dates(self, tmp_path):
        pool = _pool(tmp_path / "nodates.npz", with_dates=False)
        with pytest.raises(ValueError, match="dates"):
            _ocean(pool, observed_profile="lagged", lag_days_max=30.0)

    def test_environment_observes_the_estimate_and_reports_the_draw(self, tmp_path):
        import gymnasium as gym

        pool = _pool(tmp_path / "p.npz")
        cfg = load_config(
            {},
            overrides={
                "ocean": {
                    "type": "mismatch",
                    "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
                    "gebco_path": None,
                    "bathymetry": {"type": "flat", "depth_m": 900.0},
                    "resolution": {"horizontal_m": 2000.0},
                    "ssp_mismatch": {
                        "enabled": True,
                        "profile_cache": pool,
                        "observed_profile": "lagged",
                        "lag_days_min": 5.0,
                        "lag_days_max": 40.0,
                    },
                },
                "observation": {"components": {"sound_speed_profile": True}},
                "propagation": {"model": "spherical"},
                "termination": {"out_of_bounds": False},
            },
        )
        env = gym.make("Marlin-v3", config=cfg)
        obs, info = env.reset(seed=11)
        u = env.unwrapped
        assert "profile_draw" in info and info["profile_draw"]["lag_days"] is not None
        assert np.allclose(u._conditioning_profile(), u.ocean.get_conditioning_ssp())
        env.close()
