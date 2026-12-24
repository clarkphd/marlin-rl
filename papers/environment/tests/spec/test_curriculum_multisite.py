"""Conformance tests for curriculum-training /
Requirement: Multi-site stage draws the site per episode."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.config.loader import load_config
from marlin.ocean import create_ocean


def _pool(path, seed: int, offset: float) -> str:
    rng = np.random.default_rng(seed)
    depths = np.arange(0.0, 5720.0 + 5.0, 10.0)
    base = 1500.0 + offset + 0.016 * depths - 20.0 * np.exp(-depths / 300.0)
    profiles = base[None, :] + rng.normal(0.0, 1.0, (12, 1)) * np.exp(-depths / 200.0)[None, :]
    np.savez(path, depths=depths, profiles=profiles, median=np.median(profiles, axis=0))
    return str(path)


def _site(pool: str, depth_m: float, region: dict) -> dict:
    return {
        "type": "mismatch",
        "region": region,
        "gebco_path": None,
        "bathymetry": {"type": "flat", "depth_m": depth_m},
        "resolution": {"horizontal_m": 2000.0},
        "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0},
    }


ATL3 = {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8}
NATL = {"lat_min": 36.3, "lat_max": 36.7, "lon_min": -39.75, "lon_max": -39.25}
NATL_NARROW = {"lat_min": 36.3, "lat_max": 36.7, "lon_min": -39.7, "lon_max": -39.3}


@pytest.fixture
def two_sites(tmp_path):
    a = _site(_pool(tmp_path / "a.npz", 1, 0.0), 4924.0, ATL3)
    b = _site(_pool(tmp_path / "b.npz", 2, 8.0), 4000.0, NATL)
    return a, b


def _ocean(sites):
    cfg = load_config({}, overrides={"ocean": {"type": "multisite", "sites": sites}})
    return create_ocean(cfg.ocean)


class TestMultiSiteDraw:
    def test_different_seeds_visit_both_sites_and_adopt_their_seabed(self, two_sites):
        ocean = _ocean(list(two_sites))
        seen = set()
        for seed in range(12):
            ocean.resample_ssp(seed)
            seen.add(ocean.active_site_index)
            expected = two_sites[ocean.active_site_index]["bathymetry"]["depth_m"]
            assert ocean.get_bathymetry_at(10_000.0, 10_000.0) == pytest.approx(expected)
            assert np.allclose(ocean.sound_speeds[3, 5], ocean._range_independent_profile)
        assert seen == {0, 1}

    def test_same_seed_same_site_and_profile(self, two_sites):
        ocean = _ocean(list(two_sites))
        ocean.resample_ssp(123)
        first = (ocean.active_site_index, ocean.sound_speeds.copy())
        ocean.resample_ssp(7)
        ocean.resample_ssp(123)
        assert ocean.active_site_index == first[0]
        assert np.array_equal(ocean.sound_speeds, first[1])

    def test_field_version_changes_on_every_draw(self, two_sites):
        ocean = _ocean(list(two_sites))
        versions = []
        for seed in range(4):
            ocean.resample_ssp(seed)
            versions.append(ocean.field_version)
        assert len(set(versions)) == 4

    def test_sites_of_different_ground_size_are_rejected(self, tmp_path):
        a = _site(_pool(tmp_path / "a.npz", 1, 0.0), 4924.0, ATL3)
        b = _site(_pool(tmp_path / "b.npz", 2, 8.0), 4000.0, NATL_NARROW)
        with pytest.raises(ValueError, match=r"sites\[1\]"):
            _ocean([a, b])

    def test_empty_site_list_is_rejected(self):
        with pytest.raises(ValueError, match="at least one"):
            _ocean([])

    def test_site_is_drawn_before_the_start_positions(self, two_sites):
        import gymnasium as gym

        a, b = two_sites
        b = dict(b, bathymetry={"type": "flat", "depth_m": 120.0})
        cfg = load_config(
            {},
            overrides={
                "ocean": {"type": "multisite", "sites": [a, b], "domain": {"z_m": 5720.0}},
                "source": {"position_m": "random", "random_depth_m": 500.0},
                "platform": {
                    "position_m": "random",
                    "random_depth_m": 100.0,
                    "battery_hours": 2.0,
                },
                "propagation": {"model": "spherical"},
                "termination": {"out_of_bounds": False},
            },
        )
        env = gym.make("Marlin-v3", config=cfg)
        u = env.unwrapped
        seen = set()
        for seed in range(10):
            env.reset(seed=seed)
            site = u.ocean.active_site_index
            seen.add(site)
            expected = 500.0 if site == 0 else 60.0
            assert u.source.position[2] == pytest.approx(expected), (
                seed,
                site,
                u.source.position[2],
            )
        assert seen == {0, 1}
        env.close()
