"""Tests for the ocean module."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.ocean.bathymetry import (
    create_bathymetry,
    flat_bathymetry,
    seamount_bathymetry,
    slope_bathymetry,
)
from marlin.ocean.factory import create_ocean
from marlin.ocean.sediment import SedimentDB
from marlin.ocean.sound_speed import constant_ssp, mackenzie_ssp, munk_ssp


class TestSoundSpeed:
    """Sound-speed profile functions."""

    def test_constant_ssp(self):
        depths = np.linspace(0, 5000, 100)
        speeds = constant_ssp(depths, c0=1500.0)
        assert np.all(speeds == 1500.0)
        assert len(speeds) == 100

    def test_munk_ssp_channel(self):
        depths = np.linspace(0, 5000, 500)
        speeds = munk_ssp(depths)
        # Munk profile has a minimum around 1000-1300 m
        min_idx = np.argmin(speeds)
        assert 500 < depths[min_idx] < 2000, f"Minimum at {depths[min_idx]} m"
        assert speeds[min_idx] < speeds[0]
        assert speeds[min_idx] < speeds[-1]

    def test_mackenzie_ssp(self):
        depths = np.array([0, 100, 500, 1000, 5000])
        temps = np.full_like(depths, 10.0)
        salts = np.full_like(depths, 35.0)
        speeds = mackenzie_ssp(temps, salts, depths)
        assert speeds[0] > 1400
        assert len(speeds) == 5
        # Speed should generally increase with depth (pressure effect)
        assert speeds[-1] > speeds[0]


class TestBathymetry:
    """Bathymetry generation."""

    def test_flat(self):
        x = np.linspace(0, 10000, 50)
        y = np.linspace(0, 10000, 50)
        bathy = flat_bathymetry(x, y, depth_m=3000)
        assert bathy.shape == (50, 50)
        assert np.all(bathy == 3000)

    def test_slope(self):
        x = np.linspace(0, 10000, 50)
        y = np.linspace(0, 10000, 50)
        bathy = slope_bathymetry(x, y, depth_m=1000, grad_x=0.4)
        assert bathy.shape == (50, 50)
        assert bathy[-1, 0] > bathy[0, 0]

    def test_seamount(self):
        x = np.linspace(0, 20000, 100)
        y = np.linspace(0, 20000, 100)
        bathy = seamount_bathymetry(x, y, depth_m=5000, height_m=4500, sigma_m=3000)
        assert bathy.shape == (100, 100)
        centre = bathy[50, 50]
        corner = bathy[0, 0]
        assert centre < corner  # Seamount is shallower at centre

    def test_factory(self, default_config):
        x = np.linspace(0, 10000, 20)
        y = np.linspace(0, 10000, 20)
        bathy = create_bathymetry(default_config.ocean.bathymetry, x, y)
        assert bathy.shape == (20, 20)


#: The BST v2.0 classes are not redistributed (see MARLIN_SEDIMENT_DIR in marlin/ocean/sediment.py).
needs_sediment_map = pytest.mark.skipif(
    SedimentDB()._grid is None, reason="needs the BST v2.0 sediment map"
)


class TestSediment:
    """Sediment database."""

    def test_singleton(self):
        db1 = SedimentDB()
        db2 = SedimentDB()
        assert db1 is db2

    def test_get_properties(self):
        db = SedimentDB()
        props = db.get_properties(45.0, -30.0)
        assert props.density > 0
        assert props.attenuation >= 0
        assert props.ssr > 0

    @needs_sediment_map
    def test_no_data_and_out_of_extent_fall_back_to_logged_default(self, caplog):
        import logging

        from marlin.ocean.sediment import DEFAULT_SEDIMENT

        db = SedimentDB()
        db._warned_fallback = False  # singleton: reset the once-per-instance guard
        with caplog.at_level(logging.WARNING, logger="marlin.ocean.sediment"):
            east_nz = db.get_properties(-42.0, 175.0)  # beyond the 170E extent
            arctic = db.get_properties(75.0, 10.0)  # in-extent no-data cell
        assert east_nz is DEFAULT_SEDIMENT
        assert arctic is DEFAULT_SEDIMENT
        warnings = [r for r in caplog.records if "deep-ocean-clay default" in r.message]
        assert len(warnings) == 1  # warned once per database instance
        study_site = db.get_properties(31.0, -44.0)
        assert study_site is not DEFAULT_SEDIMENT


class TestOceanFactory:
    """Ocean creation."""

    def test_create_idealised(self, default_config):
        ocean = create_ocean(default_config.ocean)
        assert ocean.x_size > 0
        assert ocean.y_size > 0
        assert ocean.z_size > 0

    def test_get_slice(self, default_config):
        ocean = create_ocean(default_config.ocean)
        x_max = ocean.x_size
        y_mid = ocean.y_size / 2
        sl = ocean.get_slice(
            start_xy=(0.0, y_mid),
            end_xy=(x_max, y_mid),
            source_depth=500.0,
            receiver_depth=100.0,
        )
        assert sl.ranges is not None
        assert sl.depths is not None
        assert sl.sound_speeds is not None
        assert sl.sound_speeds.shape == (len(sl.ranges), len(sl.depths))


class TestHfevaTable:
    """The seabed table is the APL-UW handbook table in HFEVA category order (1-23)."""

    def test_table_is_the_handbook(self):
        from marlin.ocean.sediment import _SEDIMENT_TABLE, DEFAULT_SEDIMENT

        assert len(_SEDIMENT_TABLE) == 23
        assert _SEDIMENT_TABLE[0].name == "Rough Rock" and _SEDIMENT_TABLE[22].name == "Clay"
        clay = _SEDIMENT_TABLE[22]
        assert abs(clay.ssr - 0.98) < 1e-9 and abs(clay.attenuation - 0.081) < 1e-3
        vcs = _SEDIMENT_TABLE[4]
        assert (
            vcs.name == "Very Coarse Sand"
            and abs(vcs.ssr - 1.3067) < 1e-9
            and abs(vcs.attenuation - 0.910) < 2e-3
        )
        assert abs(_SEDIMENT_TABLE[0].attenuation - 54.575 * 0.0137) < 1e-3
        # no-data default is clay, not a lossy invented class
        assert DEFAULT_SEDIMENT.attenuation < 0.1 and DEFAULT_SEDIMENT.ssr == 0.98

    def test_categories_are_one_based(self):
        """HFEVA category c is row c - 1; 0, 888 and 999 carry no class
        (Chu et al. 2017, Table 2)."""
        from marlin.ocean.sediment import properties_for_code

        assert properties_for_code(1).name == "Rough Rock"
        assert (
            properties_for_code(3).name == "Gravel, Cobble or Pebble"
            and abs(properties_for_code(3).ssr - 1.8) < 1e-9
        )
        assert properties_for_code(9).name == "Sand or Medium Sand"
        assert (
            properties_for_code(18).name == "Silt"
            and abs(properties_for_code(18).ssr - 0.9873) < 1e-9
        )
        assert properties_for_code(23).name == "Clay"
        assert properties_for_code(0) is None and properties_for_code(24) is None
        assert properties_for_code(888) is None and properties_for_code(999) is None

    def test_lookup_maps_grid_codes(self, tmp_path):
        from marlin.ocean.sediment import DEFAULT_SEDIMENT, SedimentDB

        grid = np.full((3, 3), 999, dtype=np.int32)
        grid[1, 1] = 9  # medium sand at the centre
        grid[0, 0] = 0  # a seam value
        np.save(tmp_path / "stitched_data.npy", grid)
        SedimentDB._instance = None
        try:
            db = SedimentDB(tmp_path)
            assert db.get_properties(0.0, 0.0).name == "Sand or Medium Sand"
            assert db.get_properties(-80.0, -170.0) == DEFAULT_SEDIMENT
            assert db.get_properties(80.0, 170.0) == DEFAULT_SEDIMENT
        finally:
            SedimentDB._instance = None


class TestGebcoFrame:
    """GEBCO is read at the geographic position of each UTM node (same frame as the
    hydrography)."""

    def test_linear_ramp_is_reproduced_at_the_nodes(self):
        from marlin.data.gebco import sample_on_utm_grid
        from marlin.ocean.real import signed_from_latlon, signed_to_latlon

        lats = np.linspace(48.4, 50.6, 60)
        lons = np.linspace(-8.6, -6.4, 60)
        # a plane in (lat, lon)
        depth = 100.0 + 400.0 * (lats[:, None] - 48.4) + 50.0 * (lons[None, :] + 8.6)
        e0, n0, zone, _ = signed_from_latlon(48.5, -8.5)
        x_vals = np.arange(0.0, 150_001.0, 10_000.0)
        y_vals = np.arange(0.0, 200_001.0, 10_000.0)
        got = sample_on_utm_grid(lats, lons, depth, x_vals, y_vals, e0, n0, zone)
        for i in (0, 7, 15):
            for j in (0, 10, 20):
                lat, lon = signed_to_latlon(x_vals[i] + e0, y_vals[j] + n0, zone)
                want = 100.0 + 400.0 * (lat - 48.4) + 50.0 * (lon + 8.6)
                assert abs(got[i, j] - want) < 0.5


class TestSedimentRegistration:
    """The mosaic must be read at the right latitude: land points return the land code and
    ocean points a class."""

    # Sahara, Tibet, Kansas, central Australia
    LAND = [(25.0, 10.0), (30.0, 90.0), (38.0, -98.0), (-25.0, 135.0)]
    # N Atlantic, N Pacific, S Atlantic, southern North Sea
    OCEAN = [(20.0, -40.0), (20.0, -150.0), (-40.0, -20.0), (54.0, 3.0)]

    @needs_sediment_map
    def test_land_points_carry_no_class(self):
        from marlin.ocean.sediment import HFEVA_CODE_MAX, HFEVA_CODE_MIN, SedimentDB

        db = SedimentDB()
        if db._grid is None:
            pytest.skip("sediment mosaic not bundled")
        for lat, lon in self.LAND:
            c = db.code_at(lat, lon)
            assert not (HFEVA_CODE_MIN <= c <= HFEVA_CODE_MAX), (
                f"land at ({lat}, {lon}) reads class {c}"
            )

    @needs_sediment_map
    def test_ocean_points_carry_a_class(self):
        from marlin.ocean.sediment import HFEVA_CODE_MAX, HFEVA_CODE_MIN, SedimentDB

        db = SedimentDB()
        if db._grid is None:
            pytest.skip("sediment mosaic not bundled")
        for lat, lon in self.OCEAN:
            c = db.code_at(lat, lon)
            assert HFEVA_CODE_MIN <= c <= HFEVA_CODE_MAX, f"ocean at ({lat}, {lon}) reads code {c}"


class TestProfilePoolPath:
    """ssp_mismatch.profile_cache is resolved against the repository root as well as the
    working directory."""

    def test_relative_pool_path_resolves_from_any_directory(self, tmp_path, monkeypatch):
        from pathlib import Path

        from marlin.ocean.mismatch import _resolve_pool_path

        root = Path(__file__).resolve().parents[1]
        rel = "experiments/paper_a/inputs/atl3_train_tb.npz"
        if not (root / rel).exists():
            pytest.skip("archived ATL3 pool not present")
        monkeypatch.chdir(tmp_path)
        assert _resolve_pool_path(rel) == root / rel
        monkeypatch.chdir(root)
        assert _resolve_pool_path(rel) == root / rel

    def test_missing_relative_pool_path_is_saved_under_the_root(self, tmp_path, monkeypatch):
        from pathlib import Path

        from marlin.ocean.mismatch import _resolve_pool_path

        root = Path(__file__).resolve().parents[1]
        monkeypatch.chdir(tmp_path)
        assert _resolve_pool_path("no/such/pool.npz") == root / "no/such/pool.npz"

    def test_cwd_copy_does_not_shadow_the_archived_pool(self, tmp_path, monkeypatch):
        from pathlib import Path

        from marlin.ocean.mismatch import _resolve_pool_path

        root = Path(__file__).resolve().parents[1]
        rel = "experiments/paper_a/inputs/atl3_train_tb.npz"
        if not (root / rel).exists():
            pytest.skip("archived ATL3 pool not present")
        stray = tmp_path / rel
        stray.parent.mkdir(parents=True)
        stray.write_bytes(b"stale")
        monkeypatch.chdir(tmp_path)
        assert _resolve_pool_path(rel) == root / rel
