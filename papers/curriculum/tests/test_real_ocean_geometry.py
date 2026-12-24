"""Regression tests for the UTM signed-northing frame in RealOcean.

UTM applies a 10,000 km false northing south of the equator, so a region
spanning the equator (e.g. the ATL3 patch at ±0.2°) used to yield a
negative y extent (n_max − n_min ≈ −9,956 km) and an empty y grid —
found 2026-07-10 while wiring the ATL3 mismatch curriculum. These tests
pin the hemisphere-continuous conversion helpers without needing any
CMEMS/GEBCO data.
"""

from __future__ import annotations

import numpy as np
import pytest

from marlin.ocean.real import signed_from_latlon, signed_to_latlon

M_PER_DEG_LAT = 111_320.0  # nominal metres per degree of latitude


class TestSignedNorthingFrame:
    def test_equator_crossing_region_has_positive_extent(self):
        # The ATL3 training patch: 0.4° spanning the equator.
        e_min, n_min, zone, _ = signed_from_latlon(-0.2, -10.2)
        e_max, n_max, _, _ = signed_from_latlon(0.2, -9.8, force_zone_number=zone)
        y_size = n_max - n_min
        x_size = e_max - e_min
        assert y_size > 0, "equator-crossing y extent must be positive"
        assert y_size == pytest.approx(0.4 * M_PER_DEG_LAT, rel=0.01)
        assert x_size == pytest.approx(0.4 * M_PER_DEG_LAT, rel=0.01)

    def test_southern_only_region_unchanged(self):
        _, n_min, zone, _ = signed_from_latlon(-37.0, -40.0)
        _, n_max, _, _ = signed_from_latlon(-36.0, -40.0, force_zone_number=zone)
        assert (n_max - n_min) == pytest.approx(M_PER_DEG_LAT, rel=0.01)
        assert n_min < 0 and n_max < 0

    def test_northern_region_matches_raw_utm(self):
        import utm

        e_s, n_s, zone_s, _ = signed_from_latlon(36.0, -40.0)
        e_r, n_r, zone_r, _ = utm.from_latlon(36.0, -40.0)
        assert (e_s, n_s, zone_s) == (e_r, n_r, zone_r)

    @pytest.mark.parametrize(
        "lat,lon",
        [(-0.2, -10.2), (-0.001, -10.0), (0.0, -10.0), (0.15, -9.9), (36.5, -39.5)],
    )
    def test_roundtrip(self, lat, lon):
        e, n, zone, _ = signed_from_latlon(lat, lon)
        lat2, lon2 = signed_to_latlon(e, n, zone)
        assert lat2 == pytest.approx(lat, abs=1e-6)
        assert lon2 == pytest.approx(lon, abs=1e-6)

    def test_grid_across_the_seam_is_monotonic_in_latitude(self):
        # Walk a y grid across the equator (the loop RealOcean runs when
        # placing CMEMS data) and require strictly increasing latitude.
        e0, n0, zone, _ = signed_from_latlon(-0.2, -10.0)
        lats = [
            signed_to_latlon(e0, n0 + dy, zone)[0]
            for dy in np.arange(0.0, 44_500.0, 1_000.0)
        ]
        assert all(b > a for a, b in zip(lats, lats[1:]))
        assert lats[0] == pytest.approx(-0.2, abs=1e-4)
        # ~44 km north of −0.2°; UTM scale factor makes this ≈ 0.20°
        assert lats[-1] == pytest.approx(0.20, abs=0.01)


class TestFlatSeabedFallback:
    """A real ocean without GEBCO takes its flat seabed depth from the config."""

    @staticmethod
    def _bare(z_max: float):
        import numpy as np

        from marlin.ocean.real import RealOcean

        o = RealOcean.__new__(RealOcean)
        o.x_vals = np.linspace(0.0, 2000.0, 3)
        o.y_vals = np.linspace(0.0, 2000.0, 3)
        o.z_vals = np.linspace(0.0, z_max, 11)
        return o

    def test_configured_flat_depth_is_used(self):
        from marlin.config.schema import OceanConfig

        o = self._bare(5720.0)
        cfg = OceanConfig(type="real", bathymetry={"type": "flat", "depth_m": 4924.0})
        o._load_bathymetry(cfg)
        assert float(o._bathy_2d.min()) == float(o._bathy_2d.max()) == 4924.0

    def test_depth_is_clipped_to_the_deepest_sound_speed_level(self):
        from marlin.config.schema import OceanConfig

        o = self._bare(5000.0)
        cfg = OceanConfig(type="real", bathymetry={"type": "flat", "depth_m": 9000.0})
        o._load_bathymetry(cfg)
        assert float(o._bathy_2d.max()) == 5000.0
