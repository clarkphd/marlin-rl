"""Tests for the acoustics module."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.acoustics.factory import create_propagation
from marlin.acoustics.result import PLResult
from marlin.acoustics.spherical import SphericalSpreading
from marlin.config.defaults import DEFAULT_ENV_CONFIG
from marlin.config.schema import MarlinConfig
from marlin.ocean.base import OceanSlice


@pytest.fixture
def simple_slice() -> OceanSlice:
    """A minimal ocean slice for testing."""
    ranges = np.linspace(100, 20000, 200)
    depths = np.linspace(0, 5000, 100)
    speeds_2d = 1500.0 * np.ones((200, 100))
    bathy = 5000.0 * np.ones(200)
    density = 1.5 * np.ones(200)
    ssr = 1.0 * np.ones(200)
    attenuation = 0.5 * np.ones(200)
    rr_mesh, zz_mesh = np.meshgrid(ranges, depths, indexing="ij")
    return OceanSlice(
        sound_speeds=speeds_2d,
        ranges=ranges,
        depths=depths,
        bathymetry=bathy,
        density=density,
        ssr=ssr,
        attenuation=attenuation,
        source_depth=500.0,
        receiver_depth=100.0,
        total_range=20000.0,
        rr_mesh=rr_mesh,
        zz_mesh=zz_mesh,
    )


class TestSpherical:
    """Spherical spreading model."""

    def test_run(self, simple_slice):
        model = SphericalSpreading()
        result = model.run(
            simple_slice,
            frequency=50.0,
            source_depth=500.0,
            receiver_depth=100.0,
        )
        assert isinstance(result, PLResult)
        assert result.pl_grid.shape == (200, 100)
        assert result.pl_at_receiver > 0

    def test_pl_increases_with_range(self, simple_slice):
        model = SphericalSpreading()
        result = model.run(
            simple_slice,
            frequency=50.0,
            source_depth=500.0,
            receiver_depth=100.0,
        )
        # PL at far range should be > PL at near range
        pl_near = result.pl_grid[10, 50]
        pl_far = result.pl_grid[-10, 50]
        assert pl_far > pl_near

    def test_pl_at_range_static(self):
        pl = SphericalSpreading.pl_at_range(
            1000.0, source_depth=0.0, receiver_depth=0.0
        )
        expected = 20 * np.log10(1000.0)
        assert abs(pl - expected) < 0.01


class TestFactory:
    """Propagation factory."""

    def test_create_spherical(self):
        from marlin.config.schema import PropagationConfig

        cfg = PropagationConfig(model="spherical")
        prop = create_propagation(cfg)
        assert isinstance(prop, SphericalSpreading)

    def test_create_spherical_from_default(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        prop = create_propagation(cfg.propagation)
        # Default uses spherical
        assert prop is not None
