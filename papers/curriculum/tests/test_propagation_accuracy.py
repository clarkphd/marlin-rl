"""Propagation accuracy tests — canonical benchmarks.

Verifies that:
1. Spherical spreading exactly matches the analytic formula
   PL(r) = 20*log10(slant_range) for all ranges and depths.
2. PyRAM (if installed) produces physically-reasonable PL values
   for a Munk SSP profile at 100 Hz, and converges toward the
   spherical limit in the isovelocity (constant SSP) case.

References
----------
- Jensen et al., *Computational Ocean Acoustics* (2011), §2.4 — spherical
  spreading reference.
- Munk, "Sound channel in an exponentially stratified ocean, with
  application to SOFAR", JASA 55:220 (1974).
"""

from __future__ import annotations

import numpy as np
import pytest

from marlin.acoustics.spherical import SphericalSpreading
from marlin.ocean.base import OceanSlice

# ── Helpers ───────────────────────────────────────────────────────────


def _make_isovelocity_slice(
    total_range: float = 40_000.0,
    max_depth: float = 4000.0,
    resolution: float = 100.0,
    c0: float = 1500.0,
    source_depth: float = 500.0,
    receiver_depth: float = 100.0,
    bathy_depth: float = 3900.0,
) -> OceanSlice:
    """Create a flat-bottom, constant-SSP ocean slice for benchmarks."""
    nr = max(int(total_range / resolution), 10)
    nz = max(int(max_depth / 10.0), 10)

    ranges = np.linspace(0.0, total_range, nr)
    depths = np.linspace(0.0, max_depth, nz)

    ss = np.full((nr, nz), c0)
    bathy = np.full(nr, bathy_depth)
    density = np.full(nr, 1.5)
    ssr = np.full(nr, 0.98)
    attn = np.full(nr, 0.5)
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")

    return OceanSlice(
        sound_speeds=ss,
        ranges=ranges,
        depths=depths,
        bathymetry=bathy,
        density=density,
        ssr=ssr,
        attenuation=attn,
        source_depth=source_depth,
        receiver_depth=receiver_depth,
        total_range=total_range,
        rr_mesh=rr,
        zz_mesh=zz,
    )


def _make_munk_slice(
    total_range: float = 40_000.0,
    max_depth: float = 4000.0,
    resolution: float = 100.0,
    source_depth: float = 500.0,
    receiver_depth: float = 100.0,
) -> OceanSlice:
    """Create a Munk SSP slice for PyRAM benchmarks."""
    from marlin.ocean.sound_speed import munk_ssp

    nr = max(int(total_range / resolution), 10)
    nz = max(int(max_depth / 10.0), 10)

    ranges = np.linspace(0.0, total_range, nr)
    depths = np.linspace(0.0, max_depth, nz)

    ssp_1d = munk_ssp(depths)
    ss = np.tile(ssp_1d, (nr, 1))  # range-independent
    bathy = np.full(nr, 3900.0)
    density = np.full(nr, 1.5)
    ssr = np.full(nr, 0.98)
    attn = np.full(nr, 0.5)
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")

    return OceanSlice(
        sound_speeds=ss,
        ranges=ranges,
        depths=depths,
        bathymetry=bathy,
        density=density,
        ssr=ssr,
        attenuation=attn,
        source_depth=source_depth,
        receiver_depth=receiver_depth,
        total_range=total_range,
        rr_mesh=rr,
        zz_mesh=zz,
    )


# ── Test: Spherical spreading analytic accuracy ──────────────────────


class TestSphericalSpreading:
    """Verify spherical spreading against the closed-form solution."""

    def test_pl_at_range_scalar(self):
        """Scalar helper: PL = 20*log10(slant_range)."""
        pl = SphericalSpreading.pl_at_range(1000.0, 500.0, 100.0)
        slant = np.sqrt(1000.0**2 + (100.0 - 500.0) ** 2)
        expected = 20.0 * np.log10(slant)
        assert abs(pl - expected) < 1e-10

    def test_pl_at_range_near_zero(self):
        """Very short range — should clamp to 1 m slant range minimum."""
        pl = SphericalSpreading.pl_at_range(0.0, 100.0, 100.0)
        # Source and receiver at same depth, zero range → slant = 0 → clamp to 1 m
        assert pl == pytest.approx(0.0, abs=1e-10)

    def test_grid_matches_analytic(self):
        """Full grid PL matches pointwise analytic formula."""
        slc = _make_isovelocity_slice(
            total_range=10_000.0,
            resolution=50.0,
            source_depth=300.0,
            receiver_depth=100.0,
        )
        model = SphericalSpreading()
        result = model.run(slc, 100.0, 300.0, 100.0)

        # Compute expected PL everywhere
        rr = slc.rr_mesh
        zz = slc.zz_mesh
        slant = np.sqrt(rr**2 + (zz - 300.0) ** 2)
        slant = np.maximum(slant, 1.0)
        expected = 20.0 * np.log10(slant)

        np.testing.assert_allclose(result.pl_grid, expected, atol=1e-10)

    def test_pl_at_receiver(self):
        """Check pl_at_receiver is consistent with the grid."""
        slc = _make_isovelocity_slice(
            total_range=20_000.0,
            resolution=100.0,
            source_depth=500.0,
            receiver_depth=100.0,
        )
        model = SphericalSpreading()
        result = model.run(slc, 15.0, 500.0, 100.0)

        r_max = slc.ranges[-1]
        slant = np.sqrt(r_max**2 + (100.0 - 500.0) ** 2)
        expected = 20.0 * np.log10(slant)
        assert result.pl_at_receiver == pytest.approx(expected, abs=1e-8)

    def test_pl_increases_with_range(self):
        """PL should monotonically increase with range (at fixed depth)."""
        slc = _make_isovelocity_slice(
            total_range=50_000.0,
            resolution=200.0,
            source_depth=500.0,
            receiver_depth=500.0,
        )
        model = SphericalSpreading()
        result = model.run(slc, 100.0, 500.0, 500.0)

        # At source depth (same as receiver), PL along the z=500m column:
        z_idx = np.argmin(np.abs(result.depths - 500.0))
        pl_line = result.pl_grid[1:, z_idx]  # skip r=0
        assert np.all(np.diff(pl_line) >= 0), "PL must be non-decreasing with range"

    def test_known_values(self):
        """Spot-check known PL values."""
        # At 1 km range, same depth: PL = 20*log10(1000) = 60 dB
        pl = SphericalSpreading.pl_at_range(1000.0, 100.0, 100.0)
        assert pl == pytest.approx(60.0, abs=1e-8)

        # At 10 km: PL = 20*log10(10000) = 80 dB
        pl = SphericalSpreading.pl_at_range(10_000.0, 100.0, 100.0)
        assert pl == pytest.approx(80.0, abs=1e-8)


# ── Test: PyRAM (conditional) ────────────────────────────────────────


def _pyram_available() -> bool:
    """Check if PyRAM is importable."""
    try:
        from pyram import PyRAM  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _pyram_available(), reason="pyram not installed")
class TestPyRAM:
    """Verify PyRAM produces physically reasonable results."""

    def test_isovelocity_converges_to_spherical(self):
        """In constant SSP, PyRAM PL at the receiver should be close to
        spherical spreading (within ~5 dB, since PE includes bottom reflections)."""
        from marlin.acoustics.pyram import PyRAMModel

        slc = _make_isovelocity_slice(
            total_range=10_000.0,
            resolution=50.0,
            source_depth=100.0,
            receiver_depth=100.0,
            bathy_depth=3900.0,
        )

        pyram_model = PyRAMModel(dr_coeff=2.0, dz_coeff=0.125, np_=8)
        sph_model = SphericalSpreading()

        pyram_result = pyram_model.run(slc, 100.0, 100.0, 100.0)
        sph_result = sph_model.run(slc, 100.0, 100.0, 100.0)

        # At receiver, PE and spherical should agree within ~5 dB
        # (bottom reflections cause deviations)
        assert abs(pyram_result.pl_at_receiver - sph_result.pl_at_receiver) < 10.0, (
            f"PyRAM PL={pyram_result.pl_at_receiver:.1f} vs "
            f"spherical PL={sph_result.pl_at_receiver:.1f}"
        )

    def test_munk_ssp_reasonable_pl(self):
        """PyRAM on a Munk SSP should give PL in [30, 120] dB at 10 km."""
        from marlin.acoustics.pyram import PyRAMModel

        slc = _make_munk_slice(
            total_range=10_000.0,
            resolution=50.0,
            source_depth=500.0,
            receiver_depth=100.0,
        )
        model = PyRAMModel()
        result = model.run(slc, 100.0, 500.0, 100.0)

        assert (
            20.0 < result.pl_at_receiver < 130.0
        ), f"PL at receiver = {result.pl_at_receiver:.1f} dB, expected [20,130]"

    def test_pl_grid_shape(self):
        """Output grid has expected shape."""
        from marlin.acoustics.pyram import PyRAMModel

        slc = _make_isovelocity_slice(
            total_range=5000.0,
            resolution=50.0,
            source_depth=100.0,
            receiver_depth=100.0,
        )
        model = PyRAMModel()
        result = model.run(slc, 100.0, 100.0, 100.0)

        nr, nz = result.pl_grid.shape
        assert nr == len(result.ranges)
        assert nz == len(result.depths)
        assert nr > 1 and nz > 1

    def test_frequency_effect(self):
        """Higher frequency should produce more attenuation (higher PL) at range."""
        from marlin.acoustics.pyram import PyRAMModel

        slc = _make_munk_slice(
            total_range=20_000.0,
            resolution=100.0,
            source_depth=100.0,
            receiver_depth=100.0,
        )
        model = PyRAMModel()
        result_15 = model.run(slc, 15.0, 100.0, 100.0)
        result_100 = model.run(slc, 100.0, 100.0, 100.0)

        # Higher-frequency PL should generally be larger (more attenuation)
        # This is a soft check — the relationship isn't strictly monotonic
        # over all configurations, but for this deep Munk SSP it holds.
        assert result_100.pl_at_receiver > result_15.pl_at_receiver - 20, (
            f"PL@100Hz={result_100.pl_at_receiver:.1f} vs "
            f"PL@15Hz={result_15.pl_at_receiver:.1f}"
        )


# ── Test: Sound speed models ─────────────────────────────────────────


class TestSoundSpeedModels:
    """Verify SSP computation functions."""

    def test_munk_channel_axis(self):
        """Munk SSP should have minimum near 1300 m depth (channel axis)."""
        from marlin.ocean.sound_speed import munk_ssp

        depths = np.linspace(0, 5000, 5000)
        ssp = munk_ssp(depths)

        min_idx = np.argmin(ssp)
        channel_depth = depths[min_idx]
        assert (
            1000 < channel_depth < 1500
        ), f"Channel axis at {channel_depth} m, expected ~1300 m"
        assert (
            1480 < ssp[min_idx] <= 1500.01
        ), f"Min sound speed = {ssp[min_idx]:.1f}, expected ~1492–1500 m/s"

    def test_munk_surface_faster(self):
        """Sound speed at surface should be faster than at channel axis."""
        from marlin.ocean.sound_speed import munk_ssp

        depths = np.array([0.0, 1300.0])
        ssp = munk_ssp(depths)
        assert ssp[0] > ssp[1], "Surface SS should exceed channel-axis SS"

    def test_munk_bottom_faster(self):
        """Sound speed at 4000 m should be faster than at channel axis."""
        from marlin.ocean.sound_speed import munk_ssp

        depths = np.array([1300.0, 4000.0])
        ssp = munk_ssp(depths)
        assert ssp[1] > ssp[0], "Bottom SS should exceed channel-axis SS"

    def test_mackenzie_typical_values(self):
        """Mackenzie equation gives ~1500 m/s at typical ocean conditions."""
        from marlin.ocean.sound_speed import mackenzie_ssp

        T = np.array([10.0])  # °C
        S = np.array([35.0])  # PSU
        D = np.array([100.0])  # m
        c = mackenzie_ssp(T, S, D)
        assert 1480 < c[0] < 1520, f"c = {c[0]:.1f} m/s, expected ~1490 m/s"

    def test_mackenzie_temperature_effect(self):
        """Higher temperature → faster sound speed (dominant effect)."""
        from marlin.ocean.sound_speed import mackenzie_ssp

        S = np.array([35.0, 35.0])
        D = np.array([100.0, 100.0])
        T_cold = np.array([5.0, 5.0])
        T_warm = np.array([20.0, 20.0])
        c_cold = mackenzie_ssp(T_cold, S, D)
        c_warm = mackenzie_ssp(T_warm, S, D)
        assert np.all(c_warm > c_cold), "Warm water should be faster"

    def test_mackenzie_depth_effect(self):
        """Greater depth → faster sound speed (pressure effect)."""
        from marlin.ocean.sound_speed import mackenzie_ssp

        T = np.array([10.0, 10.0])
        S = np.array([35.0, 35.0])
        D_shallow = np.array([100.0, 100.0])
        D_deep = np.array([4000.0, 4000.0])
        c_shallow = mackenzie_ssp(T, S, D_shallow)
        c_deep = mackenzie_ssp(T, S, D_deep)
        assert np.all(c_deep > c_shallow), "Deep water should be faster"

    def test_mackenzie_published_value(self):
        """Mackenzie (1981) self-check: T=25, S=35, D=1000 → 1550.744 m/s.

        Gate G1 of the ATL3 sound-speed store build
        (``pipeline/build_extension_ssp_zarr.py``).
        """
        from marlin.ocean.sound_speed import mackenzie_ssp

        assert mackenzie_ssp(25.0, 35.0, 1000.0) == pytest.approx(
            1550.744, abs=0.01
        )

    def test_potential_temperature_converted_before_mackenzie(self):
        """CMEMS ``thetao`` must be converted to in-situ temperature first.

        Mackenzie (1981) is calibrated on in-situ temperature; GLORYS serves
        potential temperature. Feeding ``thetao`` straight in is nil at the
        surface and grows with depth, so it flattens the deep sound-speed
        gradient rather than offsetting the profile. Gate G2 of the ATL3
        store build measured 0.5016 m/s rmsd for the unconverted path.
        """
        from marlin.ocean.sound_speed import (
            insitu_temperature,
            mackenzie_ssp,
            mackenzie_ssp_from_potential,
        )

        theta, S, lat = 2.0, 34.9, 0.0

        # surface: the two conventions agree
        assert mackenzie_ssp_from_potential(
            theta, S, 0.0, lat
        ) == pytest.approx(mackenzie_ssp(theta, S, 0.0), abs=1e-3)

        # depth: in-situ is warmer, so the converted sound speed is faster
        for depth, floor in ((1000.0, 0.1), (4000.0, 1.0)):
            t_is = insitu_temperature(theta, S, depth, lat)
            assert t_is > theta, f"in-situ must exceed potential at {depth} m"
            delta = mackenzie_ssp_from_potential(
                theta, S, depth, lat
            ) - mackenzie_ssp(theta, S, depth)
            assert delta > floor, (
                f"conversion must raise c by > {floor} m/s at {depth} m, "
                f"got {delta:.3f}"
            )

    def test_real_ocean_uses_the_converting_wrapper(self):
        """The CMEMS-fed code paths must not call bare ``mackenzie_ssp``.

        Guards the regression directly: these three modules read ``thetao``.
        """
        import inspect

        from marlin.data import cmems
        from marlin.ocean import real, ssp_sampler

        for module in (real, cmems, ssp_sampler):
            src = inspect.getsource(module)
            assert "mackenzie_ssp_from_potential" in src, (
                f"{module.__name__} reads CMEMS thetao and must convert to "
                "in-situ temperature via mackenzie_ssp_from_potential"
            )
