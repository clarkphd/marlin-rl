"""Conformance tests for openspec/specs/propagation-loss/spec.md."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from marlin.acoustics.absorption import apply_volume_absorption, thorp_absorption
from marlin.acoustics.factory import create_propagation
from marlin.acoustics.pyram import PyRAMModel
from marlin.acoustics.spherical import SphericalSpreading
from marlin.config.schema import PropagationConfig
from marlin.ocean.base import OceanSlice

TESTS_DIR = Path(__file__).resolve().parents[1]


def make_slice(n_r: int = 21, n_z: int = 11) -> OceanSlice:
    ranges = np.linspace(0.0, 10_000.0, n_r)
    depths = np.linspace(0.0, 500.0, n_z)
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")
    return OceanSlice(
        sound_speeds=np.full((n_r, n_z), 1500.0),
        ranges=ranges,
        depths=depths,
        bathymetry=np.full(n_r, 500.0),
        density=np.full(n_r, 1.5),
        ssr=np.full(n_r, 0.98),
        attenuation=np.full(n_r, 0.5),
        source_depth=50.0,
        receiver_depth=100.0,
        total_range=10_000.0,
        rr_mesh=rr,
        zz_mesh=zz,
    )


class TestRegistryModelSelection:
    """Requirement: Registry-based model selection"""

    def test_unknown_model_fails_with_available_list(self):
        with pytest.raises(ValueError, match="spherical"):
            create_propagation(PropagationConfig(model="warp_drive"))

    def test_builtins_resolve(self):
        from marlin.registry import PROPAGATION_MODELS

        for name in ("spherical", "pyram", "cupyram", "uacpy"):
            assert name in PROPAGATION_MODELS


class TestPLResultConventions:
    """Requirement: PL result conventions"""

    def test_spherical_result_satisfies_conventions(self):
        sl = make_slice()
        result = SphericalSpreading().run(sl, 100.0, 50.0, 100.0)
        assert result.pl_grid.shape == (len(result.ranges), len(result.depths))
        assert np.all(np.diff(result.ranges) >= 0)
        assert result.runtime_s >= 0.0
        assert result.model_name == "spherical"


class TestSphericalExactLaw:
    """Requirement: Spherical spreading is the exact reference law"""

    def test_closed_form_values_at_canonical_ranges(self):
        pl = SphericalSpreading.pl_at_range
        assert pl(1.0, 100.0, 100.0) == pytest.approx(0.0, abs=1e-8)
        assert pl(1_000.0, 100.0, 100.0) == pytest.approx(60.0, abs=1e-8)
        assert pl(10_000.0, 100.0, 100.0) == pytest.approx(80.0, abs=1e-8)

    def test_reference_distance_floor(self):
        assert SphericalSpreading.pl_at_range(0.0, 100.0, 100.0) == pytest.approx(0.0)


class TestFallbackLabelling:
    """Requirement: Explicit fallback labelling"""

    def test_missing_solver_visible_in_result(self, monkeypatch):
        # Poison both the package and the already-imported submodule:
        # `from pyram.PyRAM import PyRAM` resolves a cached
        # sys.modules["pyram.PyRAM"] directly, bypassing the parent.
        monkeypatch.setitem(sys.modules, "pyram", None)
        monkeypatch.setitem(sys.modules, "pyram.PyRAM", None)
        result = PyRAMModel().run(make_slice(), 100.0, 50.0, 100.0)
        assert result.model_name == "pyram→spherical_fallback"
        assert np.isfinite(result.pl_at_receiver)


class TestPEGridGuard:
    """Requirement: PE grids need water below the seabed"""

    def test_seabed_filling_domain_rejected_at_config_time(self):
        from marlin.config.loader import load_config

        bad = {
            "propagation": {"model": "pyram"},
            "ocean": {
                "type": "idealised",
                "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 3000.0},
                "bathymetry": {"type": "flat", "depth_m": 3000.0},
            },
        }
        with pytest.raises(Exception, match="strictly greater"):
            load_config(bad)


class FakePyRAMModule:
    """Captures solver constructor kwargs; returns a minimal result set."""

    def __init__(self, recorder: dict):
        outer = self

        class PyRAM:
            def __init__(self, **kwargs):
                outer.recorder.update(kwargs)

            def run(self):
                nr, nz = 4, 3
                return {
                    "TL Grid": np.full((nz, nr), 60.0),
                    "Ranges": np.linspace(0.0, 3000.0, nr),
                    "Depths": np.linspace(0.0, 400.0, nz),
                    "TL Line": np.full(nr, 60.0),
                    "c0": 1500.0,
                }

        self.recorder = recorder
        self.PyRAM = PyRAM


class TestWavelengthGridSizing:
    """Requirement: Wavelength-based PE grid sizing"""

    def _run_with_fake_solver(self, monkeypatch, model_kwargs) -> dict:
        import types

        from marlin.acoustics.pyram import PyRAMModel

        captured: dict = {}
        fake = types.ModuleType("pyram.PyRAM")
        fake.PyRAM = FakePyRAMModule(captured).PyRAM
        parent = types.ModuleType("pyram")
        parent.PyRAM = fake
        monkeypatch.setitem(sys.modules, "pyram", parent)
        monkeypatch.setitem(sys.modules, "pyram.PyRAM", fake)
        PyRAMModel(**model_kwargs).run(make_slice(), 25.0, 50.0, 100.0)
        return captured

    def test_solver_receives_wavelength_scaled_steps(self, monkeypatch):
        captured = self._run_with_fake_solver(monkeypatch, {})
        # λ = 1500/25 = 60 m → dr = 2λ = 120 m, dz = λ/8 = 7.5 m, np = 8
        assert captured["dr"] == pytest.approx(120.0)
        assert captured["dz"] == pytest.approx(7.5)
        assert captured["np"] == 8

    def test_reference_speed_rescales_steps(self, monkeypatch):
        captured = self._run_with_fake_solver(monkeypatch, {"grid_reference_speed_ms": 1480.0})
        assert captured["dr"] == pytest.approx(2.0 * 1480.0 / 25.0)
        assert captured["dz"] == pytest.approx(0.125 * 1480.0 / 25.0)

    def test_schema_defaults_match_recorded_constants(self):
        from marlin.config.schema import PyRAMParams
        from marlin.constants import (
            DEFAULT_PE_DEPTH_STEP,
            DEFAULT_PE_PADE_TERMS,
            DEFAULT_PE_RANGE_STEP,
            REFERENCE_SOUND_SPEED,
        )

        params = PyRAMParams()
        assert params.dr_coeff == float(DEFAULT_PE_RANGE_STEP)
        assert params.dz_coeff == float(DEFAULT_PE_DEPTH_STEP)
        assert params.np_ == int(float(DEFAULT_PE_PADE_TERMS))
        assert params.grid_reference_speed_ms == float(REFERENCE_SOUND_SPEED)

    def test_default_grid_reproduces_reference_solution(self):
        """Default wavelength grid vs the RAM reference line: < 0.2 dB MAE
        (measured 0.13 dB — grid-convergence-level agreement; the
        < 1e-3 dB identity holds on the reference case's own grid)."""
        pytest.importorskip("pyram")
        from pyram.PyRAM import PyRAM

        freq = 50.0
        lam = 1500.0 / freq
        solver = PyRAM(
            freq=freq,
            zs=50.0,
            zr=50.0,
            z_ss=np.array([0.0, 100.0, 400.0]),
            rp_ss=np.array([0.0, 25000.0]),
            cw=np.array([[1480.0, 1530.0], [1520.0, 1530.0], [1530.0, 1530.0]]),
            z_sb=np.array([0.0]),
            rp_sb=np.array([0.0]),
            cb=np.array([[1368.0]]),
            rhob=np.array([[1.5]]),
            attn=np.array([[0.5]]),
            rbzb=np.column_stack([np.array([0.0, 40000.0]), np.array([200.0, 400.0])]),
            dr=2.0 * lam,
            dz=0.125 * lam,
            ndr=1,
            ndz=1,
            np=8,
            zmplt=500.0,
            rmax=50_000.0,
        )
        results = solver.run()
        ref = np.loadtxt(TESTS_DIR / "data" / "tl_ref_correct.line")
        pl = np.interp(ref[:, 0], np.asarray(results["Ranges"]), np.asarray(results["TL Line"]))
        mae = float(np.mean(np.abs(pl - ref[:, 1])))
        assert mae < 0.2, f"default-grid MAE vs RAM reference = {mae:.3f} dB"


class TestRAMReferenceAccuracy:
    """Requirement: RAM reference accuracy (canonical test:
    tests/test_ram_reference_claim.py — runs in the default suite)."""

    def test_canonical_test_pins_the_abstract_thresholds(self):
        canonical = TESTS_DIR / "test_ram_reference_claim.py"
        assert canonical.exists()
        text = canonical.read_text()
        assert "1e-3" in text and "1e-1" in text
        assert (TESTS_DIR / "data" / "tl_ref_correct.line").exists()


class CountingInner(SphericalSpreading):
    """Spherical model that counts how often it actually solves."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def run(self, *args, **kwargs):
        self.calls += 1
        return super().run(*args, **kwargs)


def make_idealised_ocean():
    from marlin.config.loader import load_config
    from marlin.ocean.factory import create_ocean

    cfg = load_config(
        {
            "ocean": {
                "type": "idealised",
                "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 500.0},
                "sound_speed": {"type": "constant", "value": 1500.0},
                "bathymetry": {"type": "flat", "depth_m": 480.0},
            }
        }
    )
    return create_ocean(cfg.ocean)


class TestCachedFieldReuse:
    """Requirement: Cached-field reuse and invalidation"""

    def test_identical_episodes_solve_once(self):
        from marlin.acoustics.cached import CachedPropagation

        inner = CountingInner()
        cached = CachedPropagation(inner, make_idealised_ocean(), slice_resolution_m=100.0)
        cached.precompute(100.0, (5000.0, 5000.0), 250.0, 100.0)
        cached.precompute(100.0, (5000.0, 5000.0), 250.0, 100.0)
        assert inner.calls == 1
        assert cached.cache_hits == 1 and cached.cache_misses == 1

    def test_changed_inputs_force_fresh_solves(self):
        from marlin.acoustics.cached import CachedPropagation

        inner = CountingInner()
        cached = CachedPropagation(inner, make_idealised_ocean(), slice_resolution_m=100.0)
        cached.precompute(100.0, (5000.0, 5000.0), 250.0, 100.0)
        cached.precompute(100.0, (6000.0, 5000.0), 250.0, 100.0)  # moved source
        cached.precompute(50.0, (6000.0, 5000.0), 250.0, 100.0)  # new frequency
        assert inner.calls == 3

    def test_resampled_ocean_invalidates_cache(self):
        from marlin.acoustics.cached import CachedPropagation

        ocean = make_idealised_ocean()
        inner = CountingInner()
        cached = CachedPropagation(inner, ocean, slice_resolution_m=100.0)
        cached.precompute(100.0, (5000.0, 5000.0), 250.0, 100.0)
        ocean.bump_field_version()  # what resample_ssp does internally
        cached.precompute(100.0, (5000.0, 5000.0), 250.0, 100.0)
        assert inner.calls == 2

    def test_mismatch_resample_bumps_field_version(self):
        from marlin.ocean.base import BaseOcean

        ocean = make_idealised_ocean()
        assert isinstance(ocean, BaseOcean)
        v0 = ocean.field_version
        ocean.bump_field_version()
        assert ocean.field_version == v0 + 1
        # MismatchOcean.resample_ssp calls bump_field_version after
        # rebuilding its field (asserted at source level to avoid the
        # heavy mismatch-sampler construction here).
        import inspect

        from marlin.ocean.mismatch import MismatchOcean

        assert "bump_field_version" in inspect.getsource(MismatchOcean.resample_ssp)

    def test_lookup_matches_scipy_linear_interpolation(self):
        from scipy.interpolate import RegularGridInterpolator

        from marlin.acoustics.cached import CachedPropagation

        inner = CountingInner()
        cached = CachedPropagation(inner, make_idealised_ocean(), slice_resolution_m=100.0)
        cached.precompute(100.0, (1000.0, 5000.0), 250.0, 100.0)
        field = cached._active
        rgi = RegularGridInterpolator(
            (field.ranges, field.depths),
            field.grid,
            method="linear",
            bounds_error=False,
            fill_value=field.fill,
        )
        rng = np.random.default_rng(0)
        rs = rng.uniform(field.ranges[0], field.ranges[-1], 50)
        zs = rng.uniform(field.depths[0], field.depths[-1], 50)
        for r, z in zip(rs, zs, strict=True):
            assert field.lookup(r, z) == pytest.approx(float(rgi([[r, z]])[0]), abs=1e-9)
        # outside the grid → worst-case fill
        assert field.lookup(field.ranges[-1] + 1e3, 10.0) == pytest.approx(field.fill)

    def test_run_at_uses_active_field_lookup(self):
        from marlin.acoustics.cached import CachedPropagation

        inner = CountingInner()
        cached = CachedPropagation(inner, make_idealised_ocean(), slice_resolution_m=100.0)
        cached.precompute(100.0, (1000.0, 5000.0), 250.0, 100.0)
        result = cached.run_at(3000.0, 200.0, 100.0, 250.0)
        assert result.model_name == "cached"
        assert result.pl_at_receiver == pytest.approx(cached._active.lookup(3000.0, 200.0))


class TestVolumeAbsorption:
    """Requirement: Volume absorption coefficients"""

    def test_thorp_grows_with_frequency(self):
        alphas = thorp_absorption(np.array([100.0, 300.0, 1000.0]))
        assert np.all(alphas > 0)
        assert np.all(np.diff(alphas) > 0)

    def test_apply_adds_range_proportional_term_without_mutation(self):
        pl = np.zeros((5, 3))
        ranges = np.array([0.0, 1000.0, 2000.0, 3000.0, 4000.0])
        out = apply_volume_absorption(pl, ranges, alpha_db_per_km=2.0)
        np.testing.assert_allclose(out[:, 0], [0.0, 2.0, 4.0, 6.0, 8.0])
        np.testing.assert_allclose(pl, 0.0)  # input untouched


class TestSlicePreparationCollapsesRepeatedProfiles:
    """Requirement: Slice preparation collapses repeated profiles"""

    def test_range_independent_slice_yields_one_profile(self):
        sl = make_slice()
        sl.sound_speeds = np.broadcast_to(sl.sound_speeds[0], sl.sound_speeds.shape).copy()
        args = sl.prepare_for_pyram()
        assert args["rp_ss"].shape == (1,) and float(args["rp_ss"][0]) == 0.0
        assert args["cw"].shape == (len(sl.depths), 1)
        np.testing.assert_array_equal(args["cw"][:, 0], sl.sound_speeds[0])

    def test_collapse_leaves_pe_field_unchanged(self):
        pytest.importorskip("pyram")
        from pyram.PyRAM import PyRAM

        sl = make_slice()
        n = len(sl.ranges)
        # Three runs of repeated profiles along range.
        ss = sl.sound_speeds.copy()
        ss[: n // 3] = ss[0]
        ss[n // 3 : 2 * n // 3] = ss[0] + 3.0
        ss[2 * n // 3 :] = ss[0] - 2.0
        sl.sound_speeds = ss
        collapsed = sl.prepare_for_pyram()
        assert collapsed["rp_ss"].shape == (3,)
        full = dict(collapsed)
        full["cw"] = ss.T.copy()
        full["rp_ss"] = sl.ranges.copy()

        def run(args):
            m = PyRAM(
                freq=100.0,
                zs=50.0,
                zr=30.0,
                dr=30.0,
                dz=1.875,
                rmax=float(sl.total_range),
                **{
                    k: args[k]
                    for k in ("z_ss", "rp_ss", "cw", "z_sb", "rp_sb", "cb", "rhob", "attn", "rbzb")
                },
            )
            return m.run()["TL Grid"]

        g_collapsed, g_full = run(collapsed), run(full)
        # PyRAM refreshes its tridiagonal matrices after every profile
        # setup; doing that at every step versus only at the three
        # boundaries perturbs the field at the 1e-3 dB level (measured
        # 1.6e-3 dB max, ~1e-4 dB at the receiver line), three orders of
        # magnitude below any sensor threshold. Assert that tolerance.
        d = np.abs(g_collapsed - g_full)
        assert float(np.nanmax(d)) < 5e-3
        assert float(np.nanmean(d)) < 5e-4


class TestSliceDepthNoiseTolerance:
    """Requirement: Slice preparation tolerates interpolator depth noise"""

    def test_sub_millimetre_overshoot_snapped(self):
        sl = make_slice()
        sl.bathymetry = np.full(len(sl.ranges), 500.0 + 2e-12)
        args = sl.prepare_for_pyram()
        assert float(args["rbzb"][:, 1].max()) == float(args["z_ss"][-1])
        assert float(args["rbzb"][:, 1].max()) <= float(args["z_ss"][-1])

    def test_genuine_violation_preserved(self):
        sl = make_slice()
        sl.bathymetry = np.full(len(sl.ranges), 510.0)  # 10 m beyond SSP floor
        args = sl.prepare_for_pyram()
        assert float(args["rbzb"][:, 1].max()) == 510.0


class TestSeabedProfilesFollowTheSlice:
    """Requirement: Seabed properties follow the slice"""

    @staticmethod
    def _interface_speed(sl, i=0):
        return float(np.interp(sl.bathymetry[i], sl.depths, sl.sound_speeds[i]) * sl.ssr[i])

    def test_uniform_class_without_gradient_gives_one_constant_profile(self):
        sl = make_slice()
        sl.sound_speeds = sl.sound_speeds + np.linspace(0.0, 20.0, len(sl.depths))[None, :]
        args = sl.prepare_for_pyram()
        assert args["rp_sb"].shape == (1,) and float(args["rp_sb"][0]) == 0.0
        assert float(args["z_sb"][0]) == 0.0
        assert float(args["z_sb"][-1]) == float(sl.depths[-1])  # PE grid bottom unchanged
        np.testing.assert_allclose(args["cb"], self._interface_speed(sl))
        np.testing.assert_allclose(args["rhob"], sl.density[0])
        np.testing.assert_allclose(args["attn"], sl.attenuation[0])

    def test_interface_speed_uses_water_speed_at_the_local_seabed(self):
        sl = make_slice()
        sl.sound_speeds = sl.sound_speeds + np.linspace(0.0, 20.0, len(sl.depths))[None, :]
        sl.bathymetry = np.full(len(sl.ranges), 250.0)  # seabed above the deepest water point
        args = sl.prepare_for_pyram()
        expected = np.interp(250.0, sl.depths, sl.sound_speeds[0]) * sl.ssr[0]
        np.testing.assert_allclose(args["cb"], expected)
        assert not np.allclose(args["cb"], sl.sound_speeds[0, -1] * sl.ssr[0])

    def test_class_change_emits_a_profile_at_its_range(self):
        sl = make_slice()
        n = len(sl.ranges)
        sl.density = sl.density.copy()
        sl.ssr = sl.ssr.copy()
        sl.attenuation = sl.attenuation.copy()
        sl.density[n // 2 :] = 1.9
        sl.ssr[n // 2 :] = 1.2
        sl.attenuation[n // 2 :] = 0.8
        args = sl.prepare_for_pyram()
        assert args["rp_sb"].shape == (2,)
        assert float(args["rp_sb"][1]) == float(sl.ranges[n // 2])
        np.testing.assert_allclose(args["rhob"][:, 1], 1.9)
        np.testing.assert_allclose(args["attn"][:, 1], 0.8)
        np.testing.assert_allclose(args["cb"][:, 1], 1500.0 * 1.2)
        np.testing.assert_allclose(args["cb"][:, 0], 1500.0 * 0.98)
        assert args["cb"].shape == (len(args["z_sb"]), 2)

    def test_gradient_rises_from_the_seabed_and_saturates(self):
        sl = make_slice()
        sl.bathymetry = np.full(len(sl.ranges), 300.0)
        sl.sediment_gradient_s = 1.3
        sl.sediment_gradient_layer_m = 150.0
        args = sl.prepare_for_pyram()
        z_abs = args["z_sb"] + sl.depths[-1]
        c0 = self._interface_speed(sl)
        np.testing.assert_allclose(args["cb"][:, 0], c0 + 1.3 * np.clip(z_abs - 300.0, 0.0, 150.0))
        assert float(args["z_sb"][-1]) == float(sl.depths[-1])
        assert np.all(np.diff(args["z_sb"]) > 0)
        # knots sit at the seabed and at the bottom of the gradient layer
        assert np.any(np.isclose(z_abs, 300.0)) and np.any(np.isclose(z_abs, 450.0))

    def test_gradient_emits_profiles_as_the_seabed_deepens(self):
        sl = make_slice()
        sl.bathymetry = np.linspace(300.0, 500.0, len(sl.ranges))
        args0 = sl.prepare_for_pyram()
        assert args0["rp_sb"].shape == (1,)  # no gradient: one profile
        sl.sediment_gradient_s = 1.3
        args = sl.prepare_for_pyram()
        assert args["rp_sb"].shape[0] > 1
        assert float(args["rp_sb"][0]) == 0.0

    def test_gradient_changes_the_pe_field(self):
        pytest.importorskip("pyram")
        from pyram.PyRAM import PyRAM

        sl = make_slice()
        sl.bathymetry = np.full(len(sl.ranges), 300.0)
        base = sl.prepare_for_pyram()
        sl.sediment_gradient_s = 1.3
        grad = sl.prepare_for_pyram()

        def run(args):
            m = PyRAM(
                freq=100.0,
                zs=50.0,
                zr=30.0,
                dr=30.0,
                dz=1.875,
                rmax=float(sl.total_range),
                **{
                    k: args[k]
                    for k in ("z_ss", "rp_ss", "cw", "z_sb", "rp_sb", "cb", "rhob", "attn", "rbzb")
                },
            )
            return m.run()["TL Line"]

        d = np.abs(run(base) - run(grad))
        assert float(np.nanmax(d)) > 0.1


class TestMedianModeSolvesRangeIndependentMedium:
    """Requirement: Cached-field reuse and invalidation (range-independent medium)"""

    class RecordingInner(SphericalSpreading):
        def __init__(self) -> None:
            super().__init__()
            self.last_slice = None

        def run(self, ocean_slice, *args, **kwargs):
            self.last_slice = ocean_slice
            return super().run(ocean_slice, *args, **kwargs)

    def test_precompute_slice_is_flat_and_uniform(self):
        from marlin.acoustics.cached import CachedPropagation
        from marlin.config.loader import load_config
        from marlin.ocean.factory import create_ocean

        cfg = load_config(
            {
                "ocean": {
                    "type": "idealised",
                    "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 500.0},
                    "sound_speed": {"type": "constant", "value": 1500.0},
                    "bathymetry": {
                        "type": "seamount",
                        "depth_m": 480.0,
                        "seamount": {"height_m": 200.0, "sigma_m": 2000.0},
                    },
                }
            }
        )
        ocean = create_ocean(cfg.ocean)
        raw = ocean.get_slice((1000.0, 5000.0), (9000.0, 5000.0), resolution=100.0)
        # the seamount makes the raw slice range-dependent
        assert float(np.ptp(raw.bathymetry)) > 50.0

        inner = self.RecordingInner()
        cached = CachedPropagation(inner, ocean, slice_resolution_m=100.0)
        cached.precompute(100.0, (1000.0, 5000.0), 250.0, 100.0)
        sl = inner.last_slice
        assert sl is not None
        median_depth = min(float(np.median(ocean._bathy_2d)), float(sl.depths[-1]))
        np.testing.assert_allclose(sl.bathymetry, median_depth)
        assert np.all(sl.sound_speeds == sl.sound_speeds[0])
        assert float(np.ptp(sl.ssr)) == 0.0 and float(np.ptp(sl.density)) == 0.0


class TestCachedFieldBands:
    """The lookup covers the water column PyRAM leaves outside its grid rows."""

    def _field(self):
        from marlin.acoustics.cached import _Field
        from marlin.acoustics.result import PLResult

        ranges = np.array([100.0, 200.0, 300.0])
        depths = np.array([10.0, 20.0, 30.0])  # rows start one step below the surface
        grid = np.tile(np.array([[60.0, 70.0, 80.0]]), (3, 1))  # PL varies with depth only
        return _Field(
            PLResult(
                pl_grid=grid,
                pl_at_receiver=0.0,
                ranges=ranges,
                depths=depths,
                frequency=10.0,
                source_depth=10.0,
                receiver_depth=10.0,
            )
        )

    def test_surface_band_adds_the_linear_amplitude_loss(self):
        f = self._field()
        assert f.lookup(150.0, 5.0) == pytest.approx(60.0 + 20.0 * np.log10(10.0 / 5.0))
        assert f.lookup(150.0, 10.0) == pytest.approx(60.0)

    def test_seabed_band_uses_the_last_row(self):
        f = self._field()
        assert f.lookup(150.0, 35.0) == pytest.approx(80.0)  # within one step below the last row
        assert f.lookup(150.0, 41.0) == pytest.approx(f.fill)  # beyond it: outside the field

    def test_range_outside_still_fills(self):
        f = self._field()
        assert f.lookup(50.0, 15.0) == pytest.approx(f.fill)
