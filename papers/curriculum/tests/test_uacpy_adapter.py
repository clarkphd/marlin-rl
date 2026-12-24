"""Tests for the uacpy external-solver adapter (mocked uacpy).

These tests pin MARLIN's side of the adapter contract — how an
OceanSlice is mapped onto uacpy Environment/Source/Receiver objects and
how a returned Field is mapped back to a PLResult — using a structural
mock of uacpy's documented API (Environment, Source, Receiver,
BoundaryProperties, model classes returning Field-like results).
"""

from __future__ import annotations

import dataclasses
import sys
import types
from typing import Any

import numpy as np
import pytest

from marlin.acoustics.adapters import UacpyPropagation
from marlin.ocean.base import OceanSlice

# ── slice fixture ─────────────────────────────────────────────────────


def make_slice(
    n_r: int = 21,
    n_z: int = 11,
    flat: bool = True,
    isovelocity: bool = True,
) -> OceanSlice:
    ranges = np.linspace(0.0, 10_000.0, n_r)
    depths = np.linspace(0.0, 500.0, n_z)
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")
    ss = np.full((n_r, n_z), 1500.0)
    if not isovelocity:
        ss = ss + 0.05 * zz
    bathy = np.full(n_r, 500.0)
    if not flat:
        bathy = bathy - 100.0 * np.linspace(0.0, 1.0, n_r)
    return OceanSlice(
        sound_speeds=ss,
        ranges=ranges,
        depths=depths,
        bathymetry=bathy,
        density=np.full(n_r, 1.5),
        ssr=np.full(n_r, 0.98),
        attenuation=np.full(n_r, 0.5),
        source_depth=50.0,
        receiver_depth=100.0,
        total_range=10_000.0,
        rr_mesh=rr,
        zz_mesh=zz,
    )


# ── uacpy structural mock ─────────────────────────────────────────────


@dataclasses.dataclass
class FakeField:
    data: np.ndarray
    coords: dict[str, np.ndarray]


class Recorder:
    """Collects the constructor arguments the adapter passes to uacpy."""

    def __init__(self) -> None:
        self.calls: dict[str, Any] = {}


def install_fake_uacpy(
    monkeypatch,
    recorder: Recorder,
    field_factory=None,
):
    mod = types.ModuleType("uacpy")

    class BoundaryProperties:
        def __init__(self, **kwargs):
            recorder.calls["bottom"] = kwargs

    class Environment:
        def __init__(self, **kwargs):
            recorder.calls["environment"] = kwargs

    class Source:
        def __init__(self, **kwargs):
            recorder.calls["source"] = kwargs

    class Receiver:
        def __init__(self, **kwargs):
            recorder.calls["receiver"] = kwargs

    class RAM:
        def __init__(self, **kwargs):
            recorder.calls["model_kwargs"] = kwargs

        def run(self, env, source, receiver):
            recorder.calls["run"] = (env, source, receiver)
            if field_factory is not None:
                return field_factory()
            depths = recorder.calls["receiver"]["depth"]
            ranges = recorder.calls["receiver"]["range"]
            # uacpy convention: (depth, range), real data = PL in dB
            data = np.tile(
                20.0 * np.log10(np.maximum(ranges, 1.0)), (len(depths), 1)
            )
            return FakeField(
                data=data, coords={"depth": depths, "range": ranges}
            )

    mod.BoundaryProperties = BoundaryProperties
    mod.Environment = Environment
    mod.Source = Source
    mod.Receiver = Receiver
    mod.RAM = RAM
    mod.Bellhop = RAM  # same protocol for these tests
    monkeypatch.setitem(sys.modules, "uacpy", mod)
    return mod


class TestAdapterMapping:
    def test_environment_source_receiver_mapping(self, monkeypatch):
        rec = Recorder()
        install_fake_uacpy(monkeypatch, rec)
        sl = make_slice(flat=True, isovelocity=True)

        prop = UacpyPropagation(backend="ram", backend_kwargs={"np_pade": 6})
        result = prop.run(sl, frequency=100.0, source_depth=50.0, receiver_depth=100.0)

        env_kwargs = rec.calls["environment"]
        # flat bathymetry collapses to a scalar; isovelocity SSP to a scalar
        assert env_kwargs["bathymetry"] == pytest.approx(500.0)
        assert env_kwargs["ssp"] == pytest.approx(1500.0)

        bottom = rec.calls["bottom"]
        assert bottom["acoustic_type"] == "half-space"
        assert bottom["density"] == pytest.approx(1.5)
        assert bottom["attenuation"] == pytest.approx(0.5)
        assert bottom["sound_speed"] == pytest.approx(1500.0 * 0.98)

        assert rec.calls["source"] == {"depth": 50.0, "frequency": 100.0}
        np.testing.assert_allclose(rec.calls["receiver"]["depth"], sl.depths)
        np.testing.assert_allclose(rec.calls["receiver"]["range"], sl.ranges)
        assert rec.calls["model_kwargs"] == {"np_pade": 6}

        # PL grid mapped back to MARLIN's (Nr, Nz) convention
        assert result.pl_grid.shape == (len(sl.ranges), len(sl.depths))
        assert result.model_name == "uacpy:ram"
        # receiver at full range: PL = 20 log10(10 km) = 80 dB
        assert result.pl_at_receiver == pytest.approx(80.0)

    def test_range_dependent_bathymetry_passed_as_pairs(self, monkeypatch):
        rec = Recorder()
        install_fake_uacpy(monkeypatch, rec)
        sl = make_slice(flat=False)

        UacpyPropagation(backend="ram").run(sl, 100.0, 50.0, 100.0)
        bathy = rec.calls["environment"]["bathymetry"]
        assert bathy.shape == (len(sl.ranges), 2)
        np.testing.assert_allclose(bathy[:, 0], sl.ranges)
        np.testing.assert_allclose(bathy[:, 1], sl.bathymetry)

    def test_depth_dependent_ssp_passed_as_pairs(self, monkeypatch):
        rec = Recorder()
        install_fake_uacpy(monkeypatch, rec)
        sl = make_slice(isovelocity=False)

        UacpyPropagation(backend="ram").run(sl, 100.0, 50.0, 100.0)
        ssp = rec.calls["environment"]["ssp"]
        assert ssp.shape == (len(sl.depths), 2)
        np.testing.assert_allclose(ssp[:, 0], sl.depths)
        np.testing.assert_allclose(ssp[:, 1], sl.sound_speeds[0, :])

    def test_complex_pressure_converted_to_pl(self, monkeypatch):
        rec = Recorder()
        sl = make_slice()

        def complex_field():
            depths = sl.depths
            ranges = sl.ranges
            # |p| = 0.01 → PL = 40 dB everywhere
            data = np.full((len(depths), len(ranges)), 0.01 + 0j)
            return FakeField(data=data, coords={"depth": depths, "range": ranges})

        install_fake_uacpy(monkeypatch, rec, field_factory=complex_field)
        result = UacpyPropagation(backend="ram").run(sl, 100.0, 50.0, 100.0)
        np.testing.assert_allclose(result.pl_grid, 40.0)

    def test_pre_transposed_field_accepted(self, monkeypatch):
        rec = Recorder()
        sl = make_slice(n_r=21, n_z=11)

        def transposed_field():
            data = np.zeros((len(sl.ranges), len(sl.depths)))  # already (Nr, Nz)
            return FakeField(
                data=data, coords={"depth": sl.depths, "range": sl.ranges}
            )

        install_fake_uacpy(monkeypatch, rec, field_factory=transposed_field)
        result = UacpyPropagation(backend="ram").run(sl, 100.0, 50.0, 100.0)
        assert result.pl_grid.shape == (21, 11)

    def test_wrong_field_shape_raises(self, monkeypatch):
        rec = Recorder()
        sl = make_slice()

        def bad_field():
            return FakeField(
                data=np.zeros((3, 4)),
                coords={"depth": sl.depths, "range": sl.ranges},
            )

        install_fake_uacpy(monkeypatch, rec, field_factory=bad_field)
        with pytest.raises(ValueError, match="field shape"):
            UacpyPropagation(backend="ram").run(sl, 100.0, 50.0, 100.0)


class TestAdapterGuards:
    def test_unknown_backend_rejected_eagerly(self):
        with pytest.raises(ValueError, match="Unknown uacpy backend"):
            UacpyPropagation(backend="warpdrive")

    def test_missing_uacpy_raises_actionable_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "uacpy", None)
        with pytest.raises(ImportError, match="uacpy"):
            UacpyPropagation(backend="ram").run(make_slice(), 100.0, 50.0, 100.0)

    def test_registered_in_propagation_registry(self):
        from marlin.config.schema import PropagationConfig
        from marlin.registry import PROPAGATION_MODELS

        builder = PROPAGATION_MODELS.get("uacpy")
        prop = builder(
            PropagationConfig(model="uacpy", params={"backend": "bellhop"})
        )
        assert isinstance(prop, UacpyPropagation)
        assert prop.backend == "bellhop"
