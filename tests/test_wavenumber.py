"""The exact range-independent field, and the modem link built on it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from marlin.ocean.base import Section
from marlin.ocean.idealised import munk_profile
from marlin.propagation.band import BandField
from marlin.propagation.wavenumber import pair_intensity

pytest.importorskip("numba")


def section(
    water_m: float, length_m: float, speed: Any = 1500.0, density: float = 1.0, ratio: float = 1.0
) -> Section:
    depths = np.arange(0.0, water_m + 1.0, 10.0)
    ranges = np.linspace(0.0, length_m, 5)
    one = np.ones(ranges.size)
    profile = np.broadcast_to(speed, depths.shape) if np.ndim(speed) == 0 else speed
    return Section(
        ranges=ranges,
        depths=depths,
        sound_speed=np.tile(profile, (ranges.size, 1)).astype(float),
        water_depth=water_m * one,
        density=density * one,
        speed_ratio=ratio * one,
        attenuation=0.1 * one if density > 1.0 else 0.0 * one,
    )


def test_a_source_under_a_free_surface_gives_the_exact_two_path_field() -> None:
    """With no seabed contrast the answer is closed form: the source and its surface image."""
    r = np.arange(1000.0, 10_000.0, 50.0)
    depths = np.array([100.0, 200.0])
    got = -10 * np.log10(pair_intensity(section(2000.0, 10_000.0), 100.0, depths, r, 40, 60, 6))
    k = 2 * np.pi * 100.0 / 1500.0
    direct, image = np.hypot(r, 100.0), np.hypot(r, 300.0)
    field = np.exp(1j * k * direct) / direct - np.exp(1j * k * image) / image
    exact = -20 * np.log10(np.abs(field))
    assert np.median(np.abs(got[1] - exact)) < 0.15  # pair (0, 1): 100 m to 200 m


@pytest.mark.pe
def test_the_parabolic_equation_and_the_exact_field_agree() -> None:
    """Two solvers with no code in common, over a lossy seabed under a Munk profile."""
    pytest.importorskip("pyram")
    from marlin.propagation.ram import RAM

    depths = np.arange(0.0, 2001.0, 10.0)
    ocean = section(2000.0, 40_000.0, munk_profile(depths), density=1.5, ratio=1.05)
    field = RAM().solve(ocean, 75.0, 300.0)
    at = field.ranges > 3000.0
    exact = pair_intensity(ocean, 75.0, np.array([200.0, 300.0]), field.ranges[at], 40)[1]
    other = field.loss_many(field.ranges[at], 200.0)

    def smooth(power: Any) -> Any:
        return 10 * np.log10(np.convolve(power, np.ones(41) / 41, "valid"))

    gap = smooth(exact) - smooth(10 ** (-other / 10))
    assert abs(gap.mean()) < 0.5 and np.sqrt(np.mean(gap**2)) < 1.0


@pytest.fixture
def band(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BandField:
    monkeypatch.setenv("MARLIN_CACHE", str(tmp_path))
    model = BandField(bandwidth_hz=20.0, frequencies=3, deepest_m=400.0)
    depths = np.arange(0.0, 2001.0, 10.0)
    model._section = section(2000.0, 30_000.0, munk_profile(depths), density=1.145, ratio=0.98)
    return model


def test_link_table_is_reciprocal_and_silent_at_the_surface(band: BandField) -> None:
    there = band.point_loss(12_000.0, 60.0, 310.0, 150.0)
    assert band.point_loss(12_000.0, 310.0, 60.0, 150.0) == pytest.approx(there, abs=1e-4)
    # Pressure falls to zero at the surface: 20 dB for each tenfold approach.
    half = band.point_loss(12_000.0, 0.1, 310.0, 150.0)
    assert band.point_loss(12_000.0, 0.01, 310.0, 150.0) == pytest.approx(half + 20.0, abs=1e-3)
    assert band.point_loss(40.0, 50.0, 80.0, 150.0) == pytest.approx(20 * np.log10(50.0))


def test_link_table_is_kept_between_runs(band: BandField, tmp_path: Path) -> None:
    rows, loss = band.table(150.0)
    assert len(list(tmp_path.glob("band_*.npy"))) == 1
    again = BandField(bandwidth_hz=20.0, frequencies=3, deepest_m=400.0)
    again._section = band._section
    np.testing.assert_array_equal(again.table(150.0)[1], loss)
    other = BandField(bandwidth_hz=30.0, frequencies=3, deepest_m=400.0)
    other._section = band._section
    other.table(150.0)  # a different band is a different table
    assert len(list(tmp_path.glob("band_*.npy"))) == 2 and loss.shape[:2] == (rows.size, rows.size)


def test_both_environments_read_the_same_link_from_the_band_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Link budgets of the world and the batched environment through one refracting ocean."""
    import json

    from conftest import SCENARIOS
    from marlin.batched import BatchedLocalisation
    from marlin.comms.network import AcousticNetwork
    from marlin.localisation.base import REPORT_BITS

    monkeypatch.setenv("MARLIN_CACHE", str(tmp_path))
    spec = json.loads((SCENARIOS / "two_auv_localisation.json").read_text())
    band = {"type": "band_field", "bandwidth_hz": 20.0, "frequencies": 2, "deepest_m": 300.0}
    spec["network"] = {"type": "acoustic", "model": band, "absorption": "thorp"}
    starts = {"source": [9e3, 9e3, 100], "auv_1": [4e3, 5e3, 60], "auv_2": [12e3, 3e3, 140]}
    for platform in spec["platforms"]:
        platform["placement"] = {"type": "fixed", "position_m": starts[platform["id"]]}
        if platform["id"] != "source":
            platform["modem"] = {
                "frequency_hz": 150.0,
                "bandwidth_hz": 20.0,
                "bit_rate_bps": 10.0,
                "source_level_db": 163.0,
            }
    env = BatchedLocalisation(spec, n=2, seed=0)
    world = env._world
    world.reset(0)
    network = world.network
    assert isinstance(network, AcousticNetwork)
    snr = network.link_snr_db(world, "auv_1", "auv_2")
    env._send()
    expected = network.packet_success(snr, 20.0, 10.0, REPORT_BITS)
    assert env.link_success[0, 1, 0] == pytest.approx(expected, abs=1e-6)
    spherical = 163.0 - 20 * np.log10(np.hypot(8e3, 2e3)) - env._link_noise[0]
    assert abs(snr - spherical) > 1.0  # and it is not the free-space link
