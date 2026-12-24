"""Physics checks against closed forms and published values."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import search_scenario
from marlin.acoustics.absorption import thorp_db_per_km
from marlin.acoustics.detection import DETECTORS
from marlin.acoustics.noise import NOISE
from marlin.atmosphere.wind import WINDS
from marlin.comms.network import AcousticNetwork
from marlin.config import build_world, load_scenario
from marlin.ocean.currents import CURRENTS
from marlin.ocean.idealised import IdealisedOcean, munk_profile
from marlin.propagation import PerPathPropagation, RangeIndependentPropagation, SphericalSpreading
from marlin.propagation.base import Field


def test_munk_profile_has_its_minimum_on_the_axis() -> None:
    depths = np.arange(0.0, 5000.0, 10.0)
    profile = munk_profile(depths)
    assert depths[np.argmin(profile)] == 1300.0
    assert profile.min() == pytest.approx(1500.0)


def test_spherical_spreading_is_20_log_r() -> None:
    model = SphericalSpreading()
    assert model.point_loss(1000.0, 0.0, 0.0, 100.0) == pytest.approx(60.0)
    assert model.point_loss(0.0, 10.0, 10.0, 100.0) == 0.0
    many = model.point_loss_many(np.array([1000.0, 3000.0]), np.array([0.0, 400.0]), 0.0, 100.0)
    assert many[0] == pytest.approx(60.0)
    assert many[1] == pytest.approx(20 * np.log10(np.hypot(3000.0, 400.0)))


def test_thorp_absorption_matches_published_values() -> None:
    # Urick (1983), Fig. 5.5: about 0.06 dB/km at 1 kHz and 1 dB/km at 10 kHz.
    assert thorp_db_per_km(1_000.0) == pytest.approx(0.07, abs=0.02)
    assert thorp_db_per_km(10_000.0) == pytest.approx(1.1, abs=0.15)


def test_field_reader_bands() -> None:
    field = Field(
        ranges=np.array([0.0, 100.0]),
        depths=np.array([10.0, 20.0, 30.0]),
        loss_db=np.array([[50.0, 60.0, 70.0], [50.0, 60.0, 70.0]]),
        frequency_hz=100.0,
        source_depth_m=10.0,
        model="test",
    )
    assert field.loss_at(50.0, 15.0) == pytest.approx(55.0)
    # Above the first row: amplitude falls linearly to the surface.
    assert field.loss_at(50.0, 5.0) == pytest.approx(50.0 + 20 * np.log10(2.0))
    # One step below the last row reads the last row; beyond that, the fill.
    assert field.loss_at(50.0, 35.0) == pytest.approx(70.0)
    assert field.loss_at(50.0, 45.0) == 70.0
    assert field.loss_at(500.0, 15.0) == 70.0


def test_range_independent_service_solves_once_for_all_bearings() -> None:
    ocean = IdealisedOcean(x_km=10, y_km=10, z_m=500)

    class Counting(SphericalSpreading):
        def point_loss(self, *args: float) -> None:  # type: ignore[override]
            return None

    service = RangeIndependentPropagation(Counting(), ocean, spacing_m=50.0)
    a = service.loss_db([1000, 1000, 50], [4000, 1000, 100], 100.0)
    b = service.loss_db([8000, 8000, 50], [8000, 5000, 100], 100.0)
    assert service.solves == 1
    assert a == pytest.approx(b, abs=1e-9)
    assert a == pytest.approx(20 * np.log10(np.hypot(3000, 50)), abs=0.05)
    per_path = PerPathPropagation(Counting(), ocean, spacing_m=50.0)
    assert per_path.loss_db([1000, 1000, 50], [4000, 1000, 100], 100.0) == pytest.approx(
        a, abs=0.05
    )
    assert per_path.solves == 1


def test_sloping_seabed_and_section() -> None:
    ocean = IdealisedOcean(
        x_km=10,
        y_km=10,
        z_m=1000,
        bathymetry={"type": "slope", "depth_m": 500.0, "slope_deg": 2.0, "direction_deg": 0.0},
    )
    section = ocean.section([0.0, 5000.0], [10_000.0, 5000.0], spacing_m=100.0)
    assert section.water_depth[0] < section.water_depth[-1]
    assert np.ptp(section.water_depth) == pytest.approx(10_000 * np.tan(np.deg2rad(2.0)), rel=1e-6)
    assert not section.range_independent()
    assert ocean.range_independent_section(5000.0, 100.0).range_independent()


def test_energy_detector_false_alarm_rate_and_monotonicity() -> None:
    detector = DETECTORS.create({"type": "energy", "false_alarm_probability": 1e-3})
    assert detector.probability(-60.0) == pytest.approx(1e-3, rel=1e-3)
    values = [detector.probability(s) for s in np.linspace(-20, 20, 41)]
    assert np.all(np.diff(values) >= 0) and values[-1] == pytest.approx(1.0)


def test_wind_shear_profiles() -> None:
    power = WINDS.create({"type": "power_law", "speed_10m_m_s": 10.0, "alpha": 0.11})
    assert np.linalg.norm(power.velocity([0, 0, -10.0])) == pytest.approx(10.0)
    assert np.linalg.norm(power.velocity([0, 0, -100.0])) == pytest.approx(10.0 * 10**0.11)
    assert power.speed_10m([0, 0, 500.0]) == pytest.approx(10.0)
    log = WINDS.create({"type": "log_law", "speed_10m_m_s": 10.0})
    assert np.linalg.norm(log.velocity([0, 0, -10.0])) == pytest.approx(10.0)
    assert np.linalg.norm(log.velocity([0, 0, -100.0])) > 10.0


def test_sheared_current_decays_with_depth() -> None:
    current = CURRENTS.create({"type": "sheared", "east_m_s": 1.0, "scale_depth_m": 100.0})
    assert current.velocity([0, 0, 0])[0] == pytest.approx(1.0)
    assert current.velocity([0, 0, 100.0])[0] == pytest.approx(np.exp(-1.0))


def test_wenz_noise_follows_the_wind_and_sums_power() -> None:
    world = build_world(load_scenario(search_scenario()))
    rng = np.random.default_rng(0)
    wenz = NOISE.create({"type": "wenz", "shipping": 0.5})
    calm = wenz.level_db(1000.0, [0, 0, 100], world, rng)
    world.wind = WINDS.create({"type": "power_law", "speed_10m_m_s": 15.0})
    windy = wenz.level_db(1000.0, [0, 0, 100], world, rng)
    assert windy - calm > 15.0
    # Wind noise at 1 kHz in 15 m/s wind: 50 + 7.5 sqrt(15) - 40 log10(1.4) = 73.2 dB.
    assert windy == pytest.approx(73.3, abs=0.3)
    doubled = NOISE.create({"type": "sum", "parts": [{"type": "constant", "level_db": 60.0}] * 2})
    assert doubled.level_db(1000.0, [0, 0, 0], world, rng) == pytest.approx(63.01, abs=0.01)


def test_noise_from_layers_interpolates_in_log_frequency() -> None:
    scenario = search_scenario(
        layers={
            "n100": {"type": "constant", "value": 80.0},
            "n10k": {"type": "constant", "value": 40.0},
        },
        noise={"type": "layers", "bands": {"100": "n100", "10000": "n10k"}},
    )
    world = build_world(load_scenario(scenario))
    rng = np.random.default_rng(0)
    assert world.noise.level_db(1000.0, [0, 0, 0], world, rng) == pytest.approx(60.0)
    assert world.noise.level_db(50.0, [0, 0, 0], world, rng) == pytest.approx(80.0)


def test_packet_success_falls_with_snr_and_length() -> None:
    success = AcousticNetwork.packet_success
    assert success(10.0, 4000.0, 200.0, 256) > 0.999
    assert success(-20.0, 4000.0, 200.0, 256) < 1e-6
    assert success(-3.0, 4000.0, 200.0, 2048) < success(-3.0, 4000.0, 200.0, 64)
