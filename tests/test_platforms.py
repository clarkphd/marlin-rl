"""Vehicle dynamics, navigation error and placement."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import search_scenario
from marlin.config import build_world, load_scenario
from marlin.platforms.state import Command


def _world(vehicle: dict, **overrides: object):  # type: ignore[no-untyped-def]
    scenario = search_scenario(time_step_s=60.0, **overrides)
    scenario["platforms"][1].update(vehicle)
    world = build_world(load_scenario(scenario))
    world.reset(seed=3)
    return world, world.platforms["vehicle"]


def test_kinematic_vehicle_turns_at_a_bounded_rate() -> None:
    world, vehicle = _world({"dynamics": {"type": "kinematic", "max_turn_rate_deg_s": 1.0}})
    vehicle.dynamics.advance(vehicle.state, Command(heading_rad=np.pi / 2), 30.0, world)
    assert vehicle.state.heading_rad == pytest.approx(np.deg2rad(30.0))
    vehicle.dynamics.advance(vehicle.state, Command(heading_rad=np.pi / 2), 120.0, world)
    assert vehicle.state.heading_rad == pytest.approx(np.pi / 2)


def test_kinematic_vehicle_reaches_and_holds_a_commanded_depth() -> None:
    world, vehicle = _world({"dynamics": {"type": "kinematic", "substep_s": 1.0}})
    for _ in range(40):
        vehicle.dynamics.advance(vehicle.state, Command(depth_m=300.0), 60.0, world)
    assert vehicle.state.position[2] == pytest.approx(300.0, abs=2.0)
    assert abs(vehicle.state.pitch_rad) < np.deg2rad(1.0)


def test_vehicle_cannot_leave_the_water_column() -> None:
    world, vehicle = _world({"dynamics": {"type": "ideal", "speed_m_s": 50.0}})
    vehicle.dynamics.advance(vehicle.state, Command(pitch_rad=np.pi / 2), 600.0, world)
    assert vehicle.state.position[2] == 3900.0
    vehicle.dynamics.advance(vehicle.state, Command(pitch_rad=-np.pi / 2), 600.0, world)
    assert vehicle.state.position[2] == 0.0


def test_current_carries_a_vehicle_and_dead_reckoning_misses_it() -> None:
    ocean = dict(search_scenario()["ocean"], current={"type": "uniform", "north_m_s": 0.5})
    world, vehicle = _world(
        {
            "dynamics": {"type": "ideal", "speed_m_s": 1.0},
            "navigator": {
                "type": "dead_reckoning",
                "heading_bias_std_deg": 0.0,
                "heading_walk_deg_per_sqrt_h": 0.0,
                "speed_scale_std": 0.0,
                "speed_noise_m_s": 0.0,
                "depth_noise_m": 0.0,
            },
        },
        ocean=ocean,
    )
    start = vehicle.state.position.copy()
    for _ in range(10):
        world.step({"vehicle": 0})  # heading east, level
    moved = vehicle.state.position - start
    assert moved[0] == pytest.approx(600.0)
    assert moved[1] == pytest.approx(300.0)
    # The navigator saw only motion through the water: it is 300 m wrong, to the south.
    assert vehicle.navigator.position[1] - vehicle.state.position[1] == pytest.approx(-300.0)
    assert vehicle.navigator.error_m(vehicle.state) == pytest.approx(300.0)
    assert vehicle.navigator.uncertainty_m == pytest.approx(300.0, rel=0.7)


def test_bottom_lock_removes_the_drift_error_and_gps_resets_it() -> None:
    ocean = dict(
        search_scenario()["ocean"],
        current={"type": "uniform", "north_m_s": 0.5},
        bathymetry={"type": "flat", "depth_m": 150.0},
    )
    quiet = {
        "heading_bias_std_deg": 0.0,
        "heading_walk_deg_per_sqrt_h": 0.0,
        "speed_scale_std": 0.0,
        "speed_noise_m_s": 0.0,
        "depth_noise_m": 0.0,
    }
    world, vehicle = _world(
        {
            "dynamics": {"type": "ideal"},
            "navigator": {"type": "dead_reckoning", "bottom_lock_range_m": 200.0, **quiet},
        },
        ocean=ocean,
    )
    for _ in range(10):
        world.step({"vehicle": 0})
    assert vehicle.navigator.error_m(vehicle.state) == pytest.approx(0.0, abs=1e-6)

    world, vehicle = _world(
        {
            "dynamics": {"type": "ideal"},
            "navigator": {"type": "dead_reckoning", "gps_sigma_m": 3.0, **quiet},
        },
        ocean=ocean,
    )
    for _ in range(10):
        world.step({"vehicle": 0})
    assert vehicle.navigator.error_m(vehicle.state) > 250.0
    climb = 16 * 7 - 1  # last heading, steepest climb: see HeadingDiveActions ordering
    for _ in range(30):
        world.step({"vehicle": climb})
    assert vehicle.state.position[2] == 0.0
    assert vehicle.navigator.error_m(vehicle.state) < 15.0


def test_compass_bias_grows_position_error_with_distance() -> None:
    world, vehicle = _world(
        {
            "dynamics": {"type": "ideal"},
            "navigator": {
                "type": "dead_reckoning",
                "heading_bias_std_deg": 2.0,
                "heading_walk_deg_per_sqrt_h": 0.0,
                "speed_scale_std": 0.0,
                "speed_noise_m_s": 0.0,
            },
        },
    )
    errors = []
    for _ in range(50):
        world.step({"vehicle": 0})
        errors.append(vehicle.navigator.error_m(vehicle.state))
    assert errors[-1] > errors[10] > 0.0
    assert errors[-1] / errors[9] == pytest.approx(5.0, rel=0.05)


def test_glider_saws_between_its_depth_limits() -> None:
    world, glider = _world(
        {
            "dynamics": {"type": "glider", "min_depth_m": 10.0, "max_depth_m": 200.0},
            "actions": {"type": "heading", "n_headings": 8},
        },
    )
    depths = []
    for _ in range(120):
        world.step({"vehicle": 0})
        depths.append(glider.state.position[2])
    assert max(depths) == pytest.approx(200.0, abs=2.0)
    assert min(depths) == pytest.approx(10.0, abs=2.0)


def test_surface_drifter_feels_wind_and_aircraft_feels_shear() -> None:
    scenario = search_scenario(
        time_step_s=100.0, wind={"type": "power_law", "speed_10m_m_s": 10.0, "direction_deg": 0.0}
    )
    scenario["platforms"] += [
        {
            "id": "buoy",
            "placement": {"type": "fixed", "position_m": [10000, 10000, 0]},
            "dynamics": {"type": "drifter", "leeway": 0.03},
        },
        {
            "id": "plane",
            "placement": {"type": "fixed", "position_m": [10000, 10000, -500]},
            "dynamics": {"type": "ideal", "speed_m_s": 0.0, "medium": "air"},
        },
    ]
    world = build_world(load_scenario(scenario))
    world.reset(seed=0)
    world.step({})
    assert world.platforms["buoy"].state.position[0] - 10000 == pytest.approx(0.03 * 10.0 * 100.0)
    assert world.platforms["plane"].state.position[0] - 10000 == pytest.approx(
        10.0 * 50**0.11 * 100.0
    )


def test_random_placement_respects_separation_and_depth_rule() -> None:
    scenario = search_scenario()
    scenario["ocean"]["bathymetry"] = {"type": "flat", "depth_m": 120.0}
    scenario["platforms"][0]["placement"] = {
        "type": "random",
        "depth_m": 500.0,
        "shallow_fraction": 0.5,
    }
    scenario["platforms"][1]["placement"] = {
        "type": "random",
        "depth_m": 100.0,
        "shallow_fraction": 0.25,
        "min_separation_m": {"source": 9000.0},
    }
    world = build_world(load_scenario(scenario))
    for seed in range(20):
        world.reset(seed=seed)
        source = world.platforms["source"].state.position
        vehicle = world.platforms["vehicle"].state.position
        assert source[2] == pytest.approx(60.0) and vehicle[2] == pytest.approx(30.0)
        assert np.hypot(*(source[:2] - vehicle[:2])) >= 9000.0
