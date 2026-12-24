"""Conformance tests for openspec/specs/entities/spec.md."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.entities.movement import Discrete2D, Discrete3D
from marlin.entities.platform import Platform
from marlin.entities.sensor import SigmoidSensor, ThresholdSensor
from marlin.entities.source import Source


class TestPlatformKinematics:
    """Requirement: Platform kinematics"""

    def test_one_step_moves_exactly_velocity_dt(self):
        p = Platform([0.0, 0.0, 100.0], velocity_ms=2.0, movement=Discrete2D(16))
        p.take_step(0, dt=500.0)  # action 0 = zero rotation
        np.testing.assert_allclose(p.position[:2], [1000.0, 0.0], atol=1e-9)
        assert np.linalg.norm(p.orientation[:2]) == pytest.approx(1.0, abs=1e-9)

    def test_orientation_stays_unit_over_many_steps(self):
        p = Platform([0.0, 0.0, 100.0], velocity_ms=1.0, movement=Discrete2D(16))
        rng = np.random.default_rng(0)
        for _ in range(50):
            p.take_step(int(rng.integers(16)), dt=100.0)
            assert np.linalg.norm(p.orientation[:2]) == pytest.approx(1.0, abs=1e-9)


class TestBatteryAccounting:
    """Requirement: Battery accounting"""

    def test_battery_drains_linearly_and_resets(self):
        p = Platform([0.0, 0.0, 100.0], battery_hours=1.0, movement=Discrete2D(8))
        for _ in range(3):
            p.take_step(0, dt=500.0)
        assert p.battery_hours == pytest.approx(1.0 - 3 * 500.0 / 3600.0)
        p.reset()
        assert p.battery_hours == pytest.approx(1.0)


class TestSeabedDepthClamp:
    """Requirement: Seabed depth clamp"""

    def test_diving_into_seabed_clamps_to_floor(self):
        p = Platform(
            [0.0, 0.0, 100.0],
            velocity_ms=1.0,
            movement=Discrete3D(4, [60.0]),
            bathymetry_fn=lambda x, y: 200.0,
        )
        # Per heading the table is [level, dive(60°), climb(60°)] → action 1
        # dives steeply: Δz = sin(60°)·v·dt ≈ 433 m, far past the 200 m floor.
        p.take_step(1, dt=500.0)
        assert p.position[2] == pytest.approx(200.0)


class TestBoundedStateHistory:
    """Requirement: Bounded state history"""

    def test_history_caps_at_max_history(self):
        p = Platform([0.0, 0.0, 100.0], movement=Discrete2D(8), max_history=5)
        for _ in range(8):
            p.take_step(0, dt=10.0)
        assert len(p.info_history) == 5

    def test_reading_recorded_on_latest_step(self):
        sensor = ThresholdSensor(threshold_db=10.0, stochastic=False)
        p = Platform([0.0, 0.0, 100.0], movement=Discrete2D(8), sensor=sensor)
        p.take_step(0, dt=10.0)
        reading = p.take_reading(source_level=190.0, noise_level=90.0,
                                 transmission_loss=60.0)
        assert reading.snr == pytest.approx(40.0)
        assert p.info_history[-1]["snr"] == pytest.approx(40.0)
        assert p.info_history[-1]["detected"] is True

    def test_reset_clears_history(self):
        p = Platform([0.0, 0.0, 100.0], movement=Discrete2D(8))
        p.take_step(0, dt=10.0)
        p.reset()
        assert p.info_history == []


class TestDiscretePlanarRotations:
    """Requirement: Discrete planar actions are relative rotations"""

    def test_half_turn_action_reverses_heading(self):
        p = Platform([0.0, 0.0, 100.0], movement=Discrete2D(16))
        p.take_step(8, dt=0.0)  # 2π·8/16 = π
        np.testing.assert_allclose(p.orientation[:2], [-1.0, 0.0], atol=1e-9)

    def test_action_count_matches_n_directions(self):
        assert Discrete2D(16).n_actions == 16
        assert Discrete2D(8).n_actions == 8


class TestVolumetricActionsCanonical:
    """Requirement: Volumetric actions are canonical and alias-free"""

    def test_signed_and_magnitude_specifications_coincide(self):
        signed = Discrete3D(16, [-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0])
        mags = Discrete3D(16, [3.0, 6.0, 9.0])
        assert signed.n_actions == mags.n_actions == 112
        table_s = np.array([signed.action_to_motion(i) for i in range(112)])
        table_m = np.array([mags.action_to_motion(i) for i in range(112)])
        np.testing.assert_allclose(table_s, table_m)
        # alias-free: all motion vectors distinct
        assert len(np.unique(np.round(table_m, 9), axis=0)) == 112


class TestSourceMotionAndBounds:
    """Requirement: Source motion and elastic bounds"""

    def test_elastic_reflection_at_boundary(self):
        src = Source([100.0, 5000.0, 100.0], velocity_ms=10.0,
                     rng=np.random.default_rng(0))
        src._direction = np.array([-1.0, 0.0, 0.0])  # head straight at x = 0
        src.step(dt=50.0, bounds=(40_000.0, 40_000.0))
        assert src.position[0] == pytest.approx(400.0)  # folded back inside
        assert src._direction[0] == pytest.approx(1.0)  # component negated

    def test_stationary_source_does_not_move(self):
        src = Source([1000.0, 1000.0, 100.0], velocity_ms=None)
        src.step(dt=500.0, bounds=(40_000.0, 40_000.0))
        np.testing.assert_allclose(src.position, [1000.0, 1000.0, 100.0])

    def test_reset_restores_initial_position(self):
        src = Source([1000.0, 1000.0, 100.0], velocity_ms=2.0,
                     rng=np.random.default_rng(1))
        src.step(dt=500.0)
        src.reset()
        np.testing.assert_allclose(src.position, [1000.0, 1000.0, 100.0])


class TestSensorDeterminism:
    """Requirement: Sensor determinism and probability bounds"""

    def test_identical_inputs_identical_readings(self):
        s = SigmoidSensor(threshold_db=10.0, slope=1.0, stochastic=False)
        r1 = s.take_reading(190.0, 90.0, 85.0)
        r2 = s.take_reading(190.0, 90.0, 85.0)
        assert r1 == r2
        assert r1.snr == pytest.approx(190.0 - 90.0 - 85.0)
        assert 0.0 <= r1.probability <= 1.0

    def test_threshold_sensor_is_a_hard_cut(self):
        s = ThresholdSensor(threshold_db=10.0, stochastic=False)
        hit = s.take_reading(190.0, 90.0, 89.9)   # SNR 10.1
        miss = s.take_reading(190.0, 90.0, 90.1)  # SNR 9.9
        assert hit.detected and hit.probability == 1.0
        assert not miss.detected and miss.probability == 0.0


# --- Shelf-water options of 10 Nov 2026: depth margins and depth-scaled pitch (all opt-in) ---


def _dive_platform(water_m, **kw):
    from marlin.entities.movement import create_movement
    from marlin.entities.platform import Platform

    mv = create_movement(movement_type="discrete", n_directions=16, dive_angles_deg=[3, 6, 9], dof=3)
    return Platform([0.0, 0.0, 0.5 * water_m], velocity_ms=1.0, battery_hours=10.0, movement=mv,
                    bathymetry_fn=lambda x, y: water_m, **kw), mv


def _steepest(mv, sign):
    import numpy as np

    z = np.array([mv.action_to_motion(a)[2] for a in range(mv.n_actions)])
    return int(np.argmax(sign * z))


def test_platform_defaults_stop_at_the_surface_and_the_seabed():
    p, mv = _dive_platform(124.0)
    for _ in range(5):
        p.take_step(_steepest(mv, -1), 500.0)
    assert p.position[2] == 0.0
    for _ in range(5):
        p.take_step(_steepest(mv, +1), 500.0)
    assert p.position[2] == 124.0


def test_platform_keeps_its_depth_margins():
    p, mv = _dive_platform(124.0, min_depth_m=5.0, min_altitude_m=5.0)
    for _ in range(5):
        p.take_step(_steepest(mv, -1), 500.0)
    assert p.position[2] == 5.0
    for _ in range(5):
        p.take_step(_steepest(mv, +1), 500.0)
    assert p.position[2] == 119.0


def test_platform_holds_mid_water_where_the_margins_do_not_fit():
    p, mv = _dive_platform(8.0, min_depth_m=5.0, min_altitude_m=5.0)
    p.take_step(_steepest(mv, -1), 500.0)
    assert p.position[2] == 4.0


def test_pitch_scales_with_the_water_depth():
    import numpy as np

    full = 500.0 * np.sin(np.radians(9.0))
    p, mv = _dive_platform(120.0, dive_reference_depth_m=600.0)
    z0 = p.position[2]
    p.take_step(_steepest(mv, +1), 500.0)
    assert np.isclose(p.position[2] - z0, full * 120.0 / 600.0)
    # horizontal travel keeps its nominal value
    assert np.isclose(np.hypot(p.position[0], p.position[1]), 500.0 * np.cos(np.radians(9.0)))
    # deep water: unchanged
    p, mv = _dive_platform(4000.0, dive_reference_depth_m=600.0)
    z0 = p.position[2]
    p.take_step(_steepest(mv, +1), 500.0)
    assert np.isclose(p.position[2] - z0, full)


def test_action_sizes_follow_the_water_depth():
    """10 Nov 2026: the steepest pitch action's depth change, effective angle and share of the depth band."""
    from marlin.entities.movement import Discrete3D

    def platform(water, **kw):
        p = Platform([0.0, 0.0, 50.0], velocity_ms=1.0, movement=Discrete3D(16, [3.0, 6.0, 9.0]),
                     bathymetry_fn=lambda x, y: water, **kw)
        return p

    deep = platform(4924.0, min_depth_m=5.0, min_altitude_m=5.0, dive_reference_depth_m=600.0).action_sizes(500.0)
    assert deep[0] == pytest.approx(500.0 * np.sin(np.deg2rad(9.0)))
    assert deep[1] == pytest.approx(np.deg2rad(9.0))
    assert deep[2] == pytest.approx(deep[0] / 4914.0)
    shelf = platform(120.0, min_depth_m=5.0, min_altitude_m=5.0, dive_reference_depth_m=600.0)
    s = shelf.action_sizes(500.0)
    assert s[0] == pytest.approx(0.2 * 500.0 * np.sin(np.deg2rad(9.0)))
    assert s[1] < np.deg2rad(2.0)
    assert s[2] == pytest.approx(s[0] / 110.0)
    before = shelf.position[2]
    shelf.take_step(3, 500.0)  # heading 0, steepest dive
    assert shelf.position[2] - before == pytest.approx(s[0])
    unscaled = platform(40.0).action_sizes(500.0)  # no scaling, no margins: one step crosses the column
    assert unscaled[0] == pytest.approx(500.0 * np.sin(np.deg2rad(9.0))) and unscaled[2] == 1.0
