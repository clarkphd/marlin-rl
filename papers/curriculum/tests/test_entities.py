"""Tests for entities: source, platform, movement, sensor."""

from __future__ import annotations

import numpy as np

from marlin.config.defaults import DEFAULT_ENV_CONFIG
from marlin.config.schema import MarlinConfig
from marlin.entities.factory import create_platform
from marlin.entities.movement import Continuous2D, Discrete2D, Discrete3D
from marlin.entities.sensor import ROCSensor, SigmoidSensor, ThresholdSensor
from marlin.entities.source import Source


class TestMovement:
    """Movement models."""

    def test_discrete_2d(self):
        mov = Discrete2D(n_directions=8)
        assert mov.n_actions == 8
        result = mov.action_to_motion(0)
        assert isinstance(result, np.ndarray)

    def test_continuous_2d(self):
        mov = Continuous2D()
        result = mov.action_to_motion(np.array([1.5]))
        assert isinstance(result, np.ndarray)

    def test_discrete_3d(self):
        mov = Discrete3D(n_directions=8, dive_angles_deg=[10.0])
        # 8 headings x (1 flat + 2x1 dive/surface) = 8 x 3 = 24
        assert mov.n_actions == 24
        result = mov.action_to_motion(0)
        assert isinstance(result, np.ndarray)
        assert len(result) == 3


class TestSensor:
    """Sensor models."""

    def test_threshold(self):
        sensor = ThresholdSensor(threshold_db=10.0)
        # High SNR -> detected (SL=180, NL=60, PL=80 -> SNR=40)
        reading = sensor.take_reading(
            source_level=180.0, noise_level=60.0, transmission_loss=80.0
        )
        assert reading.detected is True
        assert reading.probability == 1.0
        # Low SNR -> not detected (SL=160, NL=60, PL=100 -> SNR=0)
        reading = sensor.take_reading(
            source_level=160.0, noise_level=60.0, transmission_loss=100.0
        )
        assert reading.detected is False
        assert reading.probability == 0.0

    def test_sigmoid(self):
        sensor = SigmoidSensor(threshold_db=10.0, slope=1.0)
        # High SNR (SL=180, NL=60, PL=80 -> SNR=40)
        reading = sensor.take_reading(
            source_level=180.0, noise_level=60.0, transmission_loss=80.0
        )
        assert reading.probability > 0.9
        # Low SNR (SL=150, NL=60, PL=100 -> SNR=-10)
        reading = sensor.take_reading(
            source_level=150.0, noise_level=60.0, transmission_loss=100.0
        )
        assert reading.probability < 0.1
        # At centre (SL=170, NL=60, PL=100 -> SNR=10)
        reading = sensor.take_reading(
            source_level=170.0, noise_level=60.0, transmission_loss=100.0
        )
        assert 0.4 < reading.probability < 0.6

    def test_roc_sensor_high_snr(self):
        """ROC sensor with high SNR → near certain detection."""
        sensor = ROCSensor(p_fa=1e-4, bandwidth_time_product=1.0)
        # High SNR (SL=180, NL=60, PL=80 -> SNR=40)
        reading = sensor.take_reading(
            source_level=180.0, noise_level=60.0, transmission_loss=80.0
        )
        assert reading.detected is True
        assert reading.probability > 0.99

    def test_roc_sensor_low_snr(self):
        """ROC sensor with very low SNR → low probability."""
        sensor = ROCSensor(p_fa=1e-4, bandwidth_time_product=1.0)
        # Very low SNR (SL=100, NL=60, PL=100 -> SNR=-60)
        reading = sensor.take_reading(
            source_level=100.0, noise_level=60.0, transmission_loss=100.0
        )
        assert reading.detected is False
        assert reading.probability < 0.01

    def test_roc_sensor_stochastic(self):
        """ROC sensor with stochastic Bernoulli sampling."""
        sensor = ROCSensor(
            p_fa=1e-4,
            bandwidth_time_product=1.0,
            stochastic=True,
            rng=np.random.default_rng(42),
        )
        # High SNR should detect most of the time
        detections = 0
        for _ in range(100):
            reading = sensor.take_reading(
                source_level=180.0, noise_level=60.0, transmission_loss=80.0
            )
            if reading.detected:
                detections += 1
        assert detections > 90  # should be ~100 with P_cd ≈ 1

    def test_roc_sensor_bt_effect(self):
        """Higher bandwidth-time product → better detection at moderate SNR."""
        sensor_low = ROCSensor(p_fa=1e-3, bandwidth_time_product=1.0)
        sensor_high = ROCSensor(p_fa=1e-3, bandwidth_time_product=10.0)
        # Moderate SNR (SL=170, NL=60, PL=100 -> SNR=10)
        r_low = sensor_low.take_reading(170.0, 60.0, 100.0)
        r_high = sensor_high.take_reading(170.0, 60.0, 100.0)
        assert r_high.probability >= r_low.probability


class TestSource:
    """Source entity."""

    def test_stationary(self):
        src = Source(
            position=[5000.0, 5000.0, 500.0],
            frequency_hz=50.0,
            source_level_db=180.0,
            velocity_ms=None,
        )
        old_x = src.position[0]
        src.step(1.0, bounds=(10000.0, 10000.0))
        assert src.position[0] == old_x  # stationary

    def test_random_walk(self):
        src = Source(
            position=[5000.0, 5000.0, 500.0],
            frequency_hz=50.0,
            source_level_db=180.0,
            velocity_ms=2.0,
            rng=np.random.default_rng(42),
        )
        src.step(1.0, bounds=(10000.0, 10000.0))
        assert not (src.position[0] == 5000.0 and src.position[1] == 5000.0)

    def test_boundary_reflection(self):
        src = Source(
            position=[9999.0, 5000.0, 500.0],
            frequency_hz=50.0,
            source_level_db=180.0,
            velocity_ms=100.0,
            rng=np.random.default_rng(0),
        )
        for _ in range(100):
            src.step(1.0, bounds=(10000.0, 10000.0))
        assert 0 <= src.position[0] <= 10000
        assert 0 <= src.position[1] <= 10000


class TestPlatform:
    """Platform (AUV) entity."""

    def test_create_from_config(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        platform = create_platform(cfg.platform)
        assert platform.position[0] >= 0
        assert platform.battery_hours > 0

    def test_movement_and_battery(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        platform = create_platform(cfg.platform)
        initial_battery = platform.battery_hours
        platform.take_step(action=0, dt=500.0)
        assert platform.battery_hours < initial_battery

    def test_trajectory_tracking(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        platform = create_platform(cfg.platform)
        assert len(platform.trajectory) == 1  # start position
        platform.take_step(action=0, dt=500.0)
        assert len(platform.trajectory) == 2
