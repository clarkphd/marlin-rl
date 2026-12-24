"""Tests for noise models and detection logic."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.noise.detection import (
    compute_snr,
    detection_probability_roc,
    detection_probability_sigmoid,
)
from marlin.noise.models import ConstantNoise, GaussianNoise, WenzNoise, create_noise


class TestNoiseModels:
    """Noise-level generators."""

    def test_constant(self):
        noise = ConstantNoise(level_db=60.0)
        assert noise.sample() == 60.0

    def test_gaussian(self):
        noise = GaussianNoise(mean_db=60.0, std_db=5.0, rng=np.random.default_rng(42))
        samples = [noise.sample() for _ in range(1000)]
        assert abs(np.mean(samples) - 60.0) < 2.0
        assert abs(np.std(samples) - 5.0) < 2.0

    def test_wenz(self):
        noise = WenzNoise(shipping=3, sea_state=3, frequency_hz=100.0)
        level = noise.sample()
        assert 30 < level < 120  # reasonable range

    def test_factory_constant(self):
        from marlin.config.schema import NoiseConfig

        cfg = NoiseConfig(model="constant", level_db=65.0)
        noise = create_noise(cfg)
        assert isinstance(noise, ConstantNoise)
        assert noise.sample() == 65.0


class TestDetection:
    """SNR computation and detection probability."""

    def test_snr_positive(self):
        snr = compute_snr(
            source_level=180.0,
            transmission_loss=80.0,
            noise_level=60.0,
        )
        # SNR = SL - NL - PL = 180 - 60 - 80 = 40
        assert abs(snr - 40.0) < 0.01

    def test_snr_negative(self):
        snr = compute_snr(
            source_level=150.0,
            transmission_loss=120.0,
            noise_level=60.0,
        )
        assert snr < 0  # 150 - 60 - 120 = -30

    def test_sigmoid_high_snr(self):
        prob = detection_probability_sigmoid(30.0, threshold=10.0, slope=3.0)
        assert prob > 0.99

    def test_sigmoid_low_snr(self):
        prob = detection_probability_sigmoid(-10.0, threshold=10.0, slope=3.0)
        assert prob < 0.01

    def test_sigmoid_at_centre(self):
        prob = detection_probability_sigmoid(10.0, threshold=10.0, slope=1.0)
        assert 0.45 < prob < 0.55

    def test_roc_high_snr(self):
        prob = detection_probability_roc(40.0, p_fa=1e-4)
        assert prob > 0.99

    def test_roc_negative_snr(self):
        prob = detection_probability_roc(-60.0, p_fa=1e-4)
        assert prob < 0.01

    def test_roc_invalid_pfa(self):
        with pytest.raises(ValueError, match="p_fa"):
            detection_probability_roc(10.0, p_fa=0.0)
        with pytest.raises(ValueError, match="p_fa"):
            detection_probability_roc(10.0, p_fa=1.0)

    def test_roc_invalid_bt(self):
        with pytest.raises(ValueError, match="bandwidth_time_product"):
            detection_probability_roc(10.0, p_fa=1e-3, bandwidth_time_product=0.5)

    def test_roc_monotonic_in_snr(self):
        """Detection probability should increase with SNR."""
        probs = [detection_probability_roc(s, p_fa=1e-3) for s in range(-20, 40, 5)]
        # Should be non-decreasing
        for i in range(1, len(probs)):
            assert probs[i] >= probs[i - 1] - 1e-10

    def test_roc_higher_bt_helps(self):
        """Higher BT product → better detection at same SNR."""
        p1 = detection_probability_roc(10.0, p_fa=1e-3, bandwidth_time_product=1.0)
        p10 = detection_probability_roc(10.0, p_fa=1e-3, bandwidth_time_product=10.0)
        assert p10 >= p1


class TestRocEnergyDetector:
    """Q(Q^-1(P_fa) - sqrt(BT) * S/N): the 50 % point sits where sqrt(BT) * S/N = Q^-1(P_fa)."""

    def test_half_detection_point(self):
        from scipy.special import erfcinv

        q_inv = np.sqrt(2.0) * erfcinv(2.0 * 1e-4)            # 3.719
        snr_db = 10.0 * np.log10(q_inv)                        # 5.7 dB at BT = 1
        assert detection_probability_roc(snr_db, p_fa=1e-4) == pytest.approx(0.5, abs=1e-6)
        snr_db_100 = 10.0 * np.log10(q_inv / 10.0)             # BT = 100 lowers it by 10 dB
        assert detection_probability_roc(snr_db_100, p_fa=1e-4, bandwidth_time_product=100.0) == pytest.approx(0.5, abs=1e-6)
