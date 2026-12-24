"""Tests for noise-source identification and temporal correlation."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.config.schema import NoiseConfig
from marlin.noise.models import (
    ConstantNoise,
    GaussianNoise,
    TemporallyCorrelatedNoise,
    WenzNoise,
    create_noise,
    wenz_band_levels,
)


class TestWenzSourceBreakdown:
    def test_band_levels_identify_sources(self):
        levels = wenz_band_levels(100.0, shipping=4, sea_state=3)
        assert {"turbulence", "shipping", "wind", "thermal", "total"} <= set(levels)
        # incoherent sum exceeds either component but by at most 3 dB
        loudest = max(levels["shipping"], levels["wind"])
        assert loudest < levels["total"] <= loudest + 3.0 + 1e-9

    def test_total_increases_with_shipping_density(self):
        quiet = wenz_band_levels(100.0, shipping=1, sea_state=3)["total"]
        heavy = wenz_band_levels(100.0, shipping=7, sea_state=3)["total"]
        assert heavy > quiet

    def test_total_increases_with_sea_state(self):
        calm = wenz_band_levels(1000.0, shipping=4, sea_state=0)["total"]
        rough = wenz_band_levels(1000.0, shipping=4, sea_state=9)["total"]
        assert rough > calm

    def test_wind_dominates_high_frequency(self):
        levels = wenz_band_levels(2000.0, shipping=2, sea_state=6)
        assert levels["wind"] > levels["shipping"]

    def test_shipping_dominates_low_frequency(self):
        """Light shipping at 20 Hz still exceeds the wind term at sea state 2, as
        in the Wenz curves (the pre-2026-09-16 two-term fit had the wind term
        extrapolated above shipping here)."""
        levels = wenz_band_levels(20.0, shipping=2, sea_state=2)
        assert levels["shipping"] > levels["wind"]

    def test_levels_match_the_published_fit(self):
        """Stojanovic and Preisig (2009) Eqs. 4-7 at 100 Hz, s = 0.5, w = 4.45 m/s."""
        import math

        levels = wenz_band_levels(100.0, shipping=4, sea_state=3)
        f = 0.1
        assert levels["turbulence"] == pytest.approx(17 - 30 * math.log10(f))
        assert levels["shipping"] == pytest.approx(
            40 + 26 * math.log10(f) - 60 * math.log10(f + 0.03)
        )
        assert levels["wind"] == pytest.approx(
            50 + 7.5 * math.sqrt(4.45) + 20 * math.log10(f) - 40 * math.log10(f + 0.4)
        )
        assert levels["thermal"] == pytest.approx(-15 + 20 * math.log10(f))

    def test_heavy_shipping_dominates_low_frequency_after_sign_fix(self):
        levels = wenz_band_levels(20.0, shipping=6, sea_state=2)
        assert levels["shipping"] > levels["wind"]

    def test_component_levels_exposed_on_model(self):
        noise = WenzNoise(shipping=4, sea_state=3, frequency_hz=100.0)
        comp = noise.component_levels()
        assert comp == pytest.approx(wenz_band_levels(100.0, 4, 3))
        assert noise.level == pytest.approx(comp["total"])

    def test_single_source_models_report_total_only(self):
        assert ConstantNoise(80.0).component_levels() == {"total": 80.0}
        assert GaussianNoise(70.0, 1.0).component_levels() == {"total": 70.0}

    def test_jitter_std_configurable_and_deterministic_at_zero(self):
        noise = WenzNoise(frequency_hz=100.0, jitter_std_db=0.0)
        samples = [noise.sample() for _ in range(5)]
        assert samples == pytest.approx([noise.level] * 5)

    def test_factory_passes_jitter(self):
        cfg = NoiseConfig(model="wenz", wenz_jitter_std_db=0.0)
        noise = create_noise(cfg, rng=np.random.default_rng(0))
        assert isinstance(noise, WenzNoise)
        assert noise.jitter_std_db == 0.0


class TestTemporallyCorrelatedNoise:
    def test_phi_zero_equals_base_distribution(self):
        rng = np.random.default_rng(7)
        base = GaussianNoise(60.0, 2.0, rng=rng)
        wrapped = TemporallyCorrelatedNoise(base, phi=0.0)
        samples = np.array([wrapped.sample() for _ in range(4000)])
        assert abs(samples.mean() - 60.0) < 0.2
        assert abs(samples.std() - 2.0) < 0.2

    def test_stationary_variance_preserved(self):
        rng = np.random.default_rng(11)
        base = GaussianNoise(60.0, 2.0, rng=rng)
        wrapped = TemporallyCorrelatedNoise(base, phi=0.9)
        samples = np.array([wrapped.sample() for _ in range(20000)])
        assert abs(samples.mean() - 60.0) < 0.3
        # AR(1) with variance-matched innovations keeps σ ≈ 2
        assert abs(samples.std() - 2.0) < 0.3

    def test_lag1_autocorrelation_matches_phi(self):
        rng = np.random.default_rng(3)
        base = GaussianNoise(60.0, 2.0, rng=rng)
        wrapped = TemporallyCorrelatedNoise(base, phi=0.8)
        x = np.array([wrapped.sample() for _ in range(20000)])
        x = x - x.mean()
        rho1 = float(np.dot(x[:-1], x[1:]) / np.dot(x, x))
        assert rho1 == pytest.approx(0.8, abs=0.05)

    def test_reset_clears_history(self):
        base = ConstantNoise(50.0)
        wrapped = TemporallyCorrelatedNoise(base, phi=0.99)
        first = wrapped.sample()
        wrapped.reset()
        assert wrapped._previous is None
        assert wrapped.sample() == pytest.approx(first)

    def test_invalid_phi_rejected(self):
        with pytest.raises(ValueError, match="temporal_correlation"):
            TemporallyCorrelatedNoise(ConstantNoise(50.0), phi=1.0)

    def test_factory_wraps_when_configured(self):
        cfg = NoiseConfig(model="gaussian", level_db=60.0, std_db=1.0, temporal_correlation=0.7)
        noise = create_noise(cfg, rng=np.random.default_rng(0))
        assert isinstance(noise, TemporallyCorrelatedNoise)
        assert noise.phi == 0.7
        assert isinstance(noise.base, GaussianNoise)

    def test_component_levels_pass_through_wrapper(self):
        cfg = NoiseConfig(model="wenz", temporal_correlation=0.5)
        noise = create_noise(cfg, rng=np.random.default_rng(0))
        assert {"shipping", "wind", "total"} <= set(noise.component_levels())


class TestEnvNoiseInfo:
    def test_reset_info_contains_noise_breakdown(self):
        from marlin.env.marlin_env import MarlinEnv

        env = MarlinEnv(
            {
                "propagation": {"model": "spherical", "mode": "full"},
                "noise": {"model": "wenz"},
            }
        )
        _, info = env.reset(seed=1)
        assert "noise_level_db" in info
        assert {"shipping", "wind", "total"} <= set(info["noise_components_db"])

        _, _, _, _, step_info = env.step(env.action_space.sample())
        assert "noise_level_db" in step_info
        env.close()
