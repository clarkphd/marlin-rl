"""Tests for the plugin registry and registry-backed factories."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.acoustics import create_propagation
from marlin.acoustics.base import PropagationBase
from marlin.acoustics.pyram import PyRAMModel
from marlin.acoustics.spherical import SphericalSpreading
from marlin.config.schema import (
    MarlinConfig,
    NoiseConfig,
    PlatformConfig,
    PropagationConfig,
    RewardConfig,
    SensorConfig,
)
from marlin.entities.factory import _create_sensor
from marlin.entities.sensor import SigmoidSensor, ThresholdSensor
from marlin.noise.models import ConstantNoise, WenzNoise, create_noise
from marlin.registry import (
    DETECTION_MODELS,
    NOISE_MODELS,
    PROPAGATION_MODELS,
    REWARD_COMPONENTS,
    REWARD_FUNCTIONS,
    Registry,
)
from marlin.reward.rewards import create_reward


class TestRegistry:
    def test_register_and_get(self):
        reg = Registry("test", "builder()")
        reg.register("foo", lambda: "built")
        assert "foo" in reg
        assert reg.get("foo")() == "built"

    def test_decorator_form(self):
        reg = Registry("test", "builder()")

        @reg.register("bar")
        def build():
            return 42

        assert reg.get("BAR")() == 42  # case-insensitive

    def test_unknown_name_lists_available(self):
        reg = Registry("widget", "builder()")
        reg.register("a", lambda: None)
        with pytest.raises(ValueError, match="Unknown widget model 'nope'"):
            reg.get("nope")

    def test_override_allowed(self):
        reg = Registry("test", "builder()")
        reg.register("x", lambda: 1)
        reg.register("x", lambda: 2)
        assert reg.get("x")() == 2


class TestBuiltinsRegistered:
    def test_propagation_builtins(self):
        for name in ("spherical", "pyram", "cupyram", "uacpy"):
            assert name in PROPAGATION_MODELS

    def test_detection_builtins(self):
        for name in ("threshold", "sigmoid", "roc"):
            assert name in DETECTION_MODELS

    def test_noise_builtins(self):
        for name in ("constant", "gaussian", "wenz"):
            assert name in NOISE_MODELS

    def test_reward_builtins(self):
        for name in (
            "detection",
            "navigation",
            "fisher",
            "terminal",
            "step_penalty",
        ):
            assert name in REWARD_FUNCTIONS

    def test_reward_component_builtins(self):
        for name in (
            "step_penalty",
            "detection_bonus",
            "terminal_bonus",
            "out_of_bounds_penalty",
            "proximity",
            "fisher_information",
            "exclusive_terminal",
        ):
            assert name in REWARD_COMPONENTS


class TestFactoriesViaRegistry:
    def test_create_spherical(self):
        prop = create_propagation(PropagationConfig(model="spherical"))
        assert isinstance(prop, SphericalSpreading)

    def test_create_pyram_passes_reference_speed(self):
        cfg = PropagationConfig(model="pyram")
        cfg.pyram.grid_reference_speed_ms = 1480.0
        prop = create_propagation(cfg)
        assert isinstance(prop, PyRAMModel)
        assert prop.grid_reference_speed_ms == 1480.0

    def test_unknown_propagation_model_raises(self):
        with pytest.raises(ValueError, match="Unknown propagation model"):
            create_propagation(PropagationConfig(model="bellhop3000"))

    def test_custom_propagation_plugin_roundtrip(self):
        class FlatPL(PropagationBase):
            name = "flat_pl"

            def run(self, ocean_slice, frequency, source_depth, receiver_depth):
                raise NotImplementedError

        PROPAGATION_MODELS.register("flat_pl", lambda config: FlatPL())
        try:
            prop = create_propagation(PropagationConfig(model="FLAT_PL"))
            assert isinstance(prop, FlatPL)
        finally:
            PROPAGATION_MODELS._builders.pop("flat_pl", None)

    def test_sensor_threshold_noise_std_passthrough(self):
        cfg = PlatformConfig(
            sensor=SensorConfig(
                type="threshold", stochastic=True, snr_noise_std_db=2.5
            )
        )
        sensor = _create_sensor(cfg, rng=np.random.default_rng(0))
        assert isinstance(sensor, ThresholdSensor)
        assert sensor.noise_std == 2.5

    def test_sensor_sigmoid_from_enum_value(self):
        cfg = PlatformConfig(sensor=SensorConfig(type="sigmoid", slope=2.0))
        sensor = _create_sensor(cfg)
        assert isinstance(sensor, SigmoidSensor)
        assert sensor.slope == 2.0

    def test_noise_via_registry(self):
        assert isinstance(create_noise(NoiseConfig(model="constant")), ConstantNoise)
        assert isinstance(create_noise(NoiseConfig(model="wenz")), WenzNoise)

    def test_reward_custom_requires_plugin(self):
        with pytest.raises(ValueError, match="Unknown reward function"):
            create_reward(RewardConfig(type="custom"))

        REWARD_FUNCTIONS.register("custom", lambda config: "custom-reward")
        try:
            assert create_reward(RewardConfig(type="custom")) == "custom-reward"
        finally:
            REWARD_FUNCTIONS._builders.pop("custom", None)


class TestConfigBackwardCompat:
    def test_enum_inputs_normalise(self):
        from marlin.config.enums import NoiseModelType, PropagationModel, SensorType

        cfg = MarlinConfig.model_validate(
            {
                "propagation": {"model": PropagationModel.SPHERICAL},
                "noise": {"model": NoiseModelType.WENZ},
                "platform": {"sensor": {"type": SensorType.ROC}},
            }
        )
        assert cfg.propagation.model == "spherical"
        assert cfg.noise.model == "wenz"
        assert cfg.platform.sensor.type == "roc"
        # str-enum comparison still works for legacy call sites
        assert cfg.propagation.model == PropagationModel.SPHERICAL

    def test_mixed_case_strings_normalise(self):
        cfg = PropagationConfig(model="  PyRAM ")
        assert cfg.model == "pyram"

    def test_norm_ranges_validation(self):
        from marlin.config.schema import ObservationConfig

        ok = ObservationConfig(norm_ranges={"snr": (0.0, 40.0)})
        assert ok.norm_ranges["snr"] == (0.0, 40.0)

        with pytest.raises(ValueError, match="Unknown norm_ranges key"):
            ObservationConfig(norm_ranges={"warp_factor": (0.0, 9.0)})
        with pytest.raises(ValueError, match="hi > lo"):
            ObservationConfig(norm_ranges={"snr": (10.0, 10.0)})
