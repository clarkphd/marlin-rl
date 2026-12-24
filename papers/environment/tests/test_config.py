"""Tests for config loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from marlin.config.defaults import DEFAULT_ENV_CONFIG, DEFAULT_TRAINING_CONFIG
from marlin.config.loader import load_config, load_training_config, save_config
from marlin.config.schema import MarlinConfig, TrainingConfig


class TestConfigSchema:
    """Test Pydantic schema validation."""

    def test_default_config_valid(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        assert cfg.ocean.type == "idealised"

    def test_training_config_valid(self):
        cfg = TrainingConfig(**DEFAULT_TRAINING_CONFIG)
        assert cfg.algorithm == "PPO"

    def test_extra_field_rejected_loudly(self):
        """Unknown keys are a hard error — configs are experiment metadata,
        so a typo must not silently run the experiment with defaults."""
        bad = {**DEFAULT_ENV_CONFIG, "bogus_field": 42}
        with pytest.raises(Exception, match="bogus_field"):
            MarlinConfig(**bad)

    def test_stale_reward_keys_rejected(self):
        """Regression: pre-3.1 example configs used reward.id /
        detection_bonus / oob_penalty, which were silently ignored and the
        env ran with default rewards. They must now fail validation."""
        bad = {
            **DEFAULT_ENV_CONFIG,
            "reward": {"id": "detection_navigation", "detection_bonus": 10.0},
        }
        with pytest.raises(Exception, match="detection_bonus|id"):
            MarlinConfig(**bad)

    def test_pe_seabed_domain_conflict_caught_at_config_time(self):
        """PE model + bathymetry filling the whole domain → config error
        (previously a silent runtime fallback to spherical spreading)."""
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

    def test_comment_keys_stripped_by_loader(self):
        """$- and _-prefixed keys are documentation, stripped before
        validation (only via load_config, not raw model construction)."""
        data = {
            **DEFAULT_ENV_CONFIG,
            "$comment": "scenario notes",
            "_description": "more notes",
            "noise": {"model": "constant", "level_db": 70.0, "_why": "quiet site"},
        }
        cfg = load_config(data)
        assert cfg.noise.level_db == 70.0

    def test_invalid_enum_rejected(self):
        bad = DEFAULT_ENV_CONFIG.copy()
        bad["ocean"] = {**bad["ocean"], "type": "invalid_type"}
        with pytest.raises(ValidationError):
            MarlinConfig(**bad)

    def test_sediment_type_enum(self):
        """SedimentConfig.type is now a validated SedimentType enum."""
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        from marlin.config.enums import SedimentType

        assert isinstance(cfg.ocean.sediment.type, SedimentType)

    def test_sediment_type_database(self):
        d = DEFAULT_ENV_CONFIG.copy()
        d["ocean"] = {**d["ocean"], "sediment": {"type": "database"}}
        cfg = MarlinConfig(**d)
        assert cfg.ocean.sediment.type == "database"

    def test_sediment_type_uniform(self):
        d = DEFAULT_ENV_CONFIG.copy()
        d["ocean"] = {
            **d["ocean"],
            "sediment": {
                "type": "uniform",
                "uniform": {"density": 2.0, "ssr": 1.2, "attenuation": 0.8},
            },
        }
        cfg = MarlinConfig(**d)
        assert cfg.ocean.sediment.type == "uniform"
        assert cfg.ocean.sediment.uniform.density == 2.0

    def test_sediment_invalid_type_rejected(self):
        d = DEFAULT_ENV_CONFIG.copy()
        d["ocean"] = {**d["ocean"], "sediment": {"type": "invalid_sediment"}}
        with pytest.raises(ValidationError):
            MarlinConfig(**d)

    def test_sensor_type_roc(self):
        """ROC sensor type accepted by schema."""
        d = DEFAULT_ENV_CONFIG.copy()
        d["platform"] = {
            **d["platform"],
            "sensor": {"type": "roc", "p_fa": 1e-3, "bandwidth_time_product": 5.0},
        }
        cfg = MarlinConfig(**d)
        assert cfg.platform.sensor.type == "roc"
        assert cfg.platform.sensor.p_fa == 1e-3
        assert cfg.platform.sensor.bandwidth_time_product == 5.0


class TestConfigIO:
    """Test config file I/O."""

    def test_save_and_load_roundtrip(self, default_config: MarlinConfig, tmp_path: Path):
        path = tmp_path / "test_cfg.json"
        save_config(default_config, path)
        loaded = load_config(path)
        assert loaded.ocean.type == default_config.ocean.type
        assert loaded.source.frequency_hz == default_config.source.frequency_hz

    def test_load_with_overrides(self, default_config: MarlinConfig, tmp_path: Path):
        path = tmp_path / "base.json"
        save_config(default_config, path)
        loaded = load_config(path, overrides={"time_step_s": 100.0})
        assert loaded.time_step_s == 100.0

    def test_load_training_config(self, tmp_path: Path):
        path = tmp_path / "train.json"
        with open(path, "w") as f:
            json.dump(DEFAULT_TRAINING_CONFIG, f)
        cfg = load_training_config(path)
        assert cfg.total_timesteps > 0


class TestSedimentGradientConfig:
    def test_default_is_no_gradient(self):
        from marlin.config.schema import SedimentConfig

        assert SedimentConfig().gradient.gradient_s == 0.0

    def test_presets_carry_hamilton_values(self):
        from marlin.config.schema import SedimentGradientConfig

        assert SedimentGradientConfig(preset="terrigenous").gradient_s == 1.3
        assert SedimentGradientConfig(preset="siliceous").gradient_s == 0.9
        assert SedimentGradientConfig(preset="calcareous").gradient_s == 1.9
        assert SedimentGradientConfig(preset="custom", value_s=0.5).gradient_s == 0.5

    def test_custom_requires_a_value(self):
        import pytest
        from pydantic import ValidationError

        from marlin.config.schema import SedimentGradientConfig

        with pytest.raises(ValidationError):
            SedimentGradientConfig(preset="custom")

    def test_ocean_passes_gradient_to_slices(self):
        from marlin.config.schema import OceanConfig
        from marlin.ocean.factory import create_ocean

        cfg = OceanConfig.model_validate(
            {
                "type": "idealised",
                "sediment": {
                    "type": "uniform",
                    "gradient": {"preset": "calcareous", "layer_m": 400.0},
                },
            }
        )
        ocean = create_ocean(cfg)
        sl = ocean.get_slice((0.0, 0.0), (5000.0, 0.0), resolution=500.0)
        assert sl.sediment_gradient_s == 1.9 and sl.sediment_gradient_layer_m == 400.0


class TestRangeDependentNeedsRealSeabed:
    _real = {
        "type": "mismatch",
        "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
    }

    def _cfg(self, mode, bathy, gebco_path=None, ocean_type="mismatch"):
        from marlin.config.schema import MarlinConfig

        ocean = dict(self._real, type=ocean_type, bathymetry=bathy)
        if gebco_path:
            ocean["gebco_path"] = gebco_path
        return MarlinConfig.model_validate(
            {"ocean": ocean, "propagation": {"model": "pyram", "mode": mode}}
        )

    def test_full_mode_rejects_flat_seabed_on_real_ocean(self):
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="gebco"):
            self._cfg("full", {"type": "flat", "depth_m": 4924.0})

    def test_full_mode_requires_gebco_path(self):
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="gebco_path"):
            self._cfg("full", {"type": "gebco"})

    def test_full_mode_with_gebco_seabed_is_accepted(self):
        cfg = self._cfg("full", {"type": "gebco"}, gebco_path="some/gebco.nc")
        assert cfg.ocean.bathymetry.type.value == "gebco"

    def test_median_mode_keeps_flat_seabed(self):
        cfg = self._cfg("median", {"type": "flat", "depth_m": 4924.0})
        assert cfg.propagation.mode.value == "median"

    def test_idealised_ocean_is_not_constrained(self):
        from marlin.config.schema import MarlinConfig

        MarlinConfig.model_validate(
            {
                "ocean": {
                    "type": "idealised",
                    "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 500.0},
                    "bathymetry": {"type": "flat", "depth_m": 480.0},
                },
                "propagation": {"model": "pyram", "mode": "full"},
            }
        )


class TestOceanMaxDepth:
    def test_default_keeps_every_level(self):
        from marlin.config.schema import OceanConfig

        assert OceanConfig().max_depth_m is None

    def test_max_depth_must_be_positive(self):
        import pytest
        from pydantic import ValidationError

        from marlin.config.schema import OceanConfig

        with pytest.raises(ValidationError):
            OceanConfig.model_validate({"max_depth_m": 0.0})
        assert OceanConfig.model_validate({"max_depth_m": 800.0}).max_depth_m == 800.0
