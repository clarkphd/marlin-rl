"""Conformance tests for the option requirements of
openspec/specs/reinforcement-learning/spec.md.

The exhaustive matrix (every value of every option) is
``tests/test_options.py``; these are the scenarios the specification names.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gymnasium import spaces
from pydantic import ValidationError

from marlin.config.loader import load_config
from marlin.config.schema import MarlinConfig, TrainingConfig
from marlin.env.marlin_env import MarlinEnv
from marlin.training.runner import train

BASE = Path(__file__).resolve().parents[2] / "examples" / "configs" / "minimal.json"


def _config(**sections: dict[str, Any]) -> MarlinConfig:
    """The minimal example with the given sections laid over it."""
    body = load_config(BASE).model_dump(mode="json")
    for name, override in sections.items():
        merged = copy.deepcopy(body[name])
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        body[name] = merged
    return MarlinConfig.model_validate(body)


def _movement(**movement: Any) -> MarlinConfig:
    return _config(platform={"movement": movement})


class TestOptionsHonouredOrRefused:
    """Requirement: Options are honoured or refused"""

    def test_stationary_source_with_a_speed(self):
        with pytest.raises(ValidationError, match="stationary"):
            _config(source={"type": "stationary", "velocity_ms": 2.0})
        with pytest.raises(ValidationError, match="random_walk"):
            _config(source={"type": "random_walk"})

    def test_continuous_action_with_a_pitch(self):
        with pytest.raises(ValidationError, match="continuous"):
            _movement(type="continuous", degrees_of_freedom=3)

    def test_idealised_ocean_with_a_data_seabed(self):
        with pytest.raises(ValidationError, match="'flat', 'slope' or 'seamount'"):
            _config(ocean={"type": "idealised", "bathymetry": {"type": "gebco"}})

    def test_unregistered_name_lists_the_registered_ones(self):
        config = _config(platform={"sensor": {"type": "matched_filter"}})
        with pytest.raises(ValueError, match=r"Registered: \['roc', 'sigmoid', 'threshold'\]"):
            MarlinEnv(config)


class TestActionSpaceFollowsMovement:
    """Requirement: The action space follows the movement option"""

    def test_the_three_action_spaces(self):
        planar = MarlinEnv(_movement(type="discrete", degrees_of_freedom=2, n_directions=8))
        volumetric = MarlinEnv(
            _movement(
                type="discrete",
                degrees_of_freedom=3,
                n_directions=16,
                dive_angles_deg=[3.0, 6.0, 9.0],
            )
        )
        continuous = MarlinEnv(_movement(type="continuous", degrees_of_freedom=2))
        assert planar.action_space == spaces.Discrete(8)
        assert volumetric.action_space == spaces.Discrete(112)
        assert isinstance(continuous.action_space, spaces.Box)
        assert continuous.action_space.shape == (1,)
        assert float(continuous.action_space.low[0]) == 0.0
        assert float(continuous.action_space.high[0]) == pytest.approx(2 * np.pi)

    def test_a_continuous_step(self):
        env = MarlinEnv(_movement(type="continuous", degrees_of_freedom=2))
        env.reset(seed=0)
        before = env.platform.position.copy()
        env.step(env.action_space.sample())
        moved = env.platform.position - before
        assert np.hypot(moved[0], moved[1]) == pytest.approx(1000.0)  # 2 m/s for 500 s
        assert moved[2] == 0.0


class TestTrainingAlgorithmsMatchActionSpace:
    """Requirement: Training algorithms match the action space"""

    @staticmethod
    def _training(tmp_path: Path, algorithm: str) -> TrainingConfig:
        return TrainingConfig(
            algorithm=algorithm,
            total_timesteps=512,
            n_envs=2,
            hyperparams={"ppo_n_steps": 64, "batch_size": 64, "ppo_n_epochs": 1},
            eval={"eval_freq": 0, "n_eval_episodes": 0},
            checkpoint={"save_freq": 256, "save_dir": str(tmp_path)},
            wandb={"enabled": False},
        )

    def test_off_policy_algorithm_on_a_discrete_action_space(self, tmp_path):
        with pytest.raises(ValueError, match="SAC needs a continuous action space"):
            train(_config(), training_config=self._training(tmp_path, "SAC"), device="cpu")

    def test_unknown_algorithm_lists_the_four(self, tmp_path):
        with pytest.raises(ValueError, match="choose from"):
            train(_config(), training_config=self._training(tmp_path, "DQN"), device="cpu")

    @pytest.mark.filterwarnings("ignore")
    def test_checkpoint_cadence(self, tmp_path):
        """Two environments: steps are counted once, not once per environment."""
        train(_config(), training_config=self._training(tmp_path, "PPO"), device="cpu")
        saved = {p.name for p in tmp_path.iterdir()}
        assert {"checkpoint_256.zip", "checkpoint_512.zip", "final_model.zip"} <= saved
        assert "checkpoint_128.zip" not in saved
