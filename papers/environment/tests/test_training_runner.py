"""``marlin.training.runner.train``: each algorithm on the action space it takes.

Runs of a few hundred steps: these check that a run starts, counts steps,
saves what the documentation says it saves, and refuses what it cannot do.
Whether training *learns* is the business of ``tests/test_training.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from marlin.config.loader import load_config
from marlin.config.schema import MarlinConfig, TrainingConfig
from marlin.training.runner import train

pytestmark = pytest.mark.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1] / "examples" / "configs" / "minimal.json"


def _environment(movement: str) -> MarlinConfig:
    config = load_config(BASE).model_dump(mode="json")
    config["platform"]["movement"] = {"type": movement, "degrees_of_freedom": 2}
    config["termination"]["max_steps"] = 40
    return MarlinConfig.model_validate(config)


def _training(tmp_path: Path, algorithm: str, **changes) -> TrainingConfig:
    body = {
        "algorithm": algorithm,
        "total_timesteps": 512,
        "n_envs": 1,
        "hyperparams": {"ppo_n_steps": 128, "batch_size": 64, "ppo_n_epochs": 1},
        "eval": {"eval_freq": 0, "n_eval_episodes": 0},
        "checkpoint": {"save_freq": 256, "save_dir": str(tmp_path / "checkpoints")},
        "wandb": {"enabled": False},
    }
    body.update(changes)
    return TrainingConfig.model_validate(body)


@pytest.mark.parametrize(
    ("algorithm", "movement"),
    [
        ("PPO", "discrete"),
        ("PPO", "continuous"),
        ("A2C", "discrete"),
        ("A2C", "continuous"),
        ("SAC", "continuous"),
        ("TD3", "continuous"),
    ],
)
def test_algorithm_trains_on_the_action_space(tmp_path, algorithm, movement):
    model = train(
        _environment(movement),
        training_config=_training(tmp_path, algorithm),
        seed=3,
        device="cpu",
    )
    assert type(model).__name__ == algorithm
    assert model.num_timesteps >= 512
    saved = {p.name for p in (tmp_path / "checkpoints").iterdir()}
    assert {"final_model.zip", "checkpoint_256.zip", "checkpoint_512.zip"} <= saved


@pytest.mark.parametrize("algorithm", ["SAC", "TD3"])
def test_off_policy_algorithms_refuse_a_discrete_action_space(tmp_path, algorithm):
    with pytest.raises(ValueError, match="needs a continuous action space"):
        train(
            _environment("discrete"),
            training_config=_training(tmp_path, algorithm),
            seed=3,
            device="cpu",
        )


def test_an_unknown_algorithm_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown algorithm 'DQN'; choose from"):
        train(
            _environment("discrete"),
            training_config=_training(tmp_path, "DQN"),
            seed=3,
            device="cpu",
        )


def test_the_step_override_replaces_the_configured_total(tmp_path):
    model = train(
        _environment("discrete"),
        training_config=_training(tmp_path, "PPO", total_timesteps=100_000),
        seed=3,
        device="cpu",
        total_timesteps=256,
    )
    assert 256 <= model.num_timesteps < 1000


def test_evaluation_saves_the_best_model(tmp_path):
    training = _training(tmp_path, "PPO", eval={"eval_freq": 256, "n_eval_episodes": 2})
    train(_environment("discrete"), training_config=training, seed=3, device="cpu")
    assert (tmp_path / "checkpoints" / "best" / "best_model.zip").exists()


def test_the_same_seed_gives_the_same_first_rollout(tmp_path):
    """Seeding reaches the environments: two runs see the same episodes."""
    rewards = []
    for run in ("a", "b"):
        model = train(
            _environment("discrete"),
            training_config=_training(tmp_path / run, "PPO", total_timesteps=128),
            seed=11,
            device="cpu",
        )
        rewards.append([float(episode["r"]) for episode in model.ep_info_buffer])
    assert rewards[0] and rewards[0] == rewards[1]
