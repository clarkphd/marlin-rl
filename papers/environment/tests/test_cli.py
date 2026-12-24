"""The ``marlin`` command line: every command is reachable and does its job.

The commands that only read a configuration (``propagate``, ``figures``) run
on the example configurations; ``run`` and ``curriculum`` train for a few
hundred steps and are marked slow. ``download`` needs Copernicus Marine
credentials and is exercised only as far as its options.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from marlin import __version__
from marlin.cli.main import app

CONFIGS = Path(__file__).resolve().parents[1] / "examples" / "configs"
COMMANDS = ["run", "curriculum", "propagate", "download", "figures", "dashboard"]


@pytest.fixture
def cli() -> CliRunner:
    return CliRunner()


def _tiny_training(tmp_path: Path, **extra) -> Path:
    """A training configuration that finishes in seconds."""
    body = {
        "algorithm": "PPO",
        "total_timesteps": 512,
        "n_envs": 1,
        "hyperparams": {"ppo_n_steps": 128, "batch_size": 64, "ppo_n_epochs": 1},
        "eval": {"eval_freq": 0, "n_eval_episodes": 0},
        "checkpoint": {"save_freq": 256, "save_dir": str(tmp_path / "checkpoints")},
        "wandb": {"enabled": False},
        **extra,
    }
    path = tmp_path / "training.json"
    path.write_text(json.dumps(body))
    return path


def test_the_group_lists_every_command(cli):
    result = cli.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert sorted(app.commands) == sorted(COMMANDS)
    for name in COMMANDS:
        assert name in result.output


def test_version_is_the_package_version(cli):
    result = cli.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_has_help(cli, command):
    result = cli.invoke(app, [command, "--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output
    assert app.commands[command].help, f"`marlin {command}` has no description"


@pytest.mark.parametrize("command", ["run", "curriculum", "propagate", "figures"])
def test_a_missing_configuration_is_a_usage_error(cli, command, tmp_path):
    result = cli.invoke(app, [command, str(tmp_path / "absent.json")])
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_an_unknown_option_value_is_a_usage_error(cli):
    result = cli.invoke(app, ["run", str(CONFIGS / "minimal.json"), "--device", "quantum"])
    assert result.exit_code == 2
    result = cli.invoke(app, ["download", "--region", "atlantis"])
    assert result.exit_code == 2


def test_propagate_saves_the_field_as_data(cli, tmp_path):
    out = tmp_path / "field.npz"
    result = cli.invoke(app, ["propagate", str(CONFIGS / "munk_pyram.json"), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "PL at receiver" in result.output
    field = np.load(out)
    assert field["pl_grid"].shape == (field["ranges"].size, field["depths"].size)
    assert np.isfinite(field["pl_at_receiver_db"])
    assert float(field["source_depth_m"]) == 500.0
    assert float(field["frequency_hz"]) == 50.0


def test_propagate_overrides_change_the_solve(cli, tmp_path):
    out = tmp_path / "field.npz"
    arguments = ["propagate", str(CONFIGS / "minimal.json"), "-o", str(out)]
    result = cli.invoke(
        app, [*arguments, "--source-depth", "50", "--receiver-depth", "20", "--frequency", "200"]
    )
    assert result.exit_code == 0, result.output
    field = np.load(out)
    assert float(field["source_depth_m"]) == 50.0
    assert float(field["receiver_depth_m"]) == 20.0
    assert float(field["frequency_hz"]) == 200.0


def test_propagate_saves_a_plot(cli, tmp_path):
    out = tmp_path / "plots" / "field.png"
    result = cli.invoke(app, ["propagate", str(CONFIGS / "minimal.json"), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.stat().st_size > 1000


@pytest.mark.parametrize("position", ["fixed", "random"])
def test_figures_writes_the_three_figures(cli, tmp_path, position):
    config = json.loads((CONFIGS / "minimal.json").read_text())
    if position == "random":
        config["source"]["position_m"] = "random"
        config["platform"]["position_m"] = "random"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    out = tmp_path / "figures"
    result = cli.invoke(app, ["figures", str(config_path), "-o", str(out), "--format", "png"])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == ["bathymetry.png", "pl_field.png", "ssp.png"]


def test_an_invalid_configuration_names_the_field(cli, tmp_path):
    config = json.loads((CONFIGS / "minimal.json").read_text())
    config["source"]["type"] = "waypoint"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    result = cli.invoke(app, ["propagate", str(config_path), "-o", str(tmp_path / "f.npz")])
    assert result.exit_code != 0
    assert "source" in str(result.exception)


@pytest.mark.slow
def test_run_trains_and_saves_checkpoints(cli, tmp_path):
    training = _tiny_training(tmp_path)
    result = cli.invoke(
        app,
        ["run", str(CONFIGS / "minimal.json"), "-t", str(training), "--seed", "1"]
        + ["--steps", "512", "--device", "cpu"],
    )
    assert result.exit_code == 0, result.output
    saved = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert "final_model.zip" in saved
    assert "checkpoint_256.zip" in saved and "checkpoint_512.zip" in saved


@pytest.mark.slow
def test_curriculum_runs_the_stages_of_a_training_configuration(cli, tmp_path):
    stage = {
        "name": "near",
        "env_overrides": {"termination": {"max_steps": 20}},
        "timesteps": 256,
        "min_timesteps": 128,
        "eval_freq": 128,
        "n_eval_episodes": 2,
        "success_threshold": 0.0,
    }
    training = _tiny_training(tmp_path, curriculum={"enabled": True, "stages": [stage]})
    out = tmp_path / "runs"
    result = cli.invoke(
        app,
        ["curriculum", str(CONFIGS / "minimal.json"), str(training), "-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert "Running 1 stages: near" in result.output
    assert (out / "stage_0_near" / "model.zip").exists()


def test_curriculum_refuses_a_training_configuration_without_stages(cli, tmp_path):
    training = _tiny_training(tmp_path)
    result = cli.invoke(app, ["curriculum", str(CONFIGS / "minimal.json"), str(training)])
    assert result.exit_code == 1
    assert "curriculum.enabled is False" in result.output
