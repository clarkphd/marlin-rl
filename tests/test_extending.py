"""The example plugin, the scenario overrides and the standalone field command."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from conftest import SCENARIOS, search_scenario
from marlin.cli import main
from marlin.config import make_single, override
from marlin.ocean.idealised import IdealisedOcean
from marlin.propagation.base import MODELS

PLUGIN = Path(__file__).parents[1] / "examples" / "plugin"


@pytest.fixture(scope="module", autouse=True)
def example_plugin() -> None:
    """Register the example's parts, as an installed plugin does on import."""
    if "surface_image" in MODELS.names():
        return
    source = PLUGIN / "src" / "marlin_example_plugin.py"
    spec = importlib.util.spec_from_file_location("marlin_example_plugin", source)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_the_example_plugin_drives_a_scenario() -> None:
    env = make_single(PLUGIN / "scenario.json")
    env.reset(seed=0)
    seen = set()
    for action in [1] * 10:
        *_, info = env.step(action)
        seen.add(info["reward_terms"]["stay_deep"])
    assert env.world.propagation.model.name == "surface_image"
    assert seen <= {0.0, 0.1} and 0.1 in seen


def test_the_example_model_follows_the_lloyd_mirror() -> None:
    model = MODELS.create("surface_image")
    # Far away the loss tends to 40 log10(r) - 20 log10(2 k zs zr).
    k, r, zs, zr = 2 * np.pi * 50.0 / 1500.0, 2e5, 20.0, 30.0
    far = 40 * np.log10(r) - 20 * np.log10(2 * k * zs * zr)
    assert model.point_loss(r, zs, zr, 50.0) == pytest.approx(far, abs=0.01)
    ocean = IdealisedOcean(10.0, 10.0, 1000.0, sound_speed="isovelocity")
    field = model.solve(ocean.section((0, 0), (1e4, 0), 50.0), 50.0, zs)
    assert field.loss_at(5000.0, 100.0) == pytest.approx(
        model.point_loss(5000.0, zs, 100.0, 50.0), abs=0.2
    )


def test_override_changes_one_value_and_refuses_unknown_places() -> None:
    scenario = search_scenario()
    changed = override(scenario, {"platforms.1.endurance_h": 5, "ocean.x_km": 20.0})
    assert changed["platforms"][1]["endurance_h"] == 5 and changed["ocean"]["x_km"] == 20.0
    assert scenario["platforms"][1]["endurance_h"] == 120.0
    with pytest.raises(ValueError, match=r"platforms\.7\.id"):
        override(scenario, {"platforms.7.id": "x"})


def test_check_takes_overrides() -> None:
    path = str(SCENARIOS / "search_deep_water.json")
    run = CliRunner().invoke(main, ["check", path, "--steps", "2", "--set", "time_step_s=100"])
    assert run.exit_code == 0 and json.loads(run.stdout)["steps_run"] == 2
    assert CliRunner().invoke(main, ["check", path, "--set", "time_step_s"]).exit_code == 2


def test_field_writes_the_loss_of_a_section(tmp_path: Path) -> None:
    path, out = str(SCENARIOS / "search_deep_water.json"), tmp_path / "loss.npz"
    options = ["--from", "0", "0", "--to", "30", "40", "--spacing", "500", "--source-depth", "500"]
    run = CliRunner().invoke(main, ["field", path, "--out", str(out), *options])
    assert run.exit_code == 0, run.output
    data = np.load(out)
    assert data["range_m"][-1] == pytest.approx(50000.0)
    assert data["loss_db"].shape == (data["range_m"].size, data["depth_m"].size)
    at = data["loss_db"][-1, np.searchsorted(data["depth_m"], 500.0)]
    assert at == pytest.approx(20 * np.log10(50000.0), abs=1e-6)
    outside = CliRunner().invoke(main, ["field", path, "--out", str(out), "--to", "90", "0"])
    assert outside.exit_code == 2 and "leaves the domain" in outside.output


def test_field_draws_a_figure(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "loss.png"
    path = str(SCENARIOS / "search_deep_water.json")
    run = CliRunner().invoke(main, ["field", path, "--out", str(out), "--spacing", "500"])
    assert run.exit_code == 0, run.output
    assert out.stat().st_size > 10_000
