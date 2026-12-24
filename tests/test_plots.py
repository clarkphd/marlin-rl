"""The commands that draw: each writes a picture a viewer can open."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from marlin.cli import main

pytest.importorskip("matplotlib")
SCENARIO = str(Path(__file__).parents[1] / "examples" / "scenarios" / "two_auv_localisation.json")


def run(*arguments: str) -> str:
    result = CliRunner().invoke(main, list(arguments), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_animate_writes_a_moving_picture(tmp_path: Path) -> None:
    from PIL import Image

    out = tmp_path / "search.gif"
    said = run("animate", SCENARIO, "--policy", "greedy", "--every", "20", "--out", str(out))
    assert "succeeded" in said or "did not succeed" in said
    with Image.open(out) as picture:
        assert getattr(picture, "n_frames", 1) > 1


def test_evaluate_draws_the_phases(tmp_path: Path) -> None:
    out, numbers = tmp_path / "phases.png", tmp_path / "results.json"
    run(
        "evaluate", SCENARIO, "--policy", "greedy", "--episodes", "4",
        "--plot", str(out), "--out", str(numbers),
    )  # fmt: skip
    assert out.read_bytes().startswith(b"\x89PNG")
    result = json.loads(numbers.read_text())["greedy"]
    assert len(result["traces"]) == 4 and 0.0 <= result["success"] <= 1.0


def test_curves_draws_a_run_too_short_for_smooth_averages(tmp_path: Path) -> None:
    keys = ("episode_success", "episode_length", "episode_localisation_error_m")
    rows = [{"steps": n, "episodes": n, **dict.fromkeys(keys, 1.0)} for n in (100, 200)]
    (tmp_path / "progress.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    out = tmp_path / "training.png"
    run("curves", str(tmp_path), "--out", str(out))
    assert out.read_bytes().startswith(b"\x89PNG")
