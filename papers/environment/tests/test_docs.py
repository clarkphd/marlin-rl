"""The documentation says what the code does.

Every command, path, import, keyword argument and configuration fragment in
the README, the user guide and the experiments README is checked against the
code, so a renamed command or option fails here rather than in a reader's
terminal. Nothing is trained or solved: the examples themselves are run by
``tests/test_options.py``, ``tests/test_cli.py`` and the example scripts.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest

from marlin.cli.main import app
from marlin.config.loader import load_config, load_training_config
from marlin.config.schema import MarlinConfig, TrainingConfig

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(
    [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "experiments" / "paper_a" / "README.md",
        *(ROOT / "docs").rglob("*.md"),
    ]
)
_FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```\s*$", re.S | re.M)
_PLACEHOLDER = re.compile(r"<[\w-]+>|/path/to/")


def _blocks(language: str) -> list[Any]:
    """Every fenced block of ``language``, as a pytest parameter named by its page."""
    found = []
    for page in PAGES:
        blocks = [body for lang, body in _FENCE.findall(page.read_text()) if lang == language]
        for i, body in enumerate(blocks):
            found.append(pytest.param(page, body, id=f"{page.relative_to(ROOT)}#{i}"))
    return found


def _commands() -> list[Any]:
    """Every command line in a shell block, continuation lines joined."""
    found = []
    for parameter in _blocks("bash"):
        page, body = parameter.values
        for line in body.replace("\\\n", " ").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                found.append(pytest.param(page, line, id=f"{page.relative_to(ROOT)}: {line[:60]}"))
    return found


def _words(line: str) -> list[str]:
    """The words of the first command on a line, without comment or redirection."""
    words = shlex.split(line, comments=True)
    for stop in ("&&", "||", "|", ">", ">/dev/null"):
        if stop in words:
            words = words[: words.index(stop)]
    return words


def _options(words: list[str]) -> list[str]:
    return [w.split("=")[0] for w in words if w.startswith("-") and not _is_number(w)]


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


def _check_repository_paths(words: list[str]) -> None:
    for word in words:
        is_file = word.endswith((".json", ".py", ".md"))
        if is_file and word.startswith(("examples/", "experiments/")):
            assert (ROOT / word).exists(), f"{word} is not in the repository"


# ── Shell commands ─────────────────────────────────────────────────────


@pytest.mark.parametrize(("page", "line"), _commands())
def test_documented_command_exists(page, line):
    if _PLACEHOLDER.search(line):
        pytest.skip("a template, not a command to type")
    words = _words(line)
    _check_repository_paths(words)

    if words[0] == "marlin":
        assert words[1] in app.commands, f"`marlin {words[1]}` is not a command"
        parameters = app.commands[words[1]].params
        known = {opt for p in parameters for opt in (*p.opts, *p.secondary_opts)}
        assert set(_options(words[2:])) <= known

    elif words[:3] == ["python", "-m", "experiments.paper_a"]:
        from experiments.paper_a.registry import STEPS

        assert words[3] in {"list", "status", "run", "run-all", "train", "manifest"}
        if words[3] == "run":
            assert words[4] in {s.name for s in STEPS}, f"{words[4]} is not a step"
        if words[3] == "train":
            runs = {p.stem for p in (ROOT / "experiments/paper_a/training/configs").glob("*.json")}
            assert words[4] in runs, f"{words[4]} has no training configuration"

    elif words[0] == "python" and words[1].endswith(".py"):
        script = ROOT / words[1]
        assert script.exists(), f"{words[1]} is not in the repository"
        source = script.read_text()
        for option in _options(words[2:]):
            assert f'"{option}"' in source, f"{words[1]} has no option {option}"

    elif words[:2] == ["python", "-m"]:
        importlib.import_module(words[2])

    elif words[0] == "make":
        targets = re.findall(r"^([\w-]+):", (ROOT / "Makefile").read_text(), re.M)
        assert words[1] in targets, f"`make {words[1]}` is not a target"

    elif words[:2] == ["pip", "install"]:
        extras = re.findall(r"^(\w+) = \[", (ROOT / "pyproject.toml").read_text(), re.M)
        for word in words[2:]:
            for extra in re.findall(r"\[([\w,]+)\]", word):
                assert set(extra.split(",")) <= set(extras), f"no such extra in {word}"

    elif words[0] == "pytest":
        for word in words[1:]:
            if word.startswith("tests/"):
                assert (ROOT / word.split("::")[0]).exists()


def test_the_commands_cover_the_command_line():
    """Each ``marlin`` command is shown somewhere in the documentation."""
    shown = {_words(p.values[1])[1] for p in _commands() if p.values[1].startswith("marlin ")}
    assert shown >= set(app.commands) - {"curriculum", "dashboard"}
    text = "\n".join(page.read_text() for page in PAGES)
    assert "marlin curriculum" in text and "marlin dashboard" in text


# ── Python blocks ──────────────────────────────────────────────────────


def _imported(tree: ast.AST) -> dict[str, Any]:
    """The objects a block imports from ``marlin`` or ``experiments``, by local name."""
    objects: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] not in ("marlin", "experiments"):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module} has no {alias.name}"
                objects[alias.asname or alias.name] = getattr(module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in ("marlin", "experiments"):
                    importlib.import_module(alias.name)
    return objects


@pytest.mark.parametrize(("page", "body"), _blocks("python"))
def test_python_block_matches_the_library(page, body):
    """It compiles, its imports exist, and its keyword arguments are real ones."""
    tree = ast.parse(body)
    objects = _imported(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        target = objects.get(node.func.id)
        if target is None:
            continue
        parameters = inspect.signature(target).parameters
        if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            continue
        for keyword in node.keywords:
            assert keyword.arg is None or keyword.arg in parameters, (
                f"{node.func.id}() has no argument '{keyword.arg}'"
            )


# ── Configuration blocks and files ─────────────────────────────────────


def _merged(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merged(out[key], value)
        else:
            out[key] = value
    return out


@pytest.mark.parametrize(("page", "body"), _blocks("json"))
def test_json_block_is_a_valid_configuration(page, body):
    """Each block validates, alone or laid over an example configuration."""
    block = json.loads(body)
    if set(block) <= set(TrainingConfig.model_fields):
        TrainingConfig.model_validate(block)
        return
    assert set(block) <= set(MarlinConfig.model_fields), "neither kind of configuration"
    # The parabolic-equation solver needs a domain deeper than the seabed.
    solver = block.get("propagation", {}).get("model", "spherical")
    example = "minimal.json" if solver == "spherical" else "munk_pyram.json"
    base = load_config(ROOT / "examples" / "configs" / example).model_dump(mode="json")
    if "reward" in block:  # a reward block replaces the reward, it does not add to it
        base.pop("reward")
    MarlinConfig.model_validate(_merged(base, block))


@pytest.mark.parametrize(
    "path", sorted((ROOT / "examples" / "configs").glob("*.json")), ids=lambda p: p.name
)
def test_example_configuration_loads(path):
    if not path.name.startswith("training_"):
        assert load_config(path).source.frequency_hz > 0
        return
    training = load_training_config(path)
    assert training.total_timesteps > 0
    task = load_config(path.parent / "search_task.json").model_dump(mode="json")
    for stage in training.curriculum.stages:  # each stage is a valid environment
        MarlinConfig.model_validate(_merged(task, stage.env_overrides))


def test_every_example_is_mentioned():
    """No example script or configuration is left for the reader to discover."""
    text = "\n".join(page.read_text() for page in PAGES)
    examples = [*(ROOT / "examples").glob("*.py"), *(ROOT / "examples/configs").glob("*.json")]
    missing = [str(p.relative_to(ROOT)) for p in examples if p.name not in text]
    assert not missing, f"not mentioned in the documentation: {missing}"
