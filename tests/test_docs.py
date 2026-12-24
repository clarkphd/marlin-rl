"""The front page and the settings page stay true to the code."""

import contextlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from marlin.config import make, override

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
FIRST = ROOT / "examples" / "scenarios" / "first_search.json"


def test_settings_page_matches_the_code():
    spec = importlib.util.spec_from_file_location("list_settings", ROOT / "tools/list_settings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PAGE.read_text() == module.page(), "run python tools/list_settings.py"


def test_readme_shows_the_file_itself():
    shown = re.search(r"```json\n(\{.*?\n\})\n```", README, re.S).group(1)
    assert shown == FIRST.read_text().rstrip()


def _changes():
    table = README.split("| Change | `--set` |")[1].split("\n\n")[0]
    return [change.strip("'") for change in re.findall(r"\| `([^`]+)` \|\n", table + "\n")]


def test_the_readme_has_changes_to_try():
    assert len(_changes()) == 7


@pytest.mark.parametrize("change", _changes())
def test_changes_in_the_readme_run(change):
    path, _, value = change.partition("=")
    with contextlib.suppress(json.JSONDecodeError):  # a plain string stays as it is
        value = json.loads(value)
    scenario = override(FIRST, {path: value})
    assert scenario != json.loads(FIRST.read_text())
    env = make(scenario)
    env.reset(seed=0)
    env.step({agent: env.action_space(agent).sample() for agent in env.agents})


def test_real_site_of_the_readme_runs(monkeypatch):
    pytest.importorskip("xarray")
    monkeypatch.chdir(ROOT)  # the paths in the example start at the repository root
    site = re.search(r'```json\n("frame".*?)\n```', README, re.S).group(1)
    env = make(json.loads(FIRST.read_text()) | json.loads("{" + site + "}"))
    env.reset(seed=0)
    env.step({agent: env.action_space(agent).sample() for agent in env.agents})
