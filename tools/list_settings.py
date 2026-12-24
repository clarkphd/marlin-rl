"""Write docs/settings.md, the list of every setting of a scenario file, from the code.

python tools/list_settings.py            # rewrite the page
python tools/list_settings.py --check    # fail if the page is out of date
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from marlin.acoustics.detection import DETECTORS
from marlin.acoustics.noise import NOISE
from marlin.atmosphere.wind import WINDS
from marlin.comms.modem import Modem
from marlin.comms.network import NETWORKS
from marlin.config.scenario import FrameSpec, PlatformSpec, Scenario
from marlin.data.layers import LAYERS
from marlin.localisation.base import ESTIMATORS
from marlin.ocean.base import OCEANS
from marlin.ocean.currents import CURRENTS
from marlin.platforms.actions import ACTIONS
from marlin.platforms.behaviour import BEHAVIOURS
from marlin.platforms.dynamics import DYNAMICS
from marlin.platforms.navigation import NAVIGATORS
from marlin.platforms.placement import PLACEMENTS
from marlin.platforms.platform import Tone
from marlin.propagation.base import MODELS
from marlin.propagation.service import _MODES
from marlin.sensors.base import SENSORS
from marlin.tasks.base import TASKS
from marlin.tasks.observations import OBSERVATIONS
from marlin.tasks.rewards import REWARDS

PAGE = Path(__file__).resolve().parents[1] / "docs" / "settings.md"

INTRO = """# Every setting of a scenario file

This page is made from the code by `python tools/list_settings.py`; edit the code, not this
page. The [README](../README.md#change-a-scenario) shows a whole scenario file and how to change it.

* A part is written `{"type": "name", "setting": value}`. A setting that is left out keeps the
  default listed here; one marked **required** has none.
* A setting that a part does not have is refused, with its name.
* Units are in the names: `_m` metres, `_km` kilometres, `_s` seconds, `_h` hours, `_m_s` metres
  per second, `_deg` degrees, `_hz` hertz, `_db` decibels. Depth is positive downwards.
* A key that starts with an underscore, such as `_description`, is a comment.
* File paths are relative to the folder in which you run the command.
"""

SCENARIO = {
    "time_step_s": "Time between two decisions",
    "confine": "Keep platforms inside the domain",
    "frame": "Box of a real site, in degrees: `lon_min`, `lat_min`, `lon_max`, `lat_max`",
    "ocean": "The water and the seabed: see [Ocean](#ocean)",
    "sound_speed_profiles": "Profiles to draw from, one per episode; batched environment only",
    "current": "A [current](#current), or `east` and `north` with the names of two data layers",
    "wind": "See [Wind](#wind)",
    "layers": "Named maps read from files: see [Data layer](#data-layer)",
    "propagation": "How sound travels: see [Propagation](#propagation)",
    "noise": "Ambient noise: see [Noise](#noise)",
    "network": "How platforms exchange messages; leave out for none: see [Network](#network)",
    "platforms": "List of everything that is in the water: see [Platform](#platform)",
    "task": "The aim, the reward and the observation: see [Task](#task)",
}
PLATFORM = {
    "id": "Name of the platform",
    "roles": "What it is to the task, such as `target` or `searcher`",
    "placement": "Where it starts: see [Placement](#placement)",
    "dynamics": "How it moves: see [Dynamics](#dynamics)",
    "navigator": "How well it knows where it is: see [Navigator](#navigator)",
    "actions": "What a policy can choose; without it, no policy steers it: see [Actions](#actions)",
    "behaviour": "What a platform without a policy does: see [Behaviour](#behaviour)",
    "sensors": "Named sensors: see [Sensor](#sensor)",
    "tones": "List of tones it radiates: see [Tone](#tone)",
    "modem": "Its acoustic modem: see [Modem](#modem)",
    "estimators": "Named trackers on board: see [Tracker](#tracker)",
    "report_sensor": "Sensor whose measurements it sends to the others",
    "report_interval": "Steps between reports; 0 lets the policy choose when to send",
    "report_phase": "Step of the first report",
    "relays": "Pass on the newest report heard from every other platform",
    "target_strength_db": "Target strength",
    "magnetic_moment_a_m2": "Magnetic moment, three components",
    "endurance_h": "Hours until its battery is empty",
}
SECTIONS: tuple[tuple[str, Any, str], ...] = (
    ("Ocean", OCEANS, "`ocean`"),
    ("Current", CURRENTS, "`current`, or `current` inside the ocean"),
    ("Wind", WINDS, "`wind`"),
    ("Data layer", LAYERS, "`layers`, each under a name of your choice"),
    ("Noise", NOISE, "`noise`"),
    ("Placement", PLACEMENTS, "`placement` of a platform"),
    ("Dynamics", DYNAMICS, "`dynamics` of a platform"),
    ("Actions", ACTIONS, "`actions` of a platform"),
    ("Navigator", NAVIGATORS, "`navigator` of a platform"),
    ("Behaviour", BEHAVIOURS, "`behaviour` of a platform"),
    ("Sensor", SENSORS, "`sensors` of a platform, each under a name of your choice"),
    ("Detector", DETECTORS, "`detector` of a sensor"),
    ("Network", NETWORKS, "`network`"),
    ("Tracker", ESTIMATORS, "`estimators` of a platform, each under a name of your choice"),
    ("Task", TASKS, "`task`"),
    ("Reward", REWARDS, "`reward` of the task, a list whose values are added"),
    ("Observation", OBSERVATIONS, "`observation` of the task, a list joined in order"),
)
#: Arguments that MARLIN passes itself, never the scenario file.
SUPPLIED = {"self", "frame", "layers"}


def text_of(value: Any) -> str:
    if value is inspect.Parameter.empty or value is dataclasses.MISSING:
        return "**required**"
    if value is None:
        return "none"
    return f"`{json.dumps(value)}`"


def about(thing: Callable[..., Any]) -> str:
    """The docstring as Markdown."""
    doc = inspect.cleandoc(thing.__doc__) if thing.__doc__ else ""
    doc = re.sub(r":\w+:`~?([^`]+)`", r"``\1``", doc)
    return doc.replace("``", "`").strip()


def table(rows: Iterable[tuple[str, ...]], *head: str) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def parameters(factory: Callable[..., Any]) -> dict[str, inspect.Parameter]:
    """The arguments of a part, with those it passes on to the class it extends."""
    found: dict[str, inspect.Parameter] = {}
    for thing in factory.__mro__ if inspect.isclass(factory) else (factory,):
        if inspect.isclass(thing) and "__init__" not in thing.__dict__:
            continue
        here = inspect.signature(thing.__init__ if inspect.isclass(thing) else thing).parameters
        named = {k: p for k, p in here.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
        found = {**named, **found}
        if not any(p.kind is p.VAR_KEYWORD for p in here.values()):
            break
    return found


def arguments(factory: Callable[..., Any], supplied: set[str]) -> list[str]:
    rows = [
        (f"`{name}`", text_of(p.default))
        for name, p in parameters(factory).items()
        if name not in supplied
    ]
    return table(rows, "Setting", "Default") if rows else ["No settings."]


def fields(model: Any, meaning: dict[str, str]) -> list[str]:
    if set(meaning) != set(model.model_fields):
        raise SystemExit(f"describe {set(meaning) ^ set(model.model_fields)} in {__file__}")
    rows = []
    for name, field in model.model_fields.items():
        default = "**required**" if field.is_required() else text_of(field.default)
        rows.append((f"`{name}`", default, meaning[name]))
    return table(rows, "Setting", "Default", "Meaning")


def record(cls: Any) -> list[str]:
    rows = [(f"`{f.name}`", text_of(f.default)) for f in dataclasses.fields(cls)]
    return [about(cls), "", *table(rows, "Setting", "Default")]


def page() -> str:
    assert set(FrameSpec.model_fields) == {"lon_min", "lat_min", "lon_max", "lat_max"}
    out = [INTRO, "## The file", "", *fields(Scenario, SCENARIO), ""]
    out += ["## Platform", "", *fields(PlatformSpec, PLATFORM), ""]
    out += ["## Tone", "", *record(Tone), "", "## Modem", "", *record(Modem), ""]
    out += ["## Propagation", "", "Goes in `propagation`: a `model`, and a `mode` that says how"]
    out += ["often it is solved. The other settings depend on the mode.", ""]
    for name, mode in _MODES.items():
        out += [f'### `"mode": "{name}"`', "", about(mode), ""]
        out += [*arguments(mode, SUPPLIED | {"model", "ocean"}), ""]
    parts = [("Propagation model", MODELS, "`model` of `propagation` or of a network"), *SECTIONS]
    for title, registry, place in parts:
        out += [f"## {title}", "", f"Goes in {place}.", ""]
        for name in sorted(registry._factories):
            factory = registry._factories[name]
            if not factory.__module__.startswith("marlin."):
                continue  # a plugin's
            out += [f"### `{name}`", "", about(factory), "", *arguments(factory, SUPPLIED), ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if PAGE.read_text() != page():
            sys.exit("docs/settings.md is out of date: run python tools/list_settings.py")
    else:
        PAGE.write_text(page())


if __name__ == "__main__":
    main()
