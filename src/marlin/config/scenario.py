"""Scenario files.

A scenario is a JSON document. Each part is ``{"type": name, ...}`` and is
built by the registry of its kind, so a scenario can use any registered
part, including ones from plugins. Keys that start with an underscore are
comments.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

import marlin.data.io
import marlin.localisation.particle
import marlin.localisation.policy
import marlin.ocean.gridded
import marlin.propagation.geometric
import marlin.propagation.ram
import marlin.tasks.localise
import marlin.tasks.search  # noqa: F401 - registers the search task
from marlin.acoustics.noise import NOISE
from marlin.atmosphere.wind import WINDS
from marlin.comms.modem import Modem
from marlin.comms.network import NETWORKS
from marlin.core.frame import Frame
from marlin.data.layers import LAYERS
from marlin.envs.parallel import MarlinParallelEnv
from marlin.envs.single import MarlinEnv
from marlin.localisation.base import ESTIMATORS
from marlin.ocean.base import OCEANS
from marlin.ocean.currents import CURRENTS, LayerCurrent
from marlin.platforms.actions import ACTIONS
from marlin.platforms.behaviour import BEHAVIOURS
from marlin.platforms.dynamics import DYNAMICS
from marlin.platforms.navigation import NAVIGATORS
from marlin.platforms.placement import PLACEMENTS
from marlin.platforms.platform import Platform, Tone
from marlin.propagation.service import make_propagation
from marlin.sensors.base import SENSORS
from marlin.tasks.base import TASKS
from marlin.world import World

Spec = dict[str, Any]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlatformSpec(_Strict):
    id: str
    roles: list[str] = []
    placement: Spec
    dynamics: Spec = {"type": "fixed"}
    navigator: Spec = {"type": "perfect"}
    actions: Spec | None = None
    behaviour: Spec = {"type": "hold"}
    sensors: dict[str, Spec] = {}
    tones: list[Tone] = []
    modem: Modem | None = None
    estimators: dict[str, Spec] = {}
    report_sensor: str | None = None
    report_interval: int = Field(default=1, ge=0)  # 0: the policy chooses when to transmit
    report_phase: int = Field(default=0, ge=0)
    #: Pass on the newest report heard from every other platform with each of its own.
    relays: bool = False
    target_strength_db: float | None = None
    magnetic_moment_a_m2: tuple[float, float, float] | None = None
    endurance_h: float | None = Field(default=None, gt=0)


class FrameSpec(_Strict):
    lon_min: float
    lat_min: float
    lon_max: float
    lat_max: float


class Scenario(_Strict):
    """The whole of a scenario file."""

    time_step_s: float = Field(default=60.0, gt=0)
    confine: bool = True
    #: Geographic box of the domain; needed only for data given in longitude and latitude.
    frame: FrameSpec | None = None
    ocean: Spec = {"type": "idealised"}
    #: Sound speed profiles to draw from, one per episode, each in the form the
    #: ocean's ``sound_speed`` takes. Batched environment only; elsewhere the
    #: ocean's own profile is used.
    sound_speed_profiles: list[Any] = []
    #: ``{"east": layer name, "north": layer name}`` to drive the current from data layers.
    current: Spec | None = None
    wind: Spec = {"type": "calm"}
    layers: dict[str, Spec] = {}
    propagation: Spec = {"model": {"type": "spherical"}, "mode": "per_path"}
    noise: Spec = {"type": "constant", "level_db": 90.0}
    #: How platforms exchange messages; leave out for no communication.
    network: Spec | None = None
    platforms: list[PlatformSpec]
    task: Spec = {"type": "search"}


def _strip_comments(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _strip_comments(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_strip_comments(v) for v in value]
    return value


def override(source: str | Path | Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    """The scenario as a dictionary, with values replaced by dotted path.

    ``{"network.model.frequencies": 1, "platforms.0.endurance_h": 24}``
    changes one value each; numbers in a path index lists.
    """
    if not isinstance(source, Mapping):
        source = json.loads(Path(source).read_text())
    scenario: dict[str, Any] = json.loads(json.dumps(source))
    for path, value in changes.items():
        *parents, last = path.split(".")
        at: Any = scenario
        try:
            for key in parents:
                at = at[int(key)] if isinstance(at, list) else at[key]
            if isinstance(at, list):
                at[int(last)] = value
            else:
                at[last] = value
        except (KeyError, IndexError, TypeError, ValueError):
            raise ValueError(f"the scenario has no '{path}' to change") from None
    return scenario


def load_scenario(source: str | Path | Mapping[str, Any] | Scenario) -> Scenario:
    """Read a scenario from a file path, a dictionary or pass one through."""
    if isinstance(source, Scenario):
        return source
    if not isinstance(source, Mapping):
        source = json.loads(Path(source).read_text())
    if "platform" in source and "platforms" not in source:
        raise ValueError(
            "this is a configuration file of MARLIN 3, the version of the published papers. Run it "
            "with `python papers/reproduce.py try FILE` (papers/DATA.md). MARLIN 4 reads scenarios "
            "such as examples/scenarios/search_deep_water.json"
        )
    return Scenario.model_validate(_strip_comments(source))


def build_world(scenario: Scenario) -> World:
    frame = None if scenario.frame is None else Frame(**scenario.frame.model_dump())
    layers = {name: LAYERS.create(spec, frame=frame) for name, spec in scenario.layers.items()}
    ocean = OCEANS.create(scenario.ocean, frame=frame, layers=layers)
    if scenario.current is not None:
        spec = dict(scenario.current)
        if "east" in spec and "north" in spec and "type" not in spec:
            ocean.current = LayerCurrent(layers[spec["east"]], layers[spec["north"]])
        else:
            ocean.current = CURRENTS.create(spec)
    platforms = [
        Platform(
            id=p.id,
            roles=tuple(p.roles),
            placement=PLACEMENTS.create(p.placement),
            dynamics=DYNAMICS.create(p.dynamics),
            navigator=NAVIGATORS.create(p.navigator),
            actions=None if p.actions is None else ACTIONS.create(p.actions),
            behaviour=BEHAVIOURS.create(p.behaviour),
            sensors={name: SENSORS.create(spec) for name, spec in p.sensors.items()},
            tones=list(p.tones),
            modem=p.modem,
            estimators={name: ESTIMATORS.create(spec) for name, spec in p.estimators.items()},
            report_sensor=p.report_sensor,
            report_interval=p.report_interval,
            report_phase=p.report_phase,
            relays=p.relays,
            target_strength_db=p.target_strength_db,
            magnetic_moment_a_m2=p.magnetic_moment_a_m2,
            endurance_h=p.endurance_h,
        )
        for p in scenario.platforms
    ]
    return World(
        ocean=ocean,
        propagation=make_propagation(scenario.propagation, ocean),
        noise=NOISE.create(scenario.noise),
        platforms=platforms,
        wind=WINDS.create(scenario.wind),
        time_step_s=scenario.time_step_s,
        confine=scenario.confine,
        layers=layers,
        network=None if scenario.network is None else NETWORKS.create(scenario.network),
    )


def make(source: str | Path | Mapping[str, Any] | Scenario) -> MarlinParallelEnv:
    """Build the multi-agent environment for a scenario."""
    from marlin.realism import audit

    scenario = load_scenario(source)
    world, task = build_world(scenario), TASKS.create(scenario.task)
    audit(world, task).warn()
    return MarlinParallelEnv(world, task)


def make_single(source: str | Path | Mapping[str, Any] | Scenario) -> MarlinEnv:
    """Build the Gymnasium environment for a scenario with one agent."""
    return MarlinEnv(make(source))
