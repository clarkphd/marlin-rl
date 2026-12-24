"""The search task: reach a sound source using what the sonar hears."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from marlin.core.geometry import slant_range
from marlin.tasks.base import TASKS
from marlin.tasks.composed import ComposedTask
from marlin.world import World

DEFAULT_OBSERVATION: tuple[Mapping[str, Any], ...] = (
    {"type": "position"},
    {"type": "heading"},
    {"type": "speed"},
    {"type": "domain"},
    {"type": "battery"},
    {"type": "history", "steps": 10, "detections_only": False},
)
DEFAULT_REWARD: tuple[Mapping[str, Any], ...] = (
    {"type": "step", "value": -1.0},
    {"type": "detection", "value": 1.0},
    {"type": "event", "name": "arrived", "value": 1000.0},
)


def target_ids(world: World, role: str) -> list[str]:
    targets = [p.id for p in world.platforms.values() if role in p.roles]
    if not targets:
        raise ValueError(f"the task needs a platform with the role '{role}'")
    return targets


@TASKS.register("search")
class SearchTask(ComposedTask):
    """One or more searchers must come within ``arrival_radius_m`` of a target.

    Searchers are the controllable platforms with the role ``agent_role``
    (all controllable platforms if none has it); targets are the platforms
    with ``target_role``. The episode succeeds when a searcher arrives
    (``arrival="any"``) or when every searcher has (``arrival="all"``). A
    searcher whose battery runs out is finished. Events: ``arrived``,
    ``battery_exhausted``, ``out_of_bounds``.
    """

    def __init__(
        self,
        arrival_radius_m: float = 3000.0,
        arrival: str = "any",
        observation: Sequence[Mapping[str, Any]] = DEFAULT_OBSERVATION,
        reward: Sequence[Mapping[str, Any]] = DEFAULT_REWARD,
        target_role: str = "target",
        **common: Any,
    ) -> None:
        if arrival not in ("any", "all"):
            raise ValueError("arrival is 'any' or 'all'")
        super().__init__(observation, reward, **common)
        self.arrival_radius_m = float(arrival_radius_m)
        self.arrival = arrival
        self.target_role = target_role
        self._arrived: set[str] = set()

    def begin(self, world: World) -> None:
        self._arrived = set()

    def range_to_target(self, world: World, agent: str) -> float:
        position = world.platforms[agent].state.position
        return min(
            slant_range(position, world.platforms[t].state.position)
            for t in target_ids(world, self.target_role)
        )

    def events(self, world: World, agent: str) -> dict[str, bool]:
        platform = world.platforms[agent]
        arrived = self.range_to_target(world, agent) < self.arrival_radius_m
        if arrived:
            self._arrived.add(agent)
        return {
            "arrived": arrived,
            "battery_exhausted": platform.battery_h is not None and platform.battery_h <= 0.0,
            "out_of_bounds": not world.ocean.contains(platform.state.position),
        }

    def _success(self, world: World) -> bool:
        if self.arrival == "any":
            return bool(self._arrived)
        return set(self.agents(world)) <= self._arrived

    def finished(self, world: World, agent: str, events: dict[str, bool]) -> str | None:
        if self._success(world) or events["arrived"]:
            return "arrived"
        return next((name for name, happened in events.items() if happened), None)

    def info(self, world: World, agent: str) -> dict[str, Any]:
        info = super().info(world, agent)
        info["range_to_target_m"] = self.range_to_target(world, agent)
        info["success"] = self._success(world)
        return info
