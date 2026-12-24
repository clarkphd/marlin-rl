"""The localisation task: find out where a source is, without going to it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.core.geometry import horizontal_range
from marlin.localisation.base import Estimator
from marlin.tasks.base import TASKS, AgentView
from marlin.tasks.composed import ComposedTask
from marlin.tasks.observations import OBSERVATIONS, ObservationTerm, scale
from marlin.tasks.rewards import REWARDS, RewardTerm
from marlin.tasks.search import target_ids
from marlin.world import World

DEFAULT_OBSERVATION: tuple[Mapping[str, Any], ...] = (
    {"type": "position"},
    {"type": "heading", "encoding": "sincos"},
    {"type": "snr"},
    {"type": "estimate"},
    {"type": "reports", "count": 1},
    {"type": "history", "steps": 8},
)
DEFAULT_REWARD: tuple[Mapping[str, Any], ...] = (
    {"type": "localisation_gain", "scale_m": 1000.0},
    {"type": "event", "name": "success", "value": 10.0},
    {"type": "step", "value": -0.05},
)


def _estimator(view: AgentView, name: str) -> Estimator:
    try:
        return view.platform.estimators[name]
    except KeyError:
        raise ValueError(f"{view.agent} has no estimator named '{name}'") from None


def localisation_error_m(world: World, agent: str, estimator: str, target_role: str) -> float:
    """Horizontal distance from the agent's estimate to the nearest true target."""
    mean = world.platforms[agent].estimators[estimator].mean
    return min(
        horizontal_range(mean, world.platforms[t].state.position)
        for t in target_ids(world, target_role)
    )


@OBSERVATIONS.register("own_estimate")
class OwnEstimate(ObservationTerm):
    """Where the agent last placed the target, as an offset from itself.

    ``[dx, dy]`` from the platform's estimated position to the estimate it
    gave at the previous step, scaled so ``+-range_m`` maps to 0..1. For a
    policy that gives the estimate itself, this feeds its own answer back
    to it, so that steering towards the estimate is a simple thing to learn.
    """

    size = 2

    def __init__(self, estimator: str = "tracker", range_m: float = 50_000.0) -> None:
        self.estimator, self.range_m = estimator, float(range_m)

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        mean = view.platform.estimators[self.estimator].mean
        offset = mean[:2] - view.platform.navigator.position[:2]
        return np.asarray(scale(offset, -self.range_m, self.range_m))


@OBSERVATIONS.register("estimate")
class Estimate(ObservationTerm):
    """The on-board tracker's belief: offset to its mean, and its spread.

    ``[dx, dy]`` from the platform's estimated position to the tracker's
    mean, scaled so ``+-range_m`` maps to 0..1, then the belief's spread
    scaled by ``range_m``.
    """

    size = 3

    def __init__(self, estimator: str = "tracker", range_m: float = 50_000.0) -> None:
        self.estimator, self.range_m = estimator, float(range_m)

    def __call__(self, view: AgentView) -> np.ndarray:
        tracker = _estimator(view, self.estimator)
        offset = tracker.mean[:2] - view.platform.navigator.position[:2]
        return np.concatenate(
            [
                scale(offset, -self.range_m, self.range_m),
                scale([tracker.spread_m], 0.0, self.range_m),
            ]
        )


@OBSERVATIONS.register("belief_map")
class BeliefMap(ObservationTerm):
    """Where the tracker puts the target, as probability by bearing and range.

    The plane around the platform's estimated position is cut into
    ``n_bearings`` sectors (the first starts at west and they run
    anticlockwise) and into range bands at ``range_edges_km``, with a last
    band beyond the largest edge. Each value is the probability that the
    target is in that cell; the values sum to one. A mean and a spread
    cannot describe a belief shaped like a ring or split into several
    patches; this can.
    """

    def __init__(
        self,
        estimator: str = "tracker",
        n_bearings: int = 8,
        range_edges_km: Sequence[float] = (5.0, 20.0),
    ) -> None:
        self.estimator, self.n_bearings = estimator, int(n_bearings)
        self.edges_m = np.asarray(range_edges_km, dtype=float) * 1000.0
        self.n_bands = self.edges_m.size + 1
        self.size = self.n_bearings * self.n_bands

    def cells(self, dx: Any, dy: Any) -> Any:
        """Cell index of each offset ``(dx, dy)`` from the platform."""
        sector = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * self.n_bearings).astype(np.int64)
        band = np.searchsorted(self.edges_m, np.hypot(dx, dy), side="right")
        return np.minimum(sector, self.n_bearings - 1) * self.n_bands + band

    def __call__(self, view: AgentView) -> np.ndarray:
        points, weights = _estimator(view, self.estimator).samples()
        own = view.platform.navigator.position
        cells = self.cells(points[:, 0] - own[0], points[:, 1] - own[1])
        return np.bincount(cells, weights=weights, minlength=self.size)


@OBSERVATIONS.register("reports")
class Reports(ObservationTerm):
    """What teammates last reported over the network.

    For each of ``count`` teammates (in id order): the offset ``[dx, dy]``
    to the position it reported, the SNR it reported (``low_db`` when it
    reported no detection) and the age of the report. A teammate never
    heard from gives zero offset (0.5), zero SNR and age 1. Nothing here
    bypasses the network: if packets are lost the values go stale.
    """

    def __init__(
        self,
        count: int = 1,
        range_m: float = 50_000.0,
        low_db: float = 0.0,
        high_db: float = 30.0,
        max_age_s: float = 3600.0,
        estimates: bool = False,
    ) -> None:
        self.count, self.range_m = int(count), float(range_m)
        self.low_db, self.high_db, self.max_age_s = float(low_db), float(high_db), float(max_age_s)
        #: Also give the offset to the target position each teammate reported.
        self.estimates = bool(estimates)
        self.width = 6 if self.estimates else 4
        self.size = self.width * self.count
        self._last: dict[str, dict[str, dict[str, Any]]] = {}

    def __call__(self, view: AgentView) -> np.ndarray:
        if view.world.step_count == 0:
            self._last[view.agent] = {}
        last = self._last.setdefault(view.agent, {})
        for news in view.world.news[view.agent]:
            if news.payload.get("kind") == "measurement":
                last[news.origin] = news.payload
        own = view.platform.navigator.position
        teammates = sorted(
            p.id for p in view.world.platforms.values() if p.controlled and p.id != view.agent
        )
        out = np.tile([0.5, 0.5, 0.0, 1.0], (self.count, 1))
        for row, teammate in zip(out, teammates, strict=False):
            payload = last.get(teammate)
            if payload is None:
                continue
            offset = np.asarray(payload["position"][:2]) - own[:2]
            row[:2] = scale(offset, -self.range_m, self.range_m)
            snr = payload["snr_db"] if payload.get("detected", True) else self.low_db
            row[2] = scale(snr, self.low_db, self.high_db)
            row[3] = scale(view.world.time_s - payload["time_s"], 0.0, self.max_age_s)
        return out.ravel()


@REWARDS.register("localisation_error")
class LocalisationError(RewardTerm):
    """Minus the localisation error over ``scale_m``, every step."""

    def __init__(
        self, scale_m: float = 1000.0, estimator: str = "tracker", target_role: str = "target"
    ) -> None:
        self.scale_m, self.estimator, self.target_role = float(scale_m), estimator, target_role

    def __call__(self, view: AgentView) -> float:
        error = localisation_error_m(view.world, view.agent, self.estimator, self.target_role)
        return -error / self.scale_m


@REWARDS.register("localisation_gain")
class LocalisationGain(RewardTerm):
    """The fall in localisation error since the previous step, over ``scale_m``.

    Summed over an episode this is the total improvement of the estimate,
    so it rewards measurements that sharpen the estimate and charges for
    ones that mislead it.
    """

    def __init__(
        self,
        scale_m: float = 1000.0,
        estimator: str = "tracker",
        target_role: str = "target",
        log: bool = False,
    ) -> None:
        self.scale_m, self.estimator, self.target_role = float(scale_m), estimator, target_role
        #: Pay for each tenfold fall in error instead of each ``scale_m``, so that
        #: going from 100 m to 10 m is worth as much as from 10 km to 1 km.
        self.log = bool(log)
        self._previous: dict[str, float] = {}

    def _error(self, view: AgentView) -> float:
        return localisation_error_m(view.world, view.agent, self.estimator, self.target_role)

    def reset(self, view: AgentView) -> None:
        self._previous[view.agent] = self._error(view)

    def __call__(self, view: AgentView) -> float:
        error = self._error(view)
        previous = self._previous[view.agent]
        self._previous[view.agent] = error
        if self.log:
            return float(np.log10(max(previous, 1.0) / max(error, 1.0)))
        return (previous - error) / self.scale_m


@REWARDS.register("own_position_gain")
class OwnPositionGain(RewardTerm):
    """The fall in the error of the agent's own position since the previous step.

    The position scored is the agent's dead reckoning corrected by what it
    has learnt from ranges to its teammates: the average of the team's
    charts as the agent knows them. Dead reckoning alone only gets worse,
    so the term charges for drift and pays for exchanges that hold the
    team's charts together. Over ``scale_m``, or with ``log`` per tenfold
    fall. Runs on the batched environment.
    """

    def __init__(self, scale_m: float = 1000.0, log: bool = False) -> None:
        self.scale_m, self.log = float(scale_m), bool(log)

    def __call__(self, view: AgentView) -> float:
        raise NotImplementedError("own_position_gain runs on the batched environment only")


@REWARDS.register("standoff")
class Standoff(RewardTerm):
    """A charge for every step spent closer than ``distance_m`` to a target."""

    def __init__(
        self, distance_m: float = 2000.0, value: float = -1.0, target_role: str = "target"
    ) -> None:
        self.distance_m, self.value, self.target_role = float(distance_m), float(value), target_role

    def __call__(self, view: AgentView) -> float:
        position = view.platform.state.position
        nearest = min(
            horizontal_range(position, view.world.platforms[t].state.position)
            for t in target_ids(view.world, self.target_role)
        )
        return self.value if nearest < self.distance_m else 0.0


@TASKS.register("localise")
class LocaliseTask(ComposedTask):
    """Agents are scored on how well their trackers place the target.

    Each agent carries an estimator named ``estimator``. The event
    ``localised`` fires for an agent when its estimate is within
    ``error_tolerance_m`` of the target and its belief has tightened to a
    spread below ``spread_tolerance_m``; when that has held for
    ``hold_steps`` consecutive steps for every agent the episode ends in
    success and the event ``success`` fires once for every agent. There is
    no reward for approaching the target; add the
    ``standoff`` term to charge for it.
    """

    def __init__(
        self,
        error_tolerance_m: float = 500.0,
        spread_tolerance_m: float = 1000.0,
        hold_steps: int = 5,
        estimator: str = "tracker",
        target_role: str = "target",
        arrival_radius_m: float | None = None,
        frame: str = "absolute",
        observation: Sequence[Mapping[str, Any]] = DEFAULT_OBSERVATION,
        reward: Sequence[Mapping[str, Any]] = DEFAULT_REWARD,
        **common: Any,
    ) -> None:
        super().__init__(observation, reward, **common)
        #: When set, the episode succeeds as a search does: when any agent
        #: comes within this distance of a target.
        self.arrival_radius_m = None if arrival_radius_m is None else float(arrival_radius_m)
        if frame not in ("absolute", "relative"):
            raise ValueError("frame is 'absolute' or 'relative'")
        #: 'absolute' scores the estimate as a position on the chart. 'relative'
        #: scores where the agent places the target relative to itself: the error
        #: of (estimate minus own estimated position) against (target minus own
        #: true position). A navigation error shared by both does not count.
        #: Runs on the batched environment.
        self.frame = frame
        self.error_tolerance_m = float(error_tolerance_m)
        self.spread_tolerance_m = float(spread_tolerance_m)
        self.hold_steps = int(hold_steps)
        self.estimator = estimator
        self.target_role = target_role
        self._held: dict[str, int] = {}

    def begin(self, world: World) -> None:
        if self.frame != "absolute":
            raise NotImplementedError("frame 'relative' runs on the batched environment only")
        self._held = dict.fromkeys(self.agents(world), 0)

    def error_m(self, world: World, agent: str) -> float:
        return localisation_error_m(world, agent, self.estimator, self.target_role)

    def events(self, world: World, agent: str) -> dict[str, bool]:
        platform = world.platforms[agent]
        tracker = platform.estimators[self.estimator]
        localised = (
            self.error_m(world, agent) < self.error_tolerance_m
            and tracker.spread_m < self.spread_tolerance_m
        )
        self._held[agent] = self._held[agent] + 1 if localised else 0
        return {
            "localised": localised,
            "battery_exhausted": platform.battery_h is not None and platform.battery_h <= 0.0,
        }

    def _succeeded(self, world: World) -> bool:
        if self.arrival_radius_m is None:
            return all(count >= self.hold_steps for count in self._held.values())
        targets = [world.platforms[t].state.position for t in target_ids(world, self.target_role)]
        return any(
            float(np.linalg.norm(world.platforms[a].state.position - t)) < self.arrival_radius_m
            for a in self._held
            for t in targets
        )

    def team_events(self, world: World, events: dict[str, dict[str, bool]]) -> None:
        success = self._succeeded(world)
        for agent_events in events.values():
            agent_events["success"] = success

    def finished(self, world: World, agent: str, events: dict[str, bool]) -> str | None:
        if events.get("success", False):
            return "arrived" if self.arrival_radius_m is not None else "localised"
        return "battery_exhausted" if events["battery_exhausted"] else None

    def info(self, world: World, agent: str) -> dict[str, Any]:
        info = super().info(world, agent)
        tracker = world.platforms[agent].estimators[self.estimator]
        info["localisation_error_m"] = self.error_m(world, agent)
        info["belief_spread_m"] = tracker.spread_m
        info["success"] = self._succeeded(world)
        if world.network is not None:
            info["messages"] = {
                "sent": world.network.sent,
                "delivered": world.network.delivered,
                "lost": world.network.lost,
            }
        return info


@OBSERVATIONS.register("tracks")
class Tracks(ObservationTerm):
    """One track per monitored line: is a source there, and where.

    For each line: the probability that a source exists on it, the offset
    ``[dx, dy]`` from the platform to the track's mean, the track's spread,
    and the platform's own signal-to-noise ratio on that line (``low_db``
    without a detection).
    """

    def __init__(
        self, lines: int = 3, range_m: float = 50_000.0, low_db: float = 0.0, high_db: float = 30.0
    ) -> None:
        self.lines, self.range_m = int(lines), float(range_m)
        self.low_db, self.high_db = float(low_db), float(high_db)
        self.size = 5 * self.lines

    def __call__(self, view: AgentView) -> np.ndarray:
        raise NotImplementedError("the 'tracks' term runs on the batched environment only")


@TASKS.register("localise_many")
class LocaliseManyTask(LocaliseTask):
    """Find how many sources there are and where each one is.

    The sonar watches the lines ``lines_hz``. Each source sounds on one of
    them and is present in an episode with probability
    ``presence_probability``; a line may have no source at all. On every
    line, at every step, the sonar raises a false detection with
    probability ``false_alarm_probability``. Each agent keeps one tracker
    per line that also weighs whether a source exists there, and declares
    a track where that probability passes one half.

    The error is the optimal sub-pattern assignment distance of Schuhmacher,
    Vo and Vo (IEEE Trans. Signal Process. 56, 2008) of order 1 between the
    declared tracks and the sources present: tracks and sources are paired
    to give the smallest total distance, each distance is capped at
    ``cutoff_m``, each missing or surplus track costs ``cutoff_m``, and the
    total is divided by the larger of the two counts. It falls only when
    both the number of tracks and their positions are right.

    Runs on the batched environment.
    """

    def __init__(
        self,
        lines_hz: Sequence[float] = (200.0, 300.0, 400.0),
        presence_probability: float = 0.75,
        false_alarm_probability: float = 0.02,
        cutoff_m: float = 5000.0,
        **common: Any,
    ) -> None:
        super().__init__(**common)
        self.lines_hz = [float(f) for f in lines_hz]
        self.presence_probability = float(presence_probability)
        self.false_alarm_probability = float(false_alarm_probability)
        self.cutoff_m = float(cutoff_m)

    def begin(self, world: World) -> None:
        raise NotImplementedError("'localise_many' runs on the batched environment only")
