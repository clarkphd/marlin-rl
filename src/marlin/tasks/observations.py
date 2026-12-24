"""Observation terms: named pieces of an agent's observation vector.

An observation is the concatenation of the terms a scenario lists. Each
term states its own length and bounds, so the observation space follows
from the list. Positions and headings come from the platform's navigator:
a policy sees where the platform believes it is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.core.registry import Registry
from marlin.sensors.passive import PassiveReading
from marlin.tasks.base import AgentView

Array = NDArray[np.float32]


def scale(value: ArrayLike, low: float, high: float) -> NDArray[np.float64]:
    """Map ``[low, high]`` to ``[0, 1]``, clipping outside."""
    return np.clip((np.asarray(value, dtype=float) - low) / (high - low), 0.0, 1.0)


class ObservationTerm(ABC):
    size: int
    low: float = 0.0
    high: float = 1.0

    @property
    def privileged(self) -> str | None:
        """Why this term gives an agent something it could not know at sea, or ``None``."""
        return None

    @abstractmethod
    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        """The term's values for one agent, length ``size``."""


OBSERVATIONS: Registry[ObservationTerm] = Registry("observation term")


@OBSERVATIONS.register("position")
class Position(ObservationTerm):
    """Estimated ``[x, y, depth]``, scaled by fixed envelopes.

    With ``resolution_m`` the horizontal position is given only to the
    centre of a square of that size, for a vehicle with a coarse idea of
    where it is. Depth, which pressure gives directly, stays exact.
    """

    size = 3

    def __init__(
        self,
        horizontal_m: float = 50_000.0,
        depth_m: float = 11_000.0,
        resolution_m: float = 0.0,
    ) -> None:
        self.horizontal_m, self.depth_m = float(horizontal_m), float(depth_m)
        self.resolution_m = float(resolution_m)

    def coarse(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.resolution_m <= 0.0:
            return xy
        return (np.floor(xy / self.resolution_m) + 0.5) * self.resolution_m

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        p = view.platform.navigator.position
        return np.concatenate(
            [scale(self.coarse(p[:2]), 0.0, self.horizontal_m), scale(p[2:3], 0.0, self.depth_m)]
        )


@OBSERVATIONS.register("heading")
class Heading(ObservationTerm):
    """Estimated heading: one scaled angle, or sine and cosine."""

    def __init__(self, encoding: str = "angle") -> None:
        if encoding not in ("angle", "sincos"):
            raise ValueError("heading encoding is 'angle' or 'sincos'")
        self.encoding = encoding
        self.size = 1 if encoding == "angle" else 2

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        heading = view.platform.navigator.heading_rad
        if self.encoding == "angle":
            return scale(np.array([heading]), -np.pi, np.pi)
        return (np.array([np.sin(heading), np.cos(heading)]) + 1.0) / 2.0


@OBSERVATIONS.register("speed")
class Speed(ObservationTerm):
    """Speed through the water or air."""

    size = 1

    def __init__(self, low_m_s: float = -10.0, high_m_s: float = 10.0) -> None:
        self.low_m_s, self.high_m_s = float(low_m_s), float(high_m_s)

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        return scale(np.array([view.platform.state.speed_m_s]), self.low_m_s, self.high_m_s)


@OBSERVATIONS.register("domain")
class Domain(ObservationTerm):
    """The edges of the domain: ``[0, x_size, 0, y_size, z_size]``, scaled as positions are."""

    size = 5

    def __init__(self, horizontal_m: float = 50_000.0, depth_m: float = 11_000.0) -> None:
        self.horizontal_m, self.depth_m = float(horizontal_m), float(depth_m)

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        ocean = view.world.ocean
        edges = np.array([0.0, ocean.x_size, 0.0, ocean.y_size])
        return np.concatenate(
            [scale(edges, 0.0, self.horizontal_m), scale([ocean.z_size], 0.0, self.depth_m)]
        )


@OBSERVATIONS.register("battery")
class Battery(ObservationTerm):
    """Hours of battery left, saturating at ``full_scale_h``."""

    size = 1

    def __init__(self, full_scale_h: float = 24.0) -> None:
        self.full_scale_h = float(full_scale_h)

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        hours = view.platform.battery_h
        return scale(
            np.array([self.full_scale_h if hours is None else hours]), 0.0, self.full_scale_h
        )


@OBSERVATIONS.register("coverage")
class Coverage(ObservationTerm):
    """Which parts of the domain the team is known to have visited.

    The domain is cut into ``cells`` by ``cells`` squares. A square is 1 once
    the agent has been in it by its own navigation, or a team-mate's report
    placed that team-mate in it, and 0 otherwise. It is the agent's record of
    ground already listened over, for policies that search without a tracker's
    belief to steer by. Only the batched environment keeps this record.
    """

    def __init__(self, cells: int = 10) -> None:
        self.cells = int(cells)
        if self.cells < 1:
            raise ValueError("coverage needs at least one cell a side")
        self.size = self.cells**2

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        raise NotImplementedError("the coverage observation needs the batched environment")


@OBSERVATIONS.register("snr")
class Snr(ObservationTerm):
    """Signal-to-noise ratio from a passive sonar this step, clipped to a range.

    A sonar measures the ratio of a tone only once it has detected the
    tone, so without a detection the value is ``low_db``.
    ``detections_only=False`` gives the ratio at every step, which no real
    sonar could; it exists to reproduce the thesis policies.
    """

    size = 1

    def __init__(
        self,
        sensor: str = "sonar",
        low_db: float = 0.0,
        high_db: float = 30.0,
        detections_only: bool = True,
    ) -> None:
        self.sensor, self.low_db, self.high_db = sensor, float(low_db), float(high_db)
        self.detections_only = bool(detections_only)

    @property
    def privileged(self) -> str | None:
        if self.detections_only:
            return None
        return "detections_only is false: gives a signal-to-noise ratio at steps with no detection"

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        reading = view.readings[self.sensor]
        assert isinstance(reading, PassiveReading)
        heard = reading.detected or not self.detections_only
        return scale(
            np.array([reading.snr_db if heard else self.low_db]), self.low_db, self.high_db
        )


@OBSERVATIONS.register("history")
class History(ObservationTerm):
    """The last ``steps`` estimated positions and signal-to-noise ratios.

    Four values per step (x, y, depth, SNR), oldest first. Steps before the
    start of the episode are zeros. As for ``snr``, a step without a
    detection holds ``low_db`` unless ``detections_only`` is false.
    """

    def __init__(
        self,
        steps: int = 10,
        horizontal_m: float = 50_000.0,
        depth_m: float = 11_000.0,
        low_db: float = 0.0,
        high_db: float = 30.0,
        detections_only: bool = True,
        relative: bool = False,
    ) -> None:
        self.detections_only = bool(detections_only)
        #: Give past positions as offsets from the present one (the moves made),
        #: scaled so that ``+-horizontal_m`` maps to 0..1, instead of chart positions.
        self.relative = bool(relative)
        self.steps = int(steps)
        self.size = 4 * self.steps
        self.horizontal_m, self.depth_m = float(horizontal_m), float(depth_m)
        self.low_db, self.high_db = float(low_db), float(high_db)

    @property
    def privileged(self) -> str | None:
        if self.detections_only:
            return None
        return "detections_only is false: gives a signal-to-noise ratio at steps with no detection"

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        out = np.zeros((self.steps, 4))
        records = list(view.history)[-self.steps :]
        for row, record in zip(out[self.steps - len(records) :], records, strict=True):
            if self.relative:
                here = view.platform.navigator.position[:2]
                row[:2] = scale(
                    record["position"][:2] - here, -self.horizontal_m, self.horizontal_m
                )
            else:
                row[:2] = scale(record["position"][:2], 0.0, self.horizontal_m)
            row[2] = scale(record["position"][2], 0.0, self.depth_m)
            heard = record.get("detected", True) or not self.detections_only
            row[3] = scale(record["snr_db"] if heard else self.low_db, self.low_db, self.high_db)
        return out.ravel()


@OBSERVATIONS.register("sound_speed_profile")
class SoundSpeedProfile(ObservationTerm):
    """The sound speed at fixed depths, as a vehicle would have from a cast or a forecast.

    One value per entry of ``depths_m``, scaled so ``low_m_s..high_m_s`` maps to 0..1.
    """

    def __init__(
        self,
        depths_m: Sequence[float] = (0.0, 100.0, 250.0, 500.0, 1000.0, 1500.0, 2500.0, 4000.0),
        low_m_s: float = 1470.0,
        high_m_s: float = 1560.0,
    ) -> None:
        self.depths_m = np.asarray(depths_m, dtype=np.float64)
        self.low_m_s, self.high_m_s = float(low_m_s), float(high_m_s)
        self.size = len(self.depths_m)

    def scaled(self, depths: NDArray[np.float64], profile: NDArray[np.float64]) -> Any:
        return scale(np.interp(self.depths_m, depths, profile), self.low_m_s, self.high_m_s)

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        ocean = view.world.ocean
        p = view.platform.state.position
        return np.asarray(self.scaled(ocean.depths, ocean.profile_at(float(p[0]), float(p[1]))))


@OBSERVATIONS.register("teammates")
class Teammates(ObservationTerm):
    """Offsets to the other agents, nearest first: ``[dx, dy, dz]`` each.

    Uses the teammates' own position estimates, as they would report them.
    Offsets are scaled so that ``+-range_m`` maps to 0..1; slots beyond the
    number of teammates hold 0.5 (zero offset). Until communications are
    modelled in a scenario this assumes the estimates are shared freely.
    """

    def __init__(self, count: int = 1, range_m: float = 50_000.0) -> None:
        self.count, self.range_m = int(count), float(range_m)
        self.size = 3 * self.count

    @property
    def privileged(self) -> str | None:
        return "reads teammates' positions without a message being sent; use 'reports'"

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        own = view.platform.navigator.position
        offsets = [
            other.navigator.position - own
            for other in view.world.platforms.values()
            if other.controlled and other.id != view.agent
        ]
        offsets.sort(key=lambda d: float(np.linalg.norm(d)))
        out = np.zeros((self.count, 3))
        for row, offset in zip(out, offsets, strict=False):
            row[:] = offset
        return scale(out.ravel(), -self.range_m, self.range_m)


@OBSERVATIONS.register("layer")
class LayerValue(ObservationTerm):
    """A data layer sampled at the platform's estimated position."""

    size = 1

    def __init__(self, name: str, low: float, high: float) -> None:
        self.name, self._low, self._high = name, float(low), float(high)

    def __call__(self, view: AgentView) -> NDArray[np.float64]:
        value = view.world.layers[self.name].sample(
            view.platform.navigator.position, view.world.time_s
        )
        return scale(np.array([value]), self._low, self._high)
