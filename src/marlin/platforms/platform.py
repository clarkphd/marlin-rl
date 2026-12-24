"""The platform: one body in the world with its equipment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from marlin.platforms.actions import ActionMap
from marlin.platforms.behaviour import Behaviour, Hold
from marlin.platforms.dynamics import Dynamics, Fixed
from marlin.platforms.navigation import Navigator, PerfectNavigation
from marlin.platforms.placement import Placement
from marlin.platforms.state import VehicleState

if TYPE_CHECKING:
    from marlin.comms.modem import Modem
    from marlin.localisation.base import Estimator
    from marlin.sensors.base import Sensor


@dataclass(frozen=True)
class Tone:
    """A narrowband line a platform radiates (dB re 1 uPa at 1 m).

    With ``level_spread_db`` the level of each episode is drawn uniformly
    within that many decibels either side of ``level_db``.
    """

    frequency_hz: float
    level_db: float
    level_spread_db: float = 0.0


@dataclass
class Platform:
    """A body in the world.

    A platform with an ``actions`` map can be controlled by a policy (it is
    an agent); otherwise its ``behaviour`` supplies the commands. A sound
    source is simply a platform with ``tones`` and no sensors.
    """

    id: str
    placement: Placement
    dynamics: Dynamics = field(default_factory=Fixed)
    navigator: Navigator = field(default_factory=PerfectNavigation)
    actions: ActionMap | None = None
    behaviour: Behaviour = field(default_factory=Hold)
    sensors: dict[str, Sensor] = field(default_factory=dict)
    tones: list[Tone] = field(default_factory=list)
    #: This episode's shift of each tone's level (dB), drawn at reset.
    tone_offsets_db: list[float] = field(default_factory=list)
    modem: Modem | None = None
    #: On-board estimators (trackers), by name.
    estimators: dict[str, Estimator] = field(default_factory=dict)
    #: The passive sonar whose measurements feed the estimators and are
    #: broadcast to other platforms; ``None`` reports nothing.
    report_sensor: str | None = None
    #: Broadcast on steps where ``step % report_interval == report_phase``.
    #: Giving platforms different phases is a simple time-division scheme.
    report_interval: int = 1
    report_phase: int = 0
    #: Each report also carries the newest report known from every other platform,
    #: so that news can cross the team in steps where a direct link fails.
    relays: bool = False
    #: Target strength for active sonar (dB re 1 m2).
    target_strength_db: float | None = None
    #: Magnetic dipole moment ``[mx, my, mz]`` (A m2) for magnetic sensing.
    magnetic_moment_a_m2: tuple[float, float, float] | None = None
    #: Hours of operation at the start of an episode; ``None`` is unlimited.
    endurance_h: float | None = None
    #: Free-form labels ("searcher", "target", ...) that tasks select by.
    roles: tuple[str, ...] = ()
    state: VehicleState = field(init=False)
    battery_h: float | None = field(init=False, default=None)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def controlled(self) -> bool:
        return self.actions is not None
