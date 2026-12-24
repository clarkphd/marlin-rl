"""What a scenario lets its agents know that vehicles at sea could not.

Two grades. **Privileged** information is something no vehicle could have:
a signal-to-noise ratio without a detection, a teammate's position
without a message, its own true position under water. Training on it is
cheating, and building such a scenario raises
:class:`PrivilegedInformationWarning`. **Assumed** knowledge is something
a vehicle could hold only approximately: the source level, the sound
speed field, the source depth. Scenarios may assume it, but results
depend on the assumption, so it is listed and not warned about.

The critic used in training sees the true state by design; only what
reaches the policy counts here.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any


class PrivilegedInformationWarning(UserWarning):
    """A scenario gives its agents information they could not have at sea."""


@dataclass
class Audit:
    privileged: list[str] = field(default_factory=list)
    assumed: list[str] = field(default_factory=list)

    def warn(self) -> None:
        for finding in self.privileged:
            warnings.warn(finding, PrivilegedInformationWarning, stacklevel=3)


def audit(world: Any, task: Any) -> Audit:
    """List the privileged information and assumed knowledge in a world and task."""
    from marlin.comms.network import PerfectNetwork
    from marlin.platforms.navigation import PerfectNavigation

    out = Audit()
    for term in getattr(task, "_observation", []):
        reason = getattr(term, "privileged", None)
        if reason:
            out.privileged.append(f"observation '{type(term).__name__}': {reason}")
    if isinstance(world.network, PerfectNetwork):
        out.privileged.append("network 'perfect': every message arrives, at once, at any range")
    for platform in world.platforms.values():
        if not platform.controlled:
            continue
        under_water = getattr(platform.dynamics, "medium", "water") == "water"
        if under_water and isinstance(platform.navigator, PerfectNavigation):
            out.privileged.append(
                f"{platform.id}: navigator 'perfect' gives an underwater vehicle its true position"
            )
        for name, estimator in platform.estimators.items():
            for note in getattr(estimator, "assumptions", lambda: [])():
                out.assumed.append(f"{platform.id}, estimator '{name}': {note}")
    return out
