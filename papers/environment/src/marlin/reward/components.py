"""Structured, composable reward components.

A reward in RL has no natural unit, so MARLIN makes every term of the
reward explicit: a :class:`CompositeReward` is a weighted sum of named
:class:`RewardComponent` terms declared in configuration, and the
contribution of every term is written to ``info["reward_components"]``
each step. That gives three properties a monolithic reward cannot:

* **Auditability** — every magnitude is a named config value, not a
  number buried in code.
* **Diagnosability** — per-term traces can be logged (e.g. to W&B) to see
  *which* term drives learning or instability.
* **Composability** — reward designs are edited in config, and plugin
  components can be registered via :data:`marlin.registry.REWARD_COMPONENTS`.

Example configuration::

    "reward": {
        "components": [
            {"type": "terminal_bonus",   "weight": 1.0, "params": {"value": 1.0}},
            {"type": "step_penalty",     "weight": 1.0, "params": {"value": -0.001}},
            {"type": "detection_bonus",  "weight": 0.5, "params": {"value": 0.1}}
        ]
    }

Shaping note: the ``proximity`` component supports ``mode="potential"``,
implementing potential-based shaping :math:`F = \\gamma\\Phi(s') - \\Phi(s)`
with :math:`\\Phi` the negative normalised range to the source. Potential-
based shaping provably preserves the optimal policy (Ng, Harada & Russell,
1999, ICML — "Policy invariance under reward transformations"), unlike the
plain ``mode="linear"`` closeness bonus, which can change the optimum.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from marlin.registry import REWARD_COMPONENTS
from marlin.reward.rewards import RewardFunction

if TYPE_CHECKING:
    from marlin.config.schema import RewardComponentSpec
    from marlin.env.state import EnvState


class RewardComponent(ABC):
    """One named term of a structured reward."""

    @abstractmethod
    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        """Return this term's (unweighted) contribution for the step."""

    def reset(self) -> None:  # noqa: B027 — optional hook, not abstract
        """Clear per-episode state (called by ``MarlinEnv.reset``)."""


@REWARD_COMPONENTS.register("step_penalty")
class StepPenalty(RewardComponent):
    """Constant per-step cost — encodes a time/energy budget.

    Parameters
    ----------
    value : float
        Added every step. Negative values penalise episode length.
    """

    def __init__(self, value: float = -0.01) -> None:
        self.value = value

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        return self.value


@REWARD_COMPONENTS.register("detection_bonus")
class DetectionBonus(RewardComponent):
    """Bonus whenever the sensor reports a detection this step.

    Parameters
    ----------
    value : float
        Added when ``info["detected"]`` is true.
    """

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        return self.value if info.get("detected", False) else 0.0


@REWARD_COMPONENTS.register("terminal_bonus")
class TerminalBonus(RewardComponent):
    """Bonus on reaching the source (success terminal event).

    Parameters
    ----------
    value : float
        Added when ``info["reached_source"]`` is true.
    """

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        return self.value if info.get("reached_source", False) else 0.0


@REWARD_COMPONENTS.register("out_of_bounds_penalty")
class OutOfBoundsPenalty(RewardComponent):
    """Penalty when the platform leaves the domain.

    Parameters
    ----------
    value : float
        Added when ``info["out_of_bounds"]`` is true (use a negative value).
    """

    def __init__(self, value: float = -1.0) -> None:
        self.value = value

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        return self.value if info.get("out_of_bounds", False) else 0.0


@REWARD_COMPONENTS.register("proximity")
class ProximityShaping(RewardComponent):
    """Range-based shaping toward the source.

    Parameters
    ----------
    scale : float
        Magnitude of the shaping term.
    mode : str
        ``"potential"`` (default, recommended): potential-based shaping
        :math:`F_t = \\gamma\\,\\Phi(s_{t}) - \\Phi(s_{t-1})` with
        :math:`\\Phi(s) = -\\text{scale} \\cdot r(s)/r_{max}`; preserves
        the optimal policy (Ng, Harada & Russell 1999).
        ``"linear"``: legacy absolute closeness bonus
        ``scale·(1 − r/r_max)`` — simple but can change the optimum.
    gamma : float
        Discount factor used by the potential form; must match the
        agent's discount for strict policy invariance.
    """

    def __init__(
        self,
        scale: float = 1.0,
        mode: str = "potential",
        gamma: float = 0.99,
    ) -> None:
        if mode not in ("potential", "linear"):
            raise ValueError(f"proximity mode must be potential|linear, got {mode!r}")
        self.scale = scale
        self.mode = mode
        self.gamma = gamma
        self._prev_potential: float | None = None

    def reset(self) -> None:
        self._prev_potential = None

    def _potential(self, state: EnvState) -> float:
        max_range = max(float(state.x_size), 1.0)
        r = min(float(state.range_to_source) / max_range, 1.0)
        return -self.scale * r

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        if self.mode == "linear":
            max_range = max(float(state.x_size), 1.0)
            closeness = 1.0 - min(float(state.range_to_source) / max_range, 1.0)
            return self.scale * closeness

        phi = self._potential(state)
        prev = self._prev_potential
        self._prev_potential = phi
        if prev is None:
            return 0.0
        return self.gamma * phi - prev


@REWARD_COMPONENTS.register("fisher_information")
class FisherInformationGain(RewardComponent):
    """Information-seeking term: ``scale · log10(FI + eps)``.

    Reads ``info["fisher_information"]``, which the environment computes
    each step when this component is configured (see
    :mod:`marlin.reward.fisher`); contributes 0 when it is absent or
    non-positive, which includes every reading below the detector threshold.

    Parameters
    ----------
    scale : float
        Multiplier on the log-information term.
    epsilon : float
        Numerical floor inside the logarithm.
    step_m : float, optional
        Finite-difference half-step of the SNR gradient (m).
    noise_std_db : float, optional
        Standard deviation of the SNR measurement noise (dB).
        ``step_m`` and ``noise_std_db`` are read by the environment, which
        does the computation; unset, they take the defaults in
        :mod:`marlin.constants`.
    """

    def __init__(
        self,
        scale: float = 1.0,
        epsilon: float = 1e-8,
        step_m: float | None = None,
        noise_std_db: float | None = None,
    ) -> None:
        self.scale = scale
        self.epsilon = epsilon
        self.step_m = step_m
        self.noise_std_db = noise_std_db

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        fi = info.get("fisher_information", 0.0)
        if fi > 0:
            return float(self.scale * np.log10(fi + self.epsilon))
        return 0.0


@REWARD_COMPONENTS.register("exclusive_terminal")
class ExclusiveTerminal(RewardComponent):
    """Mutually exclusive terminal outcome (legacy ``terminal`` semantics).

    Returns exactly one of three values each step: ``success_value`` if
    the source was reached, ``oob_value`` if out of bounds, else
    ``step_value``. Unlike additive components, the cases never stack.

    Parameters
    ----------
    success_value : float
        Returned on ``info["reached_source"]``.
    oob_value : float
        Returned on ``info["out_of_bounds"]``.
    step_value : float
        Returned otherwise.
    """

    def __init__(
        self,
        success_value: float = 100.0,
        oob_value: float = -50.0,
        step_value: float = -0.1,
    ) -> None:
        self.success_value = success_value
        self.oob_value = oob_value
        self.step_value = step_value

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        if info.get("reached_source", False):
            return self.success_value
        if info.get("out_of_bounds", False):
            return self.oob_value
        return self.step_value


# ── composite ─────────────────────────────────────────────────────────


class CompositeReward(RewardFunction):
    """Weighted sum of named reward components with per-step breakdown.

    Each call to :meth:`compute` writes the weighted contribution of every
    component to ``info["reward_components"]`` (keys are unique component
    labels) so the reward structure is fully observable during training
    and evaluation.
    """

    def __init__(self, components: list[tuple[str, float, RewardComponent]]) -> None:
        """
        Parameters
        ----------
        components
            ``(label, weight, component)`` triples. Labels must be unique;
            :func:`build_composite_reward` de-duplicates automatically.
        """
        labels = [label for label, _, _ in components]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate reward component labels: {labels}")
        self.components = components

    def reset(self) -> None:
        for _, _, comp in self.components:
            comp.reset()

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        breakdown: dict[str, float] = {}
        total = 0.0
        for label, weight, comp in self.components:
            contribution = weight * comp.compute(state, info)
            breakdown[label] = contribution
            total += contribution
        info["reward_components"] = breakdown
        return total


def build_composite_reward(specs: list[RewardComponentSpec]) -> CompositeReward:
    """Build a :class:`CompositeReward` from config specs.

    Component types resolve against
    :data:`marlin.registry.REWARD_COMPONENTS`; repeated types get
    ``_2``, ``_3``… label suffixes so their contributions stay separable
    in the logged breakdown.
    """
    triples: list[tuple[str, float, RewardComponent]] = []
    seen: dict[str, int] = {}
    for spec in specs:
        builder = REWARD_COMPONENTS.get(spec.type)
        try:
            component = builder(**spec.params)
        except TypeError as error:
            raise ValueError(f"reward component '{spec.type}': {error}") from error
        count = seen.get(spec.type, 0) + 1
        seen[spec.type] = count
        label = spec.type if count == 1 else f"{spec.type}_{count}"
        triples.append((label, spec.weight, component))
    return CompositeReward(triples)
