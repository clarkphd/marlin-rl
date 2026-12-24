"""Reward functions for MARLIN3.

Two layers:

* **Legacy monolithic rewards** (this module) — selected via
  ``reward.type`` and resolved through
  :data:`marlin.registry.REWARD_FUNCTIONS`. Kept for backward
  compatibility; they now also log their per-term breakdown to
  ``info["reward_components"]``.
* **Structured rewards** (:mod:`marlin.reward.components`) — the
  recommended path: declare weighted components under
  ``reward.components`` and every term is named, configurable, and
  logged separately.

Factory function :func:`create_reward` instantiates either from config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from marlin.registry import REWARD_FUNCTIONS

if TYPE_CHECKING:
    from marlin.config.schema import RewardConfig
    from marlin.env.state import EnvState


# ── base ──────────────────────────────────────────────────────────────


class RewardFunction(ABC):
    """Interface for all reward functions."""

    @abstractmethod
    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        """Return a scalar step reward."""

    def reset(self) -> None:  # noqa: B027 — optional hook, not abstract
        """Clear per-episode state (called by ``MarlinEnv.reset``)."""


# ── concrete rewards ──────────────────────────────────────────────────


class DetectionReward(RewardFunction):
    """Simple detection reward: +R if detected, else 0."""

    def __init__(
        self, detection_reward: float = 1.0, step_penalty: float = 0.0
    ) -> None:
        self.detection_reward = detection_reward
        self.step_penalty = step_penalty

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        detected = info.get("detected", False)
        breakdown = {
            "step_penalty": self.step_penalty,
            "detection_bonus": self.detection_reward if detected else 0.0,
        }
        info["reward_components"] = breakdown
        return sum(breakdown.values())


class NavigationReward(RewardFunction):
    """Detection + proximity bonus + terminal bonus.

    Reward components:
    - Step penalty (per-step cost).
    - Detection bonus on successful detection.
    - Proximity bonus: linearly increases as range to source decreases.
    - Terminal bonus when reaching the source.
    - Out-of-bounds penalty.
    """

    def __init__(self, config: RewardConfig) -> None:
        self.detection_reward = config.detection_reward
        self.step_penalty = config.step_penalty
        self.terminal_bonus = config.terminal_bonus
        self.oob_penalty = config.out_of_bounds_penalty
        self.prox_scale = config.proximity_scale
        self.coverage_reward = float(getattr(config, "coverage_reward", 0.0) or 0.0)
        self.coverage_cell_m = float(getattr(config, "coverage_cell_m", 3000.0))
        self._visited: set[tuple[int, int]] = set()

    def reset(self) -> None:
        self._visited = set()

    def _coverage(self, state: EnvState, detected: bool) -> float:
        """The coverage term: the first entry into each cell, on a step without a detection."""
        if self.coverage_reward == 0.0:
            return 0.0
        pos = state.platform_position
        cell = (int(float(pos[0]) // self.coverage_cell_m), int(float(pos[1]) // self.coverage_cell_m))
        new = cell not in self._visited
        self._visited.add(cell)  # a cell entered in contact counts as visited too: no bonus for leaving and coming back
        return self.coverage_reward if (new and not detected) else 0.0

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        detected = bool(info.get("detected", False))
        proximity = 0.0
        if self.prox_scale > 0 and state.range_to_source > 0:
            max_range = state.x_size
            closeness = 1.0 - min(state.range_to_source / max_range, 1.0)
            proximity = self.prox_scale * closeness

        breakdown = {
            "step_penalty": self.step_penalty,
            "detection_bonus": self.detection_reward if detected else 0.0,
            "coverage": self._coverage(state, detected),
            "proximity": proximity,
            "terminal_bonus": (
                self.terminal_bonus if info.get("reached_source", False) else 0.0
            ),
            "out_of_bounds_penalty": (
                self.oob_penalty if info.get("out_of_bounds", False) else 0.0
            ),
        }
        info["reward_components"] = breakdown
        return sum(breakdown.values())


class FisherInformationReward(RewardFunction):
    """Reward proportional to log Fisher Information.

    .. math::

        R = penalty + scale · log₁₀(FI + ε) + detection + terminal
    """

    def __init__(
        self,
        scale: float = 1.0,
        step_penalty: float = -0.05,
        detection_bonus: float = 1.0,
        terminal_bonus: float = 10.0,
        oob_penalty: float = -5.0,
        epsilon: float = 1e-8,
    ) -> None:
        self.scale = scale
        self.step_penalty = step_penalty
        self.detection_bonus = detection_bonus
        self.terminal_bonus = terminal_bonus
        self.oob_penalty = oob_penalty
        self.epsilon = epsilon

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        fi = info.get("fisher_information", 0.0)
        fi_term = float(self.scale * np.log10(fi + self.epsilon)) if fi > 0 else 0.0

        breakdown = {
            "step_penalty": self.step_penalty,
            "fisher_information": fi_term,
            "detection_bonus": (
                self.detection_bonus if info.get("detected", False) else 0.0
            ),
            "terminal_bonus": (
                self.terminal_bonus if info.get("reached_source", False) else 0.0
            ),
            "out_of_bounds_penalty": (
                self.oob_penalty if info.get("out_of_bounds", False) else 0.0
            ),
        }
        info["reward_components"] = breakdown
        return sum(breakdown.values())


class TerminalReward(RewardFunction):
    """Large reward/penalty at episode end only."""

    def __init__(
        self,
        terminal_bonus: float = 100.0,
        oob_penalty: float = -50.0,
        step_penalty: float = -0.1,
    ) -> None:
        self.terminal_bonus = terminal_bonus
        self.oob_penalty = oob_penalty
        self.step_penalty = step_penalty

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        if info.get("reached_source", False):
            reward, label = self.terminal_bonus, "terminal_bonus"
        elif info.get("out_of_bounds", False):
            reward, label = self.oob_penalty, "out_of_bounds_penalty"
        else:
            reward, label = self.step_penalty, "step_penalty"
        info["reward_components"] = {label: reward}
        return reward


class StepPenaltyReward(RewardFunction):
    """Pure step-penalty reward — encourages fast task completion.

    Every step incurs a fixed penalty.  Optionally adds a detection
    bonus and terminal bonus (same interface as other rewards).
    """

    def __init__(
        self,
        step_penalty: float = -1.0,
        detection_reward: float = 0.0,
        terminal_bonus: float = 0.0,
        oob_penalty: float = 0.0,
    ) -> None:
        self.step_penalty = step_penalty
        self.detection_reward = detection_reward
        self.terminal_bonus = terminal_bonus
        self.oob_penalty = oob_penalty

    def compute(self, state: EnvState, info: dict[str, Any]) -> float:
        breakdown = {
            "step_penalty": self.step_penalty,
            "detection_bonus": (
                self.detection_reward if info.get("detected", False) else 0.0
            ),
            "terminal_bonus": (
                self.terminal_bonus if info.get("reached_source", False) else 0.0
            ),
            "out_of_bounds_penalty": (
                self.oob_penalty if info.get("out_of_bounds", False) else 0.0
            ),
        }
        info["reward_components"] = breakdown
        return sum(breakdown.values())


# ── factory ───────────────────────────────────────────────────────────


def _build_detection(config: RewardConfig) -> RewardFunction:
    return DetectionReward(
        detection_reward=config.detection_reward,
        step_penalty=config.step_penalty,
    )


REWARD_FUNCTIONS.register("detection", _build_detection)
REWARD_FUNCTIONS.register("navigation", lambda config: NavigationReward(config))
REWARD_FUNCTIONS.register(
    "detect_with_terminal_bonus", lambda config: NavigationReward(config)
)
REWARD_FUNCTIONS.register("fisher", lambda config: FisherInformationReward())


@REWARD_FUNCTIONS.register("terminal")
def _build_terminal(config: RewardConfig) -> RewardFunction:
    return TerminalReward(
        terminal_bonus=config.terminal_bonus,
        oob_penalty=config.out_of_bounds_penalty,
        step_penalty=config.step_penalty,
    )


@REWARD_FUNCTIONS.register("step_penalty")
def _build_step_penalty(config: RewardConfig) -> RewardFunction:
    return StepPenaltyReward(
        step_penalty=config.step_penalty,
        detection_reward=config.detection_reward,
        terminal_bonus=config.terminal_bonus,
        oob_penalty=config.out_of_bounds_penalty,
    )


def create_reward(config: RewardConfig) -> RewardFunction:
    """Instantiate a reward function from config.

    Structured path: when ``config.components`` is non-empty, builds a
    :class:`~marlin.reward.components.CompositeReward` whose per-term
    contributions are logged to ``info["reward_components"]`` every step.

    Legacy path: otherwise resolves ``config.type`` against
    :data:`marlin.registry.REWARD_FUNCTIONS` (``"custom"`` requires a
    plugin to have registered that name).
    """
    if config.components:
        from marlin.reward.components import build_composite_reward

        return build_composite_reward(config.components)

    builder = REWARD_FUNCTIONS.get(str(config.type))
    return builder(config)
