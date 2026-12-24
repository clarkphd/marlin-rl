"""Tests for structured (composite) rewards and breakdown logging."""

from __future__ import annotations

import dataclasses

import pytest

from marlin.config.schema import RewardComponentSpec, RewardConfig
from marlin.reward.components import (
    CompositeReward,
    DetectionBonus,
    ExclusiveTerminal,
    ProximityShaping,
    StepPenalty,
    build_composite_reward,
)
from marlin.reward.rewards import DetectionReward, create_reward


@dataclasses.dataclass
class FakeState:
    range_to_source: float = 5000.0
    x_size: float = 10_000.0


def specs(*items) -> list[RewardComponentSpec]:
    return [RewardComponentSpec.model_validate(i) for i in items]


class TestComponents:
    def test_step_penalty_always_applies(self):
        comp = StepPenalty(value=-0.05)
        assert comp.compute(FakeState(), {}) == -0.05

    def test_detection_bonus_gated_on_info(self):
        comp = DetectionBonus(value=2.0)
        assert comp.compute(FakeState(), {"detected": True}) == 2.0
        assert comp.compute(FakeState(), {"detected": False}) == 0.0

    def test_exclusive_terminal_cases_never_stack(self):
        comp = ExclusiveTerminal(success_value=100.0, oob_value=-50.0, step_value=-0.1)
        assert comp.compute(FakeState(), {"reached_source": True}) == 100.0
        assert comp.compute(FakeState(), {"out_of_bounds": True}) == -50.0
        assert comp.compute(FakeState(), {}) == -0.1

    def test_proximity_linear_matches_legacy_formula(self):
        comp = ProximityShaping(scale=2.0, mode="linear")
        # closeness = 1 - 5000/10000 = 0.5 → 2.0 * 0.5 = 1.0
        assert comp.compute(FakeState(), {}) == pytest.approx(1.0)

    def test_proximity_potential_rewards_approach(self):
        comp = ProximityShaping(scale=1.0, mode="potential", gamma=1.0)
        comp.reset()
        first = comp.compute(FakeState(range_to_source=8000.0), {})
        assert first == 0.0  # no previous potential on the first step
        closer = comp.compute(FakeState(range_to_source=6000.0), {})
        farther = comp.compute(FakeState(range_to_source=7000.0), {})
        assert closer > 0.0  # moving toward the source pays
        assert farther < 0.0  # moving away costs

    def test_proximity_potential_reset_clears_state(self):
        comp = ProximityShaping(mode="potential")
        comp.compute(FakeState(range_to_source=8000.0), {})
        comp.reset()
        assert comp.compute(FakeState(range_to_source=1000.0), {}) == 0.0

    def test_invalid_proximity_mode(self):
        with pytest.raises(ValueError, match="potential|linear"):
            ProximityShaping(mode="quadratic")


class TestCompositeReward:
    def test_weighted_sum_and_breakdown(self):
        reward_fn = build_composite_reward(
            specs(
                {"type": "step_penalty", "params": {"value": -0.1}},
                {"type": "detection_bonus", "weight": 0.5, "params": {"value": 2.0}},
                {"type": "terminal_bonus", "params": {"value": 10.0}},
            )
        )
        info = {"detected": True, "reached_source": False}
        total = reward_fn.compute(FakeState(), info)
        assert total == pytest.approx(-0.1 + 0.5 * 2.0)
        assert info["reward_components"] == pytest.approx(
            {"step_penalty": -0.1, "detection_bonus": 1.0, "terminal_bonus": 0.0}
        )

    def test_duplicate_types_get_unique_labels(self):
        reward_fn = build_composite_reward(
            specs(
                {"type": "step_penalty", "params": {"value": -0.1}},
                {"type": "step_penalty", "params": {"value": -0.2}},
            )
        )
        info: dict = {}
        total = reward_fn.compute(FakeState(), info)
        assert total == pytest.approx(-0.3)
        assert set(info["reward_components"]) == {"step_penalty", "step_penalty_2"}

    def test_duplicate_labels_rejected_directly(self):
        with pytest.raises(ValueError, match="Duplicate"):
            CompositeReward(
                [("a", 1.0, StepPenalty()), ("a", 1.0, StepPenalty())]
            )

    def test_unknown_component_raises_with_names(self):
        with pytest.raises(ValueError, match="Unknown reward component"):
            build_composite_reward(specs({"type": "telepathy"}))

    def test_reset_propagates(self):
        reward_fn = build_composite_reward(
            specs({"type": "proximity", "params": {"mode": "potential"}})
        )
        reward_fn.compute(FakeState(range_to_source=9000.0), {})
        reward_fn.reset()
        assert reward_fn.compute(FakeState(range_to_source=100.0), {}) == 0.0


class TestFactoryPaths:
    def test_components_take_precedence_over_type(self):
        cfg = RewardConfig(
            type="navigation",
            components=[{"type": "step_penalty", "params": {"value": -1.0}}],
        )
        reward_fn = create_reward(cfg)
        assert isinstance(reward_fn, CompositeReward)

    def test_legacy_type_still_works(self):
        reward_fn = create_reward(RewardConfig(type="detection", detection_reward=3.0))
        assert isinstance(reward_fn, DetectionReward)

    def test_composite_matches_legacy_detection_numbers(self):
        legacy = create_reward(
            RewardConfig(type="detection", detection_reward=2.0, step_penalty=-0.1)
        )
        composite = create_reward(
            RewardConfig(
                components=[
                    {"type": "step_penalty", "params": {"value": -0.1}},
                    {"type": "detection_bonus", "params": {"value": 2.0}},
                ]
            )
        )
        for detected in (True, False):
            info_a: dict = {"detected": detected}
            info_b: dict = {"detected": detected}
            assert legacy.compute(None, info_a) == pytest.approx(
                composite.compute(FakeState(), info_b)
            )

    def test_legacy_rewards_now_log_breakdown(self):
        legacy = create_reward(
            RewardConfig(type="detection", detection_reward=2.0, step_penalty=-0.1)
        )
        info: dict = {"detected": True}
        total = legacy.compute(None, info)
        assert total == pytest.approx(1.9)
        assert info["reward_components"]["detection_bonus"] == 2.0
