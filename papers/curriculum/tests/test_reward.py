"""Tests for reward functions."""

from __future__ import annotations

import pytest

from marlin.reward.rewards import (
    DetectionReward,
    TerminalReward,
    create_reward,
)


class TestDetectionReward:
    """Simple detection reward."""

    def test_detection_gives_bonus(self):
        reward_fn = DetectionReward(detection_reward=10.0)
        r = reward_fn.compute(state=None, info={"detected": True})
        assert r == 10.0

    def test_no_detection_gives_step_penalty(self):
        reward_fn = DetectionReward(detection_reward=10.0, step_penalty=-0.1)
        r = reward_fn.compute(state=None, info={"detected": False})
        assert r == pytest.approx(-0.1)


class TestTerminalReward:
    """Terminal-only reward."""

    def test_terminal_bonus(self):
        reward_fn = TerminalReward(terminal_bonus=100.0)
        r = reward_fn.compute(
            state=None,
            info={"reached_source": True},
        )
        assert r == 100.0

    def test_oob_penalty(self):
        reward_fn = TerminalReward(terminal_bonus=100.0, oob_penalty=-50.0)
        r = reward_fn.compute(
            state=None,
            info={"out_of_bounds": True, "reached_source": False},
        )
        assert r == -50.0

    def test_non_terminal_gives_step_penalty(self):
        reward_fn = TerminalReward(step_penalty=-0.1)
        r = reward_fn.compute(
            state=None,
            info={"reached_source": False, "out_of_bounds": False},
        )
        assert r == pytest.approx(-0.1)


class TestRewardFactory:
    """Factory dispatch."""

    def test_create_from_config(self, default_config):
        reward_fn = create_reward(default_config.reward)
        assert reward_fn is not None
