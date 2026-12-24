"""The coverage term of the navigation reward (6 Nov 2026): once per cell per episode, out of contact only."""
import numpy as np

from marlin.config.schema import RewardConfig
from marlin.env.state import EnvState
from marlin.reward.rewards import NavigationReward


def _state(x, y):
    return EnvState(platform_position=np.array([x, y, 100.0]), platform_orientation=np.array([1.0, 0.0, 0.0]),
                    platform_velocity=1.0, battery_hours=120.0, info_history=[], x_size=44_000.0, y_size=44_000.0)


def test_coverage_paid_once_per_cell_and_only_out_of_contact():
    cfg = RewardConfig(type="detect_with_terminal_bonus", detection_reward=0.005, step_penalty=-0.01,
                       terminal_bonus=9.557, coverage_reward=0.0025, coverage_cell_m=3000.0)
    r = NavigationReward(cfg)
    r.reset()
    assert r.compute(_state(100.0, 100.0), {"detected": False}) == -0.01 + 0.0025      # new cell, out of contact
    assert r.compute(_state(600.0, 900.0), {"detected": False}) == -0.01               # same cell again
    assert r.compute(_state(3500.0, 100.0), {"detected": True}) == -0.01 + 0.005      # new cell but in contact: no coverage
    assert r.compute(_state(3600.0, 200.0), {"detected": False}) == -0.01             # that cell now counts as visited
    assert r.compute(_state(6500.0, 100.0), {"detected": False}) == -0.01 + 0.0025    # another new cell
    r.reset()
    assert r.compute(_state(100.0, 100.0), {"detected": False}) == -0.01 + 0.0025      # a new episode starts afresh
    info = {"detected": False, "reached_source": True}
    assert abs(r.compute(_state(9100.0, 100.0), info) - (-0.01 + 0.0025 + 9.557)) < 1e-12
    assert set(info["reward_components"]) >= {"step_penalty", "detection_bonus", "coverage", "terminal_bonus"}


def test_zero_coverage_is_the_old_reward():
    cfg = RewardConfig(type="detect_with_terminal_bonus", detection_reward=0.0, step_penalty=-0.01, terminal_bonus=9.557)
    r = NavigationReward(cfg)
    r.reset()
    assert r.compute(_state(100.0, 100.0), {"detected": False}) == -0.01
    assert r.compute(_state(100.0, 100.0), {"detected": True}) == -0.01
