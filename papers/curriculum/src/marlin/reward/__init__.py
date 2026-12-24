"""Reward functions for the RL environment.

Public API::

    from marlin.reward import create_reward, RewardFunction
    reward_fn = create_reward(cfg.reward)

Structured rewards (recommended) are declared in config as weighted
components and produce a per-term breakdown in
``info["reward_components"]`` every step::

    "reward": {"components": [
        {"type": "terminal_bonus", "params": {"value": 1.0}},
        {"type": "step_penalty",   "params": {"value": -0.001}}
    ]}

Custom components register via :data:`marlin.registry.REWARD_COMPONENTS`.
"""

from marlin.reward import components as components  # registers built-ins
from marlin.reward.components import (
    CompositeReward,
    RewardComponent,
    build_composite_reward,
)
from marlin.reward.rewards import RewardFunction, create_reward

__all__ = [
    "CompositeReward",
    "RewardComponent",
    "RewardFunction",
    "build_composite_reward",
    "create_reward",
]
