"""MARLIN3 Gymnasium environment and supporting state.

Public API::

    import gymnasium as gym
    env = gym.make("Marlin-v3", config="my_config.json")
"""

from marlin.env.marlin_env import MarlinEnv
from marlin.env.state import EnvState

__all__ = ["MarlinEnv", "EnvState"]
