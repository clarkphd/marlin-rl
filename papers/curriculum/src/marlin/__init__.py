"""MARLIN3 — Marine Acoustic Reinforcement Learning Intelligence Network."""

__version__ = "3.1.0a1"

import gymnasium as gym

from marlin.config.loader import load_config
from marlin.config.schema import MarlinConfig

gym.register(
    id="Marlin-v3",
    entry_point="marlin.env.marlin_env:MarlinEnv",
)

__all__ = ["__version__", "load_config", "MarlinConfig"]
