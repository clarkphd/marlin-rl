"""The sensor interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from marlin.core.registry import Registry

if TYPE_CHECKING:
    from marlin.platforms.platform import Platform
    from marlin.world import World


class Reading:
    """Base class of what a sensor reports in one step."""


class Sensor(ABC):
    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None:
        """Called at the start of every episode."""

    @abstractmethod
    def sense(self, platform: Platform, world: World, rng: np.random.Generator) -> Reading:
        """Measure the world from ``platform`` at the world's present time."""


SENSORS: Registry[Sensor] = Registry("sensor")
