"""An estimate that the policy itself supplies, in place of a tracker."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from marlin.localisation.base import ESTIMATORS, Estimator, Measurement, Vector

if TYPE_CHECKING:
    from marlin.platforms.platform import Platform
    from marlin.world import World


@ESTIMATORS.register("policy_estimate")
class PolicyEstimate(Estimator):
    """Holds the target position the policy last gave.

    No filter runs on board: the policy must work out where the target is
    from what its vehicle senses and receives, and say so through its
    action. Until it does, the estimate is the centre of the domain.
    """

    def __init__(self) -> None:
        self._mean = np.zeros(3)

    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None:
        self._mean = np.array([world.ocean.x_size / 2.0, world.ocean.y_size / 2.0, 0.0])

    def set(self, x_m: float, y_m: float) -> None:
        self._mean = np.array([float(x_m), float(y_m), 0.0])

    def predict(self, dt: float, rng: np.random.Generator) -> None:
        """Nothing to do: the policy holds the estimate."""

    def update(self, measurement: Measurement, rng: np.random.Generator) -> None:
        """Nothing to do: the policy reads measurements through its observation."""

    @property
    def mean(self) -> Vector:
        return self._mean

    @property
    def spread_m(self) -> float:
        return 0.0
