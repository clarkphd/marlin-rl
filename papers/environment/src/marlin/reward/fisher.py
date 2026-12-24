"""Fisher information of a received-SNR reading about position.

The information-seeking reward terms (``fisher_information`` component and the
legacy ``fisher`` reward) read ``info["fisher_information"]``. The environment
computes it with :class:`FisherInformation`, only when the configured reward
uses it, because it costs up to six further propagation-loss evaluations per
step.

Model: the reading is the SNR at the platform plus zero-mean Gaussian
measurement noise of variance :math:`\\sigma^2`. The Fisher information the
reading carries about the relative position of platform and source is then

.. math::

    I(\\mathbf{x}) = \\frac{1}{\\sigma^2} \\sum_{i \\in \\{x, y, z\\}}
        \\left(\\frac{\\partial\\,\\mathrm{SNR}}{\\partial x_i}\\right)^2 ,

with the gradient taken by central finite differences of step :math:`h` about
the platform (Kay 1993, *Fundamentals of Statistical Signal Processing:
Estimation Theory*, §3.9, scalar Gaussian observation). A reading below the
detector threshold carries no information and returns zero without any further
propagation solve. The ambient noise level is common to both ends of each
difference, so the SNR gradient is minus the propagation-loss gradient.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from marlin import constants as _c

if TYPE_CHECKING:
    from marlin.config.schema import RewardConfig, SensorConfig

#: Registry names of the reward terms that read ``info["fisher_information"]``.
FISHER_COMPONENT = "fisher_information"
FISHER_REWARD = "fisher"


class FisherInformation:
    """Finite-difference Fisher information of one SNR reading.

    Parameters
    ----------
    threshold_db
        Detector threshold (dB); readings below it carry no information.
    step_m
        Finite-difference half-step ``h`` (m).
    noise_std_db
        Standard deviation ``σ`` of the SNR measurement noise (dB).
    """

    def __init__(
        self,
        threshold_db: float,
        step_m: float = float(_c.FISHER_FINITE_DIFFERENCE_STEP),
        noise_std_db: float = float(_c.FISHER_SNR_NOISE_STD),
    ) -> None:
        if step_m <= 0 or noise_std_db <= 0:
            raise ValueError("step_m and noise_std_db must be positive")
        self.threshold_db = float(threshold_db)
        self.step_m = float(step_m)
        self.noise_std_db = float(noise_std_db)

    @classmethod
    def for_reward(cls, reward: RewardConfig, sensor: SensorConfig) -> FisherInformation | None:
        """The calculator the configured reward needs, or ``None``.

        A structured reward needs it when it lists a ``fisher_information``
        component, whose ``step_m`` and ``noise_std_db`` parameters override
        the defaults; a legacy reward needs it when its type is ``fisher``.
        """
        if reward.components:
            for spec in reward.components:
                if spec.type == FISHER_COMPONENT:
                    keys = ("step_m", "noise_std_db")
                    return cls(
                        sensor.threshold_db,
                        **{k: spec.params[k] for k in keys if k in spec.params},
                    )
            return None
        return cls(sensor.threshold_db) if reward.type == FISHER_REWARD else None

    def at(
        self,
        position: NDArray,
        snr_db: float,
        loss_at: Callable[[NDArray], float],
        water_depth_at: Callable[[float, float], float],
        x_size: float,
        y_size: float,
    ) -> float:
        """Fisher information at ``position`` given the reading ``snr_db``.

        ``loss_at(p)`` is the propagation loss (dB) from the source to a
        receiver at ``p``. Each difference is taken between points held
        inside the water column and the domain, and divided by the distance
        actually spanned, so it becomes one-sided at a boundary.
        """
        if snr_db < self.threshold_db:
            return 0.0
        position = np.asarray(position, dtype=np.float64)
        upper = (x_size, y_size)
        total = 0.0
        for axis in range(3):
            lo, hi = position.copy(), position.copy()
            lo[axis] -= self.step_m
            hi[axis] += self.step_m
            for point in (lo, hi):
                if axis < 2:
                    point[axis] = np.clip(point[axis], 0.0, upper[axis])
                else:
                    point[2] = np.clip(point[2], 0.0, water_depth_at(point[0], point[1]))
            span = hi[axis] - lo[axis]
            if span <= 0.0:
                continue
            total += ((loss_at(hi) - loss_at(lo)) / span) ** 2
        return float(total / self.noise_std_db**2)
