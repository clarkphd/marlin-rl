"""The estimator interface.

An estimator runs on board one platform. Every step it is given the
platform's own measurement and whatever measurements arrived from other
platforms over the network, and it maintains an estimate of the target.
It works only from estimated receiver positions: navigation error on any
platform degrades the estimate, as it would at sea.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from marlin.core.registry import Registry

if TYPE_CHECKING:
    from marlin.platforms.platform import Platform
    from marlin.world import World

Vector = NDArray[np.float64]

#: Bits in one measurement report: three positions, an SNR and a noise level
#: at 32 bits each, a time stamp, a detection flag and a 16-bit header and checksum.
REPORT_BITS = 3 * 32 + 32 + 32 + 32 + 8 + 32
#: Extra bits when a report also carries the sender's estimate of the target (x, y).
ESTIMATE_BITS = 2 * 32


@dataclass(frozen=True)
class Measurement:
    """One passive sonar measurement, as a platform would report it."""

    receiver_position: Vector
    snr_db: float
    detected: bool
    time_s: float
    frequency_hz: float = 0.0
    #: Noise level in the sonar's band (dB re 1 uPa), as the sonar measured it.
    noise_level_db: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "measurement",
            "position": self.receiver_position.tolist(),
            "snr_db": self.snr_db,
            "detected": self.detected,
            "time_s": self.time_s,
            "frequency_hz": self.frequency_hz,
            "noise_level_db": self.noise_level_db,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Measurement:
        return cls(
            np.asarray(payload["position"], dtype=float),
            float(payload["snr_db"]),
            bool(payload["detected"]),
            float(payload["time_s"]),
            float(payload.get("frequency_hz", 0.0)),
            float(payload.get("noise_level_db", 0.0)),
        )


class Estimator(ABC):
    @abstractmethod
    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None: ...

    @abstractmethod
    def predict(self, dt: float, rng: np.random.Generator) -> None:
        """Advance the estimate by ``dt`` seconds with no new information."""

    @abstractmethod
    def update(self, measurement: Measurement, rng: np.random.Generator) -> None:
        """Take in one measurement."""

    def samples(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Weighted points that stand for the belief: positions (N, 2 or more), weights (N,)."""
        raise NotImplementedError(f"{type(self).__name__} gives no samples of its belief")

    @property
    @abstractmethod
    def mean(self) -> Vector:
        """Estimated target position ``[x, y, z]``."""

    @property
    @abstractmethod
    def spread_m(self) -> float:
        """Root-mean-square horizontal distance of the belief from its mean."""


ESTIMATORS: Registry[Estimator] = Registry("estimator")
