"""Detectors: from signal-to-noise ratio to a detection decision."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import erfc, erfcinv

from marlin.core.registry import Registry


class Detector(ABC):
    @abstractmethod
    def probability(self, snr_db: float) -> float:
        """Probability of detection at this signal-to-noise ratio."""

    def decide(self, snr_db: float, rng: np.random.Generator) -> bool:
        """One detection decision: a Bernoulli draw at :meth:`probability`."""
        return bool(rng.random() < self.probability(snr_db))


DETECTORS: Registry[Detector] = Registry("detector")


@DETECTORS.register("threshold")
class ThresholdDetector(Detector):
    """Detects whenever the signal-to-noise ratio exceeds the threshold."""

    def __init__(self, threshold_db: float = 10.0) -> None:
        self.threshold_db = float(threshold_db)

    def probability(self, snr_db: float) -> float:
        return 1.0 if snr_db > self.threshold_db else 0.0

    def decide(self, snr_db: float, rng: np.random.Generator) -> bool:
        return snr_db > self.threshold_db


@DETECTORS.register("sigmoid")
class SigmoidDetector(Detector):
    """Logistic detection probability, 0.5 at ``threshold_db``."""

    def __init__(self, threshold_db: float = 10.0, slope_per_db: float = 1.0) -> None:
        self.threshold_db = float(threshold_db)
        self.slope_per_db = float(slope_per_db)

    def probability(self, snr_db: float) -> float:
        return float(1.0 / (1.0 + np.exp(-self.slope_per_db * (snr_db - self.threshold_db))))


@DETECTORS.register("energy")
class EnergyDetector(Detector):
    """Square-law detector integrating ``BT`` independent samples.

    Gaussian approximation in the small-signal regime:
    ``Pd = Q(Q^-1(Pfa) - sqrt(BT) S/N)`` with S/N the in-band power ratio
    (McDonough and Whalen, Detection of Signals in Noise, 2nd ed., 1995,
    ch. 9; Urick 1983, ch. 12).
    """

    def __init__(self, false_alarm_probability: float = 1e-4, time_bandwidth: float = 1.0) -> None:
        if not 0.0 < false_alarm_probability < 1.0:
            raise ValueError("false_alarm_probability must be in (0, 1)")
        if time_bandwidth < 1.0:
            raise ValueError("time_bandwidth must be at least 1")
        self.false_alarm_probability = float(false_alarm_probability)
        self.time_bandwidth = float(time_bandwidth)
        self._threshold = np.sqrt(2.0) * erfcinv(2.0 * self.false_alarm_probability)

    def probability(self, snr_db: float) -> float:
        argument = self._threshold - np.sqrt(self.time_bandwidth) * 10.0 ** (snr_db / 10.0)
        return float(np.clip(0.5 * erfc(argument / np.sqrt(2.0)), 0.0, 1.0))
