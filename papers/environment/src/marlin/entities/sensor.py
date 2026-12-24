"""Sensor models — threshold and sigmoid detection.

Detection logic delegates to :mod:`marlin.noise.detection` to avoid
duplicating the SNR / sigmoid equations.  All stochastic sensors accept
a seeded :class:`numpy.random.Generator` for reproducibility.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod

import numpy as np

from marlin.noise.detection import (
    compute_snr,
    detection_probability_roc,
    detection_probability_sigmoid,
)


@dataclasses.dataclass(frozen=True, slots=True)
class SensorReading:
    """Result of one sensor measurement."""

    snr: float
    detected: bool
    probability: float


class Sensor(ABC):
    """Abstract sensor."""

    @abstractmethod
    def take_reading(
        self,
        source_level: float,
        noise_level: float,
        transmission_loss: float,
    ) -> SensorReading:
        """Take a single measurement."""


class ThresholdSensor(Sensor):
    """Hard-threshold detector: detected if SNR > threshold.

    Parameters
    ----------
    threshold_db : float
        Detection threshold (dB).
    stochastic : bool
        If True, add Gaussian noise to the SNR before comparison.
    noise_std : float
        Standard deviation of measurement noise (dB).
    rng : numpy.random.Generator or None
        Seeded RNG for reproducibility.  Falls back to default if *None*.
    """

    def __init__(
        self,
        threshold_db: float = 12.0,
        stochastic: bool = False,
        noise_std: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.threshold_db = threshold_db
        self.stochastic = stochastic
        self.noise_std = noise_std
        self._rng = rng or np.random.default_rng()

    def take_reading(
        self,
        source_level: float,
        noise_level: float,
        transmission_loss: float,
    ) -> SensorReading:
        snr = compute_snr(source_level, noise_level, transmission_loss)
        if self.stochastic:
            snr += float(self._rng.normal(0, self.noise_std))
        detected = snr > self.threshold_db
        prob = 1.0 if detected else 0.0
        return SensorReading(snr=snr, detected=detected, probability=prob)


class SigmoidSensor(Sensor):
    """Sigmoid (soft) detector with tunable slope.

    Parameters
    ----------
    threshold_db : float
        Centre of the sigmoid (50 % detection).
    slope : float
        Steepness of the transition.
    stochastic : bool
        If True, sample a Bernoulli with probability P_d.
    rng : numpy.random.Generator or None
        Seeded RNG.
    """

    def __init__(
        self,
        threshold_db: float = 12.0,
        slope: float = 1.0,
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.threshold_db = threshold_db
        self.slope = slope
        self.stochastic = stochastic
        self._rng = rng or np.random.default_rng()

    def take_reading(
        self,
        source_level: float,
        noise_level: float,
        transmission_loss: float,
    ) -> SensorReading:
        snr = compute_snr(source_level, noise_level, transmission_loss)
        prob = detection_probability_sigmoid(snr, self.threshold_db, self.slope)
        detected = bool(self._rng.random() < prob) if self.stochastic else prob > 0.5
        return SensorReading(snr=snr, detected=detected, probability=float(prob))


class ROCSensor(Sensor):
    """Energy-detector sensor using ROC-based probability of correct detection.

    Models a square-law (energy) detector characterised by its false-alarm
    rate and bandwidth–time product.  Detection probability follows the
    Gaussian approximation to the chi-squared detector, producing realistic
    ROC curves.

    Parameters
    ----------
    p_fa : float
        Probability of false alarm, ∈ (0, 1).
    bandwidth_time_product : float
        Bandwidth × integration time (number of independent samples, ≥ 1).
    stochastic : bool
        If True, sample a Bernoulli with probability *P_cd*.
    rng : numpy.random.Generator or None
        Seeded RNG.
    """

    def __init__(
        self,
        p_fa: float = 1e-4,
        bandwidth_time_product: float = 1.0,
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.p_fa = p_fa
        self.bandwidth_time_product = bandwidth_time_product
        self.stochastic = stochastic
        self._rng = rng or np.random.default_rng()

    def take_reading(
        self,
        source_level: float,
        noise_level: float,
        transmission_loss: float,
    ) -> SensorReading:
        snr = compute_snr(source_level, noise_level, transmission_loss)
        prob = detection_probability_roc(
            snr,
            self.p_fa,
            self.bandwidth_time_product,
        )
        detected = bool(self._rng.random() < prob) if self.stochastic else bool(prob > 0.5)
        return SensorReading(snr=snr, detected=detected, probability=float(prob))
