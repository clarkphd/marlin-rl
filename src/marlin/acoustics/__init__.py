"""Sonar equations, ambient noise and detection."""

from marlin.acoustics.detection import DETECTORS, Detector
from marlin.acoustics.noise import NOISE, NoiseModel
from marlin.acoustics.sonar import passive_snr_db

__all__ = ["DETECTORS", "NOISE", "Detector", "NoiseModel", "passive_snr_db"]
