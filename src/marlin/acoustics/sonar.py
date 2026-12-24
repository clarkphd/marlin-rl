"""Sonar equations (R. J. Urick, Principles of Underwater Sound, 3rd ed., 1983)."""

from __future__ import annotations


def passive_snr_db(
    source_level_db: float, loss_db: float, noise_level_db: float, array_gain_db: float = 0.0
) -> float:
    """Passive sonar equation: ``SNR = SL - PL - (NL - AG)``."""
    return source_level_db - loss_db - noise_level_db + array_gain_db
