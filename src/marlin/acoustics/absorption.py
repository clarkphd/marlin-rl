"""Absorption of sound in sea water."""

from __future__ import annotations

import numpy as np


def thorp_db_per_km(frequency_hz: float) -> float:
    """Thorp's formula (W. H. Thorp, J. Acoust. Soc. Am. 42, 1967), as given by
    Urick (1983) in metric form, valid from about 100 Hz to 50 kHz."""
    f2 = (frequency_hz / 1000.0) ** 2
    return float(0.11 * f2 / (1.0 + f2) + 44.0 * f2 / (4100.0 + f2) + 2.75e-4 * f2 + 0.003)


ABSORPTION = {"none": lambda frequency_hz: 0.0, "thorp": thorp_db_per_km}


def absorption_db(kind: str, frequency_hz: float, path_m: float | np.ndarray) -> float | np.ndarray:
    """Absorption loss over a path length."""
    if kind not in ABSORPTION:
        raise ValueError(f"unknown absorption '{kind}'; use one of {sorted(ABSORPTION)}")
    return ABSORPTION[kind](frequency_hz) * np.asarray(path_m) / 1000.0
