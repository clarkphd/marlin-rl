"""Sound-speed profiles copied verbatim from acoustics.py (no marlin import)."""
import numpy as np


def profile_surface_duct(depth: float) -> float:
    """Mixed-layer duct with a pronounced near-surface guide."""

    if depth <= 40.0:
        return 1532.0 + 0.16 * depth  # slight positive gradient to trap rays
    if depth <= 120.0:
        return 1538.4 - 0.24 * (depth - 40.0)  # rapid drop into thermocline
    if depth <= 500.0:
        return 1519.2 - 0.012 * (depth - 120.0)
    return 1514.0 - 0.004 * (depth - 500.0)


def profile_thermocline(depth: float) -> float:
    """Idealized strong summer thermocline profile."""

    if depth < 30:
        return 1522.0 - 0.5 * depth
    if depth < 150:
        return 1510.0 - 3.0 * (depth - 30) / 120.0
    if depth < 600:
        return 1480.0 + 0.01 * (depth - 150)
    return 1485.0 + 0.005 * (depth - 600)


def profile_isothermal(depth: float) -> float:
    if depth < 200:
        return 1490.0 - 0.2 * depth / 200.0
    return 1485.0 + 0.008 * (depth - 200)


def profile_munk(depth: float) -> float:
    """Canonical Munk profile with axis near 1300 m depth."""

    c0 = 1500.0
    epsilon = 0.00737
    z_tilde = 2.0 * (depth - 1300.0) / 1300.0
    return c0 * (1.0 + epsilon * (z_tilde + np.exp(-z_tilde) - 1.0))


