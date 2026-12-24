"""Bathymetry generation — analytic shapes for idealised environments.

For real-world GEBCO bathymetry loading, see :mod:`marlin.data.gebco`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from marlin.config.enums import BathymetryType
from marlin.config.schema import BathymetryConfig
from marlin.constants import (
    DEFAULT_SEAMOUNT_HEIGHT,
    DEFAULT_SEAMOUNT_SIGMA,
    MIN_WATER_DEPTH,
)

# Numerical floor keeping the water column non-degenerate (see constants).
_MIN_DEPTH = float(MIN_WATER_DEPTH)


def flat_bathymetry(
    x_vals: NDArray, y_vals: NDArray, depth_m: float = 3900.0
) -> NDArray[np.float64]:
    """Return a flat seafloor at *depth_m*.

    Returns
    -------
    ndarray
        Shape ``(Nx, Ny)`` filled with *depth_m*.
    """
    return np.full((len(x_vals), len(y_vals)), depth_m, dtype=np.float64)


def slope_bathymetry(
    x_vals: NDArray,
    y_vals: NDArray,
    depth_m: float = 3900.0,
    grad_x: float = 0.0,
    grad_y: float = 0.0,
) -> NDArray[np.float64]:
    """Linear-gradient bathymetry.

    Parameters
    ----------
    depth_m
        Base depth at origin.
    grad_x, grad_y
        Slope in m depth per m horizontal.
    """
    xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
    bathy = depth_m + grad_x * xx + grad_y * yy
    return np.clip(bathy, _MIN_DEPTH, None).astype(np.float64)


def seamount_bathymetry(
    x_vals: NDArray,
    y_vals: NDArray,
    depth_m: float = 3900.0,
    height_m: float = float(DEFAULT_SEAMOUNT_HEIGHT),
    sigma_m: float = float(DEFAULT_SEAMOUNT_SIGMA),
    center_x: float | None = None,
    center_y: float | None = None,
) -> NDArray[np.float64]:
    """Gaussian seamount rising from a flat floor.

    Parameters
    ----------
    height_m
        Peak height of the seamount.
    sigma_m
        Gaussian width parameter (m).
    center_x, center_y
        Seamount centre; defaults to domain midpoint.
    """
    cx = center_x if center_x is not None else 0.5 * (x_vals[0] + x_vals[-1])
    cy = center_y if center_y is not None else 0.5 * (y_vals[0] + y_vals[-1])
    xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    bathy = depth_m - height_m * np.exp(-r2 / (2 * sigma_m**2))
    return np.clip(bathy, _MIN_DEPTH, None).astype(np.float64)


def add_noise(
    bathy: NDArray[np.float64],
    x_vals: NDArray,
    y_vals: NDArray,
    amplitude_m: float = 0.0,
    wavelength_m: float = 1000.0,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Add small-scale sinusoidal perturbation to bathymetry."""
    if amplitude_m <= 0.0:
        return bathy
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
    phase_x = rng.uniform(0, 2 * np.pi)
    phase_y = rng.uniform(0, 2 * np.pi)
    k = 2 * np.pi / wavelength_m
    noise = amplitude_m * np.sin(k * xx + phase_x) * np.sin(k * yy + phase_y)
    return np.clip(bathy + noise, _MIN_DEPTH, None)


# ── Factory ───────────────────────────────────────────────────────────


def create_bathymetry(
    config: BathymetryConfig,
    x_vals: NDArray,
    y_vals: NDArray,
) -> NDArray[np.float64]:
    """Generate bathymetry from config.

    Parameters
    ----------
    config
        Bathymetry configuration section.
    x_vals, y_vals
        Domain grid axes (m).

    Returns
    -------
    ndarray
        Bathymetry array shape ``(Nx, Ny)``, positive downward.
    """
    btype = config.type

    if btype == BathymetryType.FLAT:
        bathy = flat_bathymetry(x_vals, y_vals, config.depth_m)
    elif btype == BathymetryType.SLOPE:
        bathy = slope_bathymetry(
            x_vals,
            y_vals,
            config.depth_m,
            config.gradient.x,
            config.gradient.y,
        )
    elif btype == BathymetryType.SEAMOUNT:
        bathy = seamount_bathymetry(
            x_vals,
            y_vals,
            config.depth_m,
            height_m=config.seamount.height_m,
            sigma_m=config.seamount.sigma_m,
            center_x=config.seamount.center_x_m,
            center_y=config.seamount.center_y_m,
        )
    else:
        raise ValueError(
            f"bathymetry type '{btype}' is read from data by a real-data ocean; "
            "an idealised ocean takes 'flat', 'slope' or 'seamount'"
        )

    # Optional noise
    bathy = add_noise(
        bathy,
        x_vals,
        y_vals,
        config.noise.amplitude_m,
        config.noise.wavelength_m,
    )
    return bathy
