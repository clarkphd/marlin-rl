"""Water-column volume absorption models.

Parabolic-equation solvers (RAM/PyRAM) here model geometric spreading,
refraction, and seabed interaction but not frequency-dependent volume
absorption in the water column. That absorption is, to good approximation, a
range-proportional term  α(f)·r  (dB) that can be added analytically to the
transmission-loss field.

Two standard parameterisations are provided:

* :func:`thorp_absorption` — Thorp (1967), frequency-only (with an optional
  small pressure correction). Valid ~0.1–3 kHz; the practical default when only
  the sound-speed profile is available.
* :func:`francois_garrison_absorption` — Francois & Garrison (1982), the full
  boric-acid / MgSO₄ / pure-water formulation depending on temperature,
  salinity, pH and depth. Use when T/S profiles are available (captures the
  weak regime dependence of absorption).

All coefficients are returned in **dB/km**.

References
----------
Thorp, W. H. (1967). Analytic description of the low-frequency attenuation
    coefficient. J. Acoust. Soc. Am. 42(1), 270.
Francois, R. E. & Garrison, G. R. (1982). Sound absorption based on ocean
    measurements. Part II. J. Acoust. Soc. Am. 72(6), 1879–1890.
Ainslie, M. A. & McColm, J. G. (1998). A simplified formula for viscous and
    chemical absorption in sea water. J. Acoust. Soc. Am. 103(3), 1671–1672.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def thorp_absorption(frequency_hz: ArrayLike, depth_m: ArrayLike = 0.0) -> NDArray[np.float64]:
    """Thorp (1967) absorption coefficient in **dB/km**.

    Parameters
    ----------
    frequency_hz
        Acoustic frequency (Hz).
    depth_m
        Depth (m); applies the Schulkin and Marsh (1962, JASA 34:864)
        pressure reduction ``1 - 6.54e-4 P`` with ``P`` the hydrostatic
        pressure in kg/cm² (one kg/cm² per 10 m of sea water), i.e. about
        6.5 %/km. Urick (1983) quotes the same factor as
        ``1 - 1.93e-5 d`` with ``d`` in feet; until 2026-09-16 that per-foot
        coefficient was applied to metres, understating the reduction by
        3.3 times.
    """
    f = np.asarray(frequency_hz, dtype=float) / 1000.0   # kHz
    alpha = (
        0.11 * f**2 / (1.0 + f**2)
        + 44.0 * f**2 / (4100.0 + f**2)
        + 2.75e-4 * f**2
        + 0.003
    )
    pressure = 1.0 - 6.54e-4 * (np.asarray(depth_m, dtype=float) / 10.0)
    return alpha * pressure


def francois_garrison_absorption(
    frequency_hz: ArrayLike,
    temperature_c: float = 10.0,
    salinity_psu: float = 35.0,
    depth_m: float = 100.0,
    ph: float = 8.0,
) -> NDArray[np.float64]:
    """Francois & Garrison (1982) absorption coefficient in **dB/km**."""
    f = np.asarray(frequency_hz, dtype=float) / 1000.0   # kHz
    T = float(temperature_c)
    S = float(salinity_psu)
    D = float(depth_m)
    c = 1412.0 + 3.21 * T + 1.19 * S + 0.0167 * D        # sound speed (m/s)

    # Boric acid relaxation
    A1 = 8.86 / c * 10 ** (0.78 * ph - 5)
    f1 = 2.8 * np.sqrt(S / 35.0) * 10 ** (4 - 1245.0 / (T + 273.0))
    term1 = A1 * 1.0 * f1 * f**2 / (f1**2 + f**2)

    # Magnesium sulphate relaxation
    A2 = 21.44 * S / c * (1.0 + 0.025 * T)
    P2 = 1.0 - 1.37e-4 * D + 6.2e-9 * D**2
    f2 = (8.17 * 10 ** (8 - 1990.0 / (T + 273.0))) / (1.0 + 0.0018 * (S - 35.0))
    term2 = A2 * P2 * f2 * f**2 / (f2**2 + f**2)

    # Pure-water viscous absorption
    if T <= 20.0:
        A3 = 4.937e-4 - 2.59e-5 * T + 9.11e-7 * T**2 - 1.50e-8 * T**3
    else:
        A3 = 3.964e-4 - 1.146e-5 * T + 1.45e-7 * T**2 - 6.50e-10 * T**3
    P3 = 1.0 - 3.83e-5 * D + 4.9e-10 * D**2
    term3 = A3 * P3 * f**2

    return term1 + term2 + term3


def apply_volume_absorption(pl_db: NDArray, ranges_m: NDArray,
                            alpha_db_per_km: float) -> NDArray:
    """Add range-proportional volume absorption to a PL field.

    ``pl_db`` may be a 1-D PL(range) line or a 2-D (Nr, Nz) grid (absorption is
    broadcast along the range axis, which must be axis 0 for the 2-D case).
    """
    add = alpha_db_per_km * (np.asarray(ranges_m, dtype=float) / 1000.0)
    pl = np.asarray(pl_db, dtype=float)
    if pl.ndim == 2:
        return pl + add[:, None]
    return pl + add
