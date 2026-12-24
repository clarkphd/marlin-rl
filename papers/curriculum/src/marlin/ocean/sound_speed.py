"""Sound-speed profile functions.

Each function maps ``depths`` (1-D array, metres) to ``sound_speeds`` (m/s).
Some also accept range or (x, y) for spatially varying profiles.

Mackenzie (1981) is the standard empirical equation for real-ocean work.
Munk (1974) canonical profile is used for idealised deep-ocean studies.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "constant_ssp",
    "munk_ssp",
    "mackenzie_ssp",
    "insitu_temperature",
    "mackenzie_ssp_from_potential",
]


def constant_ssp(
    depths: NDArray[np.float64], c0: float = 1500.0
) -> NDArray[np.float64]:
    """Constant sound-speed profile.

    Parameters
    ----------
    depths : ndarray
        Depth values (m), any shape.
    c0 : float
        Constant sound speed (m/s).

    Returns
    -------
    ndarray
        Array of same shape as *depths* filled with *c0*.
    """
    return np.full_like(depths, c0, dtype=np.float64)


def munk_ssp(
    depths: NDArray[np.float64],
    z1: float = 1300.0,
    c1: float = 1500.0,
    epsilon: float = 7.37e-3,
) -> NDArray[np.float64]:
    r"""Munk (1974) canonical deep-ocean sound-speed profile.

    .. math::

        \tilde z = 2\,(z - z_1) / z_1

        c(z) = c_1 \bigl[ 1 + \varepsilon\,(\tilde z - 1 + e^{-\tilde z}) \bigr]

    Parameters
    ----------
    depths : ndarray
        Depth values (m).
    z1 : float
        Channel axis depth (m).
    c1 : float
        Sound speed at channel axis (m/s).
    epsilon : float
        Perturbation parameter.

    Returns
    -------
    ndarray
        Sound speeds (m/s), same shape as *depths*.
    """
    z = np.asarray(depths, dtype=np.float64)
    z_tilde = 2.0 * (z - z1) / z1
    return c1 * (1.0 + epsilon * (z_tilde - 1.0 + np.exp(-z_tilde)))


def mackenzie_ssp(
    temperature: NDArray[np.float64],
    salinity: NDArray[np.float64],
    depth: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Mackenzie (1981) empirical equation for sound speed in seawater.

    .. math::

        c_w = 1448.96 + 4.591\,T - 0.05304\,T^2 + 2.374{\times}10^{-4}\,T^3
              + 1.340\,(S - 35) + 0.01630\,D + 1.675{\times}10^{-7}\,D^2
              - 0.01025\,T\,(S - 35) - 7.139{\times}10^{-13}\,T\,D^3

    Parameters
    ----------
    temperature : ndarray
        **In-situ** temperature (°C).  CMEMS/GLORYS serves *potential*
        temperature (``thetao``); convert it first with
        :func:`insitu_temperature`, or call
        :func:`mackenzie_ssp_from_potential`.
    salinity : ndarray
        Practical salinity (PSU).
    depth : ndarray
        Depth (m).

    Returns
    -------
    ndarray
        Sound speed (m/s).
    """
    T = np.asarray(temperature, dtype=np.float64)
    S = np.asarray(salinity, dtype=np.float64)
    D = np.asarray(depth, dtype=np.float64)

    c = (
        1448.96
        + 4.591 * T
        - 0.05304 * T**2
        + 2.374e-4 * T**3
        + 1.340 * (S - 35.0)
        + 0.01630 * D
        + 1.675e-7 * D**2
        - 0.01025 * T * (S - 35.0)
        - 7.139e-13 * T * D**3
    )
    return c


def insitu_temperature(
    potential_temperature: NDArray[np.float64],
    salinity: NDArray[np.float64],
    depth: NDArray[np.float64],
    latitude: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Convert potential temperature to in-situ temperature (TEOS-10).

    CMEMS/GLORYS serves potential temperature referenced to the surface
    (``thetao``); Mackenzie (1981) is calibrated on in-situ temperature.
    Feeding ``thetao`` straight into :func:`mackenzie_ssp` is an error that
    grows with depth — nil at the surface, about −1.9 m/s at 4800 m in the
    ATL3 patch — so it flattens the deep sound-speed gradient rather than
    just offsetting the profile.

    The chain is the one the ATL3 sound-speed store is built with
    (``pipeline/build_extension_ssp_zarr.py``, gate G2: rmsd 0.5016 m/s for
    potential temperature fed direct, 0.0000 m/s for this conversion).

    Parameters
    ----------
    potential_temperature : ndarray
        Potential temperature (°C), CMEMS ``thetao``.
    salinity : ndarray
        Practical salinity (PSU), CMEMS ``so``.
    depth : ndarray
        Depth (m), positive down.  Broadcast against the fields.
    latitude : ndarray or float
        Latitude (degrees), for the depth-to-pressure conversion.  Broadcast
        against the fields.

    Returns
    -------
    ndarray
        In-situ temperature (°C).
    """
    import gsw

    pressure = gsw.p_from_z(-np.asarray(depth, dtype=np.float64), latitude)
    abs_salinity = gsw.SA_from_SP(salinity, pressure, 0.0, latitude)
    cons_temp = gsw.CT_from_pt(abs_salinity, potential_temperature)
    return gsw.t_from_CT(abs_salinity, cons_temp, pressure)


def mackenzie_ssp_from_potential(
    potential_temperature: NDArray[np.float64],
    salinity: NDArray[np.float64],
    depth: NDArray[np.float64],
    latitude: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Mackenzie sound speed from CMEMS potential temperature.

    Convenience wrapper: :func:`insitu_temperature` then
    :func:`mackenzie_ssp`.  This is the entry point every CMEMS-fed code
    path should use.

    Parameters
    ----------
    potential_temperature : ndarray
        Potential temperature (°C), CMEMS ``thetao``.
    salinity : ndarray
        Practical salinity (PSU), CMEMS ``so``.
    depth : ndarray
        Depth (m), positive down.
    latitude : ndarray or float
        Latitude (degrees).

    Returns
    -------
    ndarray
        Sound speed (m/s).
    """
    t_insitu = insitu_temperature(
        potential_temperature, salinity, depth, latitude
    )
    return mackenzie_ssp(t_insitu, salinity, depth)
