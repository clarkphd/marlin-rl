"""Propagation-loss result container."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray


@dataclasses.dataclass(slots=True)
class PLResult:
    """Output of an acoustic propagation run.

    Attributes
    ----------
    pl_grid : NDArray[np.float64]
        Propagation loss field, shape ``(Nr, Nz)``, in dB.
    pl_at_receiver : float
        PL (dB) at the receiver position.
    ranges : NDArray[np.float64]
        Range axis (m), shape ``(Nr,)``.
    depths : NDArray[np.float64]
        Depth axis (m), shape ``(Nz,)``.
    frequency : float
        Source frequency (Hz).
    source_depth : float
        Source depth (m).
    receiver_depth : float
        Receiver depth (m).
    runtime_s : float
        Wall-clock time for the propagation run (s).
    model_name : str
        Name of the propagation model used.
    reference_speed : float
        Reference sound speed c₀ (m/s) used by the model.
    """

    pl_grid: NDArray[np.float64]
    pl_at_receiver: float
    ranges: NDArray[np.float64]
    depths: NDArray[np.float64]
    frequency: float
    source_depth: float
    receiver_depth: float
    runtime_s: float = 0.0
    model_name: str = ""
    reference_speed: float = 1500.0
    bathymetry_section: NDArray[np.float64] | None = None
