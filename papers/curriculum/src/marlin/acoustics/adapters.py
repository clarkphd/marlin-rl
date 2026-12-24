"""Adapters exposing external propagation packages as MARLIN backends.

MARLIN ships fast RL-native propagation (spherical, PyRAM PE). For
scenarios that want classical solvers — ray tracing, normal modes,
wavenumber integration — the :class:`UacpyPropagation` adapter maps a
MARLIN :class:`~marlin.ocean.base.OceanSlice` onto `uacpy
<https://github.com/ErVuL/uacpy>`_, the unified Python API over the
Acoustics Toolbox family (Bellhop, Kraken, Scooter, SPARC, RAM, OASES,
Bounce). One adapter therefore gives MARLIN every solver uacpy wraps::

    {"propagation": {"model": "uacpy", "params": {"backend": "bellhop"}}}

Status: **experimental**. uacpy is an optional dependency (GPL-3.0,
binary solvers built at install time) and is not part of MARLIN's core
install; this adapter is exercised against a mocked uacpy in CI and needs
validation against a real uacpy build before numerical use. The adapter
deliberately raises rather than silently falling back when uacpy is
missing or rejects an input — selecting an external solver is an explicit
modelling decision.

Mapping notes (MARLIN → uacpy):

* Bathymetry: range-dependent profiles are passed as an ``(N, 2)`` array
  of ``[range_m, depth_m]`` rows; flat profiles collapse to a scalar.
* SSP: the source-end profile is passed as ``[depth_m, c_ms]`` rows
  (scalar when isovelocity).
* Seabed: single half-space from the slice's mean sediment properties —
  identical to MARLIN's PyRAM packing (density g/cm³, attenuation dB/λ,
  sound speed = water sound speed at seafloor × sound-speed ratio).
"""

from __future__ import annotations

import logging
import time as _time
from typing import Any

import numpy as np

from marlin.acoustics.base import PropagationBase
from marlin.acoustics.result import PLResult
from marlin.ocean.base import OceanSlice

logger = logging.getLogger(__name__)

#: MARLIN backend key → uacpy model class name.
_BACKEND_CLASSES = {
    "ram": "RAM",
    "bellhop": "Bellhop",
    "kraken": "Kraken",
    "scooter": "Scooter",
    "sparc": "SPARC",
    "oases": "OASES",
}

# Pressure floor when converting complex fields to PL (−400 dB ≙ 1e-20).
_PRESSURE_EPS = 1e-20


def _import_uacpy() -> Any:
    try:
        import uacpy
    except ImportError as exc:  # pragma: no cover — exercised via mock
        raise ImportError(
            "The 'uacpy' propagation backend requires the optional uacpy "
            "package (https://github.com/ErVuL/uacpy, GPL-3.0; builds the "
            "Acoustics Toolbox binaries at install time). Install it "
            "separately, or select one of MARLIN's built-in models: "
            "spherical | pyram | cupyram."
        ) from exc
    return uacpy


class UacpyPropagation(PropagationBase):
    """Run any uacpy-wrapped solver on a MARLIN ocean slice.

    Parameters
    ----------
    backend : str
        Which uacpy model family to run: ``ram`` (PE), ``bellhop`` (rays),
        ``kraken`` (modes), ``scooter`` (wavenumber integration),
        ``sparc``, or ``oases``.
    backend_kwargs : dict, optional
        Keyword arguments forwarded to the uacpy model constructor
        (e.g. ``{"np_pade": 6}`` for RAM).
    environment_name : str
        Label given to the constructed uacpy Environment.
    """

    name = "uacpy"

    def __init__(
        self,
        backend: str = "ram",
        backend_kwargs: dict[str, Any] | None = None,
        environment_name: str = "marlin-slice",
    ) -> None:
        backend = str(backend).strip().lower()
        if backend not in _BACKEND_CLASSES:
            raise ValueError(
                f"Unknown uacpy backend {backend!r}; "
                f"supported: {sorted(_BACKEND_CLASSES)}"
            )
        self.backend = backend
        self.backend_kwargs = dict(backend_kwargs or {})
        self.environment_name = environment_name

    # ── mapping helpers ───────────────────────────────────────────────

    @staticmethod
    def _bathymetry_spec(ocean_slice: OceanSlice) -> Any:
        """Scalar depth if flat, else (N, 2) [range, depth] rows."""
        bathy = np.asarray(ocean_slice.bathymetry, dtype=float)
        if bathy.size == 0:
            raise ValueError("OceanSlice has empty bathymetry.")
        if float(np.ptp(bathy)) < 1e-6:
            return float(bathy[0])
        return np.column_stack([np.asarray(ocean_slice.ranges, dtype=float), bathy])

    @staticmethod
    def _ssp_spec(ocean_slice: OceanSlice) -> Any:
        """Scalar speed if isovelocity, else (N, 2) [depth, speed] rows.

        Uses the source-end (range 0) profile; uacpy environments are
        range-independent in this adapter.
        """
        ss = np.asarray(ocean_slice.sound_speeds, dtype=float)
        profile = ss[0, :]
        if float(np.ptp(ss)) < 1e-9:
            return float(profile[0])
        return np.column_stack(
            [np.asarray(ocean_slice.depths, dtype=float), profile]
        )

    @staticmethod
    def _bottom_spec(uacpy: Any, ocean_slice: OceanSlice) -> Any:
        """Half-space seabed from mean slice sediment (matches PyRAM packing)."""
        mean_density = float(np.mean(ocean_slice.density))
        mean_ssr = float(np.mean(ocean_slice.ssr))
        mean_attn = float(np.mean(ocean_slice.attenuation))
        water_ss_at_bottom = float(np.mean(ocean_slice.sound_speeds[:, -1]))
        return uacpy.BoundaryProperties(
            acoustic_type="half-space",
            sound_speed=water_ss_at_bottom * mean_ssr,
            density=mean_density,
            attenuation=mean_attn,
        )

    @staticmethod
    def _field_to_pl(data: np.ndarray) -> np.ndarray:
        """uacpy Field data → PL in dB (real fields are already PL)."""
        arr = np.asarray(data)
        if np.iscomplexobj(arr):
            return -20.0 * np.log10(np.maximum(np.abs(arr), _PRESSURE_EPS))
        return arr.astype(float)

    # ── PropagationBase API ───────────────────────────────────────────

    def run(
        self,
        ocean_slice: OceanSlice,
        frequency: float,
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        t0 = _time.perf_counter()
        uacpy = _import_uacpy()

        env = uacpy.Environment(
            name=self.environment_name,
            bathymetry=self._bathymetry_spec(ocean_slice),
            ssp=self._ssp_spec(ocean_slice),
            bottom=self._bottom_spec(uacpy, ocean_slice),
        )
        source = uacpy.Source(depth=source_depth, frequency=frequency)
        receiver = uacpy.Receiver(
            depth=np.asarray(ocean_slice.depths, dtype=float),
            range=np.asarray(ocean_slice.ranges, dtype=float),
        )

        model_cls = getattr(uacpy, _BACKEND_CLASSES[self.backend])
        model = model_cls(**self.backend_kwargs)
        field = model.run(env, source, receiver)

        depths_out = np.asarray(field.coords["depth"], dtype=float)
        ranges_out = np.asarray(field.coords["range"], dtype=float)
        pl = self._field_to_pl(field.data)

        # uacpy Fields are (depth, range); MARLIN convention is (range, depth).
        if pl.shape == (len(depths_out), len(ranges_out)):
            pl = pl.T
        elif pl.shape != (len(ranges_out), len(depths_out)):
            raise ValueError(
                f"uacpy returned field shape {pl.shape}, expected "
                f"({len(depths_out)}, {len(ranges_out)}) or transpose."
            )

        ir = int(np.argmin(np.abs(ranges_out - float(ocean_slice.total_range))))
        iz = int(np.argmin(np.abs(depths_out - float(receiver_depth))))
        pl_rx = float(pl[ir, iz])

        return PLResult(
            pl_grid=pl,
            pl_at_receiver=pl_rx,
            ranges=ranges_out,
            depths=depths_out,
            frequency=frequency,
            source_depth=source_depth,
            receiver_depth=receiver_depth,
            runtime_s=_time.perf_counter() - t0,
            model_name=f"uacpy:{self.backend}",
            bathymetry_section=np.asarray(ocean_slice.bathymetry, dtype=float).copy(),
        )
