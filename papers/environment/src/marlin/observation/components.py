"""Individual observation components.

Each component extracts a specific piece of information from the environment
state and returns it as a 1-D numpy array.  Components are composed by
:class:`FlatObservation` and :class:`DictObservation`.

Normalisation: observations are min–max scaled to [0, 1] using the fixed
scenario envelopes documented (with units and provenance) in
:data:`marlin.constants.NORM_BOUNDS`. Fixed envelopes — rather than
per-episode statistics — keep the meaning of each input identical across
curriculum stages and training runs. Individual envelopes can be
overridden per run via ``observation.norm_ranges`` in config; the builders
thread the merged ranges into every extractor.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from marlin.constants import NORM_BOUNDS, REFERENCE_SOUND_SPEED

# ── normalisation ranges ──────────────────────────────────────────────
#
# Single source of truth is marlin.constants.NORM_BOUNDS; this dict keeps
# the historical name and (lo, hi) tuple format used throughout the
# observation builders.

NORM_RANGES: dict[str, tuple[float, float]] = {
    key: bound.bounds for key, bound in NORM_BOUNDS.items()
}

RangeMap = Mapping[str, tuple[float, float]]


def resolve_norm_ranges(overrides: RangeMap | None = None) -> dict[str, tuple[float, float]]:
    """Merge per-run overrides (``observation.norm_ranges``) over defaults."""
    merged = dict(NORM_RANGES)
    if overrides:
        for key, bounds in overrides.items():
            merged[key] = (float(bounds[0]), float(bounds[1]))
    return merged


def normalise(value: NDArray, key: str, ranges: RangeMap | None = None) -> NDArray:
    """Normalise *value* to [0, 1] using the envelope registered for *key*."""
    lo, hi = (ranges or NORM_RANGES).get(key, (0.0, 1.0))
    return np.clip((value - lo) / (hi - lo + 1e-12), 0.0, 1.0)


# ── component extractors ─────────────────────────────────────────────


def extract_platform_location(
    position: NDArray, do_norm: bool = True, ranges: RangeMap | None = None
) -> NDArray:
    """Platform [x, y, z] → normalised array."""
    out = position.copy().astype(np.float64)
    if do_norm:
        out[:2] = normalise(out[:2], "position_xy", ranges)
        if len(out) > 2:
            out[2:3] = normalise(out[2:3], "position_z", ranges)
    return out.astype(np.float32)


def extract_platform_orientation(
    orientation: NDArray,
    do_norm: bool = True,
    ranges: RangeMap | None = None,
    encoding: str = "angle",
) -> NDArray:
    """Platform heading, as one angle or as ``[sin(θ), cos(θ)]``.

    The single angle is discontinuous where it wraps at ±π. The pair is
    continuous across the wrap; normalised, it is mapped from [-1, 1] to
    [0, 1].
    """
    heading = np.arctan2(orientation[1], orientation[0])
    if encoding == "sincos":
        arr = np.array([np.sin(heading), np.cos(heading)], dtype=np.float64)
        if do_norm:
            arr = (arr + 1.0) / 2.0
        return arr.astype(np.float32)
    arr = np.array([heading], dtype=np.float64)
    if do_norm:
        arr = normalise(arr, "orientation", ranges)
    return arr.astype(np.float32)


def extract_platform_velocity(
    velocity: float, do_norm: bool = True, ranges: RangeMap | None = None
) -> NDArray:
    """Platform speed as scalar."""
    arr = np.array([velocity], dtype=np.float64)
    if do_norm:
        arr = normalise(arr, "velocity", ranges)
    return arr.astype(np.float32)


def extract_battery(
    battery_hours: float, do_norm: bool = True, ranges: RangeMap | None = None
) -> NDArray:
    """Battery remaining as scalar."""
    arr = np.array([battery_hours], dtype=np.float64)
    if do_norm:
        arr = normalise(arr, "battery", ranges)
    return arr.astype(np.float32)


def extract_ocean_bounds(
    x_size: float,
    y_size: float,
    z_size: float,
    do_norm: bool = True,
    ranges: RangeMap | None = None,
) -> NDArray:
    """Domain extent [x_min, x_max, y_min, y_max, z_max]."""
    arr = np.array([0.0, x_size, 0.0, y_size, z_size], dtype=np.float64)
    if do_norm:
        arr[:4] = normalise(arr[:4], "position_xy", ranges)
        arr[4:] = normalise(arr[4:], "position_z", ranges)
    return arr.astype(np.float32)


def extract_history(
    info_history: list,
    n_steps: int = 2,
    do_norm: bool = True,
    ranges: RangeMap | None = None,
) -> NDArray:
    """Extract position + SNR from recent history.

    Returns a flat array of ``n_steps × (ndim + 1)`` values.
    """
    components = []
    ndim = 3
    for i in range(-n_steps, 0):
        if -i <= len(info_history):
            h = info_history[i]
            pos = np.array(h["position"], dtype=np.float64)
            snr = np.array([h.get("snr", 0.0)], dtype=np.float64)
        else:
            # Pad with zeros
            pos = np.zeros(ndim, dtype=np.float64)
            snr = np.zeros(1, dtype=np.float64)
        if do_norm:
            pos[:2] = normalise(pos[:2], "position_xy", ranges)
            if len(pos) > 2:
                pos[2:] = normalise(pos[2:], "position_z", ranges)
            snr = normalise(snr, "snr", ranges)
        components.extend([pos, snr])
    return np.concatenate(components).astype(np.float32)


# ── spatial observation components (bathymetry, SSP, SNR) ─────────────


def extract_bathymetry(
    bathymetry_grid: NDArray | None,
    n_samples: int = 16,
    do_norm: bool = True,
    ranges: RangeMap | None = None,
    *,
    encoding: str = "absolute",
    reference_depth_m: float = 3900.0,
    scale_m: float = 4000.0,
    depth_min_m: float = 10.0,
) -> NDArray:
    """Extract a down-sampled bathymetry profile.

    If the full 2-D grid is available, take a centre-row slice and
    linearly resample to *n_samples* values.  Otherwise return zeros.

    With ``encoding="deviation"`` the samples are the shoaling relative to
    the reference ocean, ``(reference_depth_m - depth) / scale_m`` clipped
    to [-1, 1]: zero at the reference depth, positive over a shelf. With
    ``encoding="deviation_log"`` they are ``log(depth / reference_depth_m)``
    scaled so that ``depth_min_m`` maps to +1, clipped to [-1, 1], which
    keeps a 50 m and a 130 m column apart where the linear form saturates.
    """
    if bathymetry_grid is not None and bathymetry_grid.size > 0:
        # Take a profile along the centre of y-axis
        if bathymetry_grid.ndim == 2:
            profile = bathymetry_grid[:, bathymetry_grid.shape[1] // 2]
        else:
            profile = bathymetry_grid.ravel()
        # Downsample to fixed length
        indices = np.linspace(0, len(profile) - 1, n_samples).astype(int)
        arr = profile[indices].astype(np.float64)
    else:
        arr = np.zeros(n_samples, dtype=np.float64)
        if encoding in ("deviation", "deviation_log"):
            return arr.astype(np.float32)

    if encoding == "deviation":
        return np.clip((reference_depth_m - arr) / scale_m, -1.0, 1.0).astype(np.float32)
    if encoding == "deviation_log":
        d = np.maximum(arr, depth_min_m)
        return np.clip(
            np.log(d / reference_depth_m) / np.log(depth_min_m / reference_depth_m), -1.0, 1.0
        ).astype(np.float32)
    if do_norm:
        arr = normalise(arr, "position_z", ranges)
    return arr.astype(np.float32)


def extract_ssp_profile(
    ssp_grid: NDArray | None,
    n_samples: int = 16,
    do_norm: bool = True,
    ranges: RangeMap | None = None,
    *,
    depths: NDArray | None = None,
    encoding: str = "absolute",
    axis_speed_m_s: float = 1500.0,
    scale_m_s: float = 50.0,
    water_depth_m: float | None = None,
    knee_m_s: float = 5.0,
) -> NDArray:
    """Extract a down-sampled sound-speed depth profile.

    *ssp_grid* is a 1-D array of sound-speed values vs depth.
    Resampled to *n_samples* for a fixed-size observation.  When no grid
    is available the profile is filled with the nominal reference sound
    speed (:data:`marlin.constants.REFERENCE_SOUND_SPEED`).

    With ``encoding="deviation"`` the samples are
    ``(c(z) - c_Munk(z)) / scale_m_s`` clipped to [-1, 1], the Munk profile
    with axis speed *axis_speed_m_s* evaluated at the sample *depths*, so a
    reference-ocean profile observes as zeros, as does a missing profile.
    Samples deeper than *water_depth_m*, where the grid holds padding below
    the seabed, are zero too. With ``encoding="deviation_log"`` the deviation
    is compressed, ``asinh(dev / knee_m_s) / asinh(scale_m_s / knee_m_s)``,
    linear below the knee and reaching +-1 at +-scale_m_s, so a shelf profile
    50 m/s below the Munk surface value stays resolved.
    """
    if encoding in ("deviation", "deviation_log"):
        if ssp_grid is None or ssp_grid.size == 0:
            return np.zeros(n_samples, dtype=np.float32)
        if depths is None:
            raise ValueError(
                "extract_ssp_profile: the deviation encoding needs the profile depths"
            )
        from marlin.ocean.sound_speed import munk_ssp

        indices = np.linspace(0, len(ssp_grid) - 1, n_samples).astype(int)
        values = np.asarray(ssp_grid, dtype=np.float64)[indices]
        z = np.asarray(depths, dtype=np.float64)[indices]
        raw = values - munk_ssp(z, c1=axis_speed_m_s)
        if encoding == "deviation_log":
            dev = np.clip(np.arcsinh(raw / knee_m_s) / np.arcsinh(scale_m_s / knee_m_s), -1.0, 1.0)
        else:
            dev = np.clip(raw / scale_m_s, -1.0, 1.0)
        if water_depth_m is not None:
            dev[z > water_depth_m] = 0.0
        return dev.astype(np.float32)

    if ssp_grid is not None and ssp_grid.size > 0:
        indices = np.linspace(0, len(ssp_grid) - 1, n_samples).astype(int)
        arr = ssp_grid[indices].astype(np.float64)
    else:
        arr = np.full(n_samples, float(REFERENCE_SOUND_SPEED), dtype=np.float64)

    if do_norm:
        arr = normalise(arr, "sound_speed", ranges)
    return arr.astype(np.float32)


def extract_snr(snr_value: float, do_norm: bool = True, ranges: RangeMap | None = None) -> NDArray:
    """Current step SNR as a scalar observation."""
    arr = np.array([snr_value], dtype=np.float64)
    if do_norm:
        arr = normalise(arr, "snr", ranges)
    return arr.astype(np.float32)
