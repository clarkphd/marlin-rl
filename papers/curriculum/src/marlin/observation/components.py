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

from collections.abc import Mapping, Sequence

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
    orientation: NDArray, do_norm: bool = True, ranges: RangeMap | None = None
) -> NDArray:
    """Platform orientation as angles."""
    heading = np.arctan2(orientation[1], orientation[0])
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


# ── spatial observation components (bathymetry, SSP, bearing, SNR) ────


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
    The ``"split"`` and ``"fixed"`` encodings keep the log seabed.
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
        if encoding in ("deviation", "deviation_log", "split", "fixed"):
            return arr.astype(np.float32)

    if encoding == "deviation":
        return np.clip((reference_depth_m - arr) / scale_m, -1.0, 1.0).astype(np.float32)
    if encoding in ("deviation_log", "split", "fixed"):  # the split and fixed encodings keep the log seabed
        d = np.maximum(arr, depth_min_m)
        return np.clip(np.log(d / reference_depth_m) / np.log(depth_min_m / reference_depth_m), -1.0, 1.0).astype(np.float32)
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
    climatology: NDArray | None = None,
    label_depths_m: Sequence[float] | None = None,
    state_depths_m: Sequence[float] | None = None,
    state_knee_m_s: float = 2.0,
    state_scale_m_s: float = 40.0,
    fixed_depths_m: Sequence[float] | None = None,
    reference_speed_m_s: float = 1500.0,
    half_range_m_s: float = 60.0,
    fine_channels: bool = True,
    fine_period_m_s: float = 12.0,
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

    With ``encoding="split"`` the first ``len(label_depths_m)`` samples are a
    site label, the deviation_log value of the profile at those fixed depths
    (the deviation from Munk is interpolated in depth, so a Munk column stays
    zero), and the remaining ``len(state_depths_m)`` samples are a day state,
    ``asinh(a / state_knee_m_s) / asinh(state_scale_m_s / state_knee_m_s)``
    with ``a`` the profile minus *climatology* (the site's training median)
    at those fixed depths. Samples deeper than *water_depth_m* or than the
    profile's deepest level are zero; with no profile everything is zero, and
    with no climatology the day state is zero.

    With ``encoding="fixed"`` (31 Oct 2026) the samples are the sound speed
    itself at the fixed depths *fixed_depths_m*, linearly interpolated from
    the profile on its depth grid, against a fixed reference
    c0 = *reference_speed_m_s* with no reference profile and no site median
    behind it. Each depth gives three channels when *fine_channels* is true
    (the default): the coarse channel ``(c(z) - c0) / half_range_m_s`` clipped
    to [-1, 1], a fixed envelope c0 +- half_range (1440-1560 m/s by default,
    which the nine sites' pools, 1448-1557 m/s, never leave), and the fine pair
    ``sin(2 pi (c(z) - c0) / fine_period_m_s)``,
    ``cos(2 pi (c(z) - c0) / fine_period_m_s)``, a phase that turns once every
    *fine_period_m_s* (12 m/s by default), so a 0.1 m/s change moves the fine
    pair by about 0.05 where the coarse channel moves by 0.002, and the coarse
    channel resolves the pair's every-period ambiguity. The layout is all
    coarse values by depth, then all fine_sin by depth, then all fine_cos by
    depth, so ``n_samples`` must be ``3 * len(fixed_depths_m)``; with
    *fine_channels* false the output is the coarse channel alone,
    ``len(fixed_depths_m)`` samples, the original single-channel encoding.
    Samples deeper than *water_depth_m* or than the profile's deepest level are
    -1 in every channel, the lower clip read as "no water": 0 would mean
    c = c0 exactly, and the seabed component carries the depth. With no profile
    every sample is 0, the encoding of a constant c0 column; a Munk column
    therefore observes the non-zero constants of ``c_Munk(z) - c0``.
    """
    if encoding == "fixed":
        if fixed_depths_m is None:
            raise ValueError("extract_ssp_profile: the fixed encoding needs fixed_depths_m")
        zf = np.asarray(fixed_depths_m, dtype=np.float64)
        n_channels = 3 if fine_channels else 1
        if zf.size * n_channels != n_samples:
            raise ValueError(
                f"extract_ssp_profile: fixed_depths_m gives {zf.size} depths x {n_channels} channel(s) = "
                f"{zf.size * n_channels} samples, expected {n_samples}"
            )
        if ssp_grid is None or np.asarray(ssp_grid).size == 0:
            return np.zeros(n_samples, dtype=np.float32)  # a constant c0 column
        if depths is None:
            raise ValueError("extract_ssp_profile: the fixed encoding needs the profile depths")
        c = np.asarray(ssp_grid, dtype=np.float64)
        z = np.asarray(depths, dtype=np.float64)
        floor = float(z[-1]) if water_depth_m is None else min(float(z[-1]), float(water_depth_m))
        dc = np.interp(zf, z, c) - reference_speed_m_s
        coarse = np.clip(dc / half_range_m_s, -1.0, 1.0)
        dry = zf > floor  # below the seabed (or the grid): no water
        if not fine_channels:
            coarse[dry] = -1.0
            return coarse.astype(np.float32)
        phase = 2.0 * np.pi * dc / fine_period_m_s
        out = np.concatenate([coarse, np.sin(phase), np.cos(phase)])
        out[np.tile(dry, 3)] = -1.0
        return out.astype(np.float32)

    if encoding == "split":
        if label_depths_m is None or state_depths_m is None:
            raise ValueError("extract_ssp_profile: the split encoding needs label_depths_m and state_depths_m")
        zl = np.asarray(label_depths_m, dtype=np.float64)
        zs = np.asarray(state_depths_m, dtype=np.float64)
        if zl.size + zs.size != n_samples:
            raise ValueError(f"extract_ssp_profile: split depths give {zl.size + zs.size} samples, expected {n_samples}")
        out = np.zeros(n_samples, dtype=np.float64)
        if ssp_grid is None or np.asarray(ssp_grid).size == 0:
            return out.astype(np.float32)
        if depths is None:
            raise ValueError("extract_ssp_profile: the split encoding needs the profile depths")
        from marlin.ocean.sound_speed import munk_ssp

        c = np.asarray(ssp_grid, dtype=np.float64)
        z = np.asarray(depths, dtype=np.float64)
        floor = float(z[-1]) if water_depth_m is None else min(float(z[-1]), float(water_depth_m))
        raw = np.interp(zl, z, c - munk_ssp(z, c1=axis_speed_m_s))
        label = np.clip(np.arcsinh(raw / knee_m_s) / np.arcsinh(scale_m_s / knee_m_s), -1.0, 1.0)
        label[zl > floor] = 0.0
        out[: zl.size] = label
        if climatology is not None and np.asarray(climatology).size == c.size:
            anomaly = np.interp(zs, z, c - np.asarray(climatology, dtype=np.float64))
            state = np.clip(np.arcsinh(anomaly / state_knee_m_s) / np.arcsinh(state_scale_m_s / state_knee_m_s), -1.0, 1.0)
            state[zs > floor] = 0.0
            out[zl.size:] = state
        return out.astype(np.float32)

    if encoding in ("deviation", "deviation_log"):
        if ssp_grid is None or ssp_grid.size == 0:
            return np.zeros(n_samples, dtype=np.float32)
        if depths is None:
            raise ValueError("extract_ssp_profile: the deviation encoding needs the profile depths")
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


# ── prog-v2 (3 Nov 2026): date-time component ────────────────────────────────────────────────────────


def date_time_width(day_of_year: bool = True, hour_of_day: bool = True) -> int:
    """Slots of the date-time component: two per feature (sin, cos)."""
    return 2 * (int(bool(day_of_year)) + int(bool(hour_of_day)))


def extract_date_time(
    when: np.datetime64 | None,
    day_of_year: bool = True,
    hour_of_day: bool = True,
) -> NDArray:
    """sin and cos of the day of year and of the hour of day of the episode's ocean state.

    ``when`` is the state's time stamp (any ``numpy.datetime64`` unit; UTC). The year phase is
    ``2 pi (doy - 1 + seconds_of_day / 86400) / n_days`` with ``n_days`` 365 or 366, so 1 January
    00:00 is phase 0 and the phase is continuous across the year; the day phase is
    ``2 pi seconds_of_day / 86400``. Layout: ``[sin_doy, cos_doy]`` then ``[sin_hod, cos_hod]``,
    each pair present only when its feature is selected. Values lie in [-1, 1]. With no time stamp
    (an idealised ocean) every slot is 0, which no real date produces for a pair (sin^2 + cos^2 = 1),
    so "no date" stays distinguishable from every date.
    """
    n = date_time_width(day_of_year, hour_of_day)
    if when is None:
        return np.zeros(n, dtype=np.float32)
    t = np.datetime64(when, "s")
    day = t.astype("datetime64[D]")
    year = t.astype("datetime64[Y]")
    seconds_of_day = float((t - day.astype("datetime64[s]")).astype(np.int64))
    doy0 = float((day - year.astype("datetime64[D]")).astype(np.int64))  # 0 on 1 January
    n_days = float(((year + 1).astype("datetime64[D]") - year.astype("datetime64[D]")).astype(np.int64))
    out: list[float] = []
    if day_of_year:
        phase = 2.0 * np.pi * (doy0 + seconds_of_day / 86400.0) / n_days
        out += [np.sin(phase), np.cos(phase)]
    if hour_of_day:
        phase = 2.0 * np.pi * seconds_of_day / 86400.0
        out += [np.sin(phase), np.cos(phase)]
    return np.asarray(out, dtype=np.float32)


# ── end prog-v2 date-time block ──────────────────────────────────────────────────────────────────────


def extract_source_bearing(
    platform_position: NDArray,
    source_position: NDArray | None,
    do_norm: bool = True,
    ranges: RangeMap | None = None,
) -> NDArray:
    """Bearing angle from platform to source (radians).

    Returns ``[sin(θ), cos(θ)]`` so the value wraps smoothly across ±π.
    If source position is unknown, returns ``[0, 0]``.
    """
    if source_position is not None:
        dx = source_position[0] - platform_position[0]
        dy = source_position[1] - platform_position[1]
        theta = np.arctan2(dy, dx)
        arr = np.array([np.sin(theta), np.cos(theta)], dtype=np.float64)
    else:
        arr = np.zeros(2, dtype=np.float64)
    # sin/cos already in [-1, 1]; optionally map to [0, 1]
    if do_norm:
        arr = (arr + 1.0) / 2.0
    return arr.astype(np.float32)


#: Envelopes of the action_sizes component: the steepest pitch action of the campaign (9 degrees at 500 m a step)
#: moves 78 m, so a step of 100 m and a pitch of 15 degrees map to 1.
ACTION_DEPTH_STEP_ENVELOPE_M = 100.0
ACTION_PITCH_ENVELOPE_RAD = float(np.deg2rad(15.0))


def extract_action_sizes(action_sizes: NDArray | None) -> NDArray:
    """Size of the steepest pitch action where the platform is, three slots in [0, 1]: the depth change of one
    step over ``ACTION_DEPTH_STEP_ENVELOPE_M``, the effective pitch angle over ``ACTION_PITCH_ENVELOPE_RAD``, and
    the depth change as a fraction of the depth band the platform may hold (1 where one step crosses it).
    Zeros when the state carries none."""
    if action_sizes is None:
        return np.zeros(3, dtype=np.float32)
    a = np.asarray(action_sizes, dtype=np.float64)
    out = np.array([a[0] / ACTION_DEPTH_STEP_ENVELOPE_M, a[1] / ACTION_PITCH_ENVELOPE_RAD, a[2]])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def extract_snr(
    snr_value: float, do_norm: bool = True, ranges: RangeMap | None = None
) -> NDArray:
    """Current step SNR as a scalar observation."""
    arr = np.array([snr_value], dtype=np.float64)
    if do_norm:
        arr = normalise(arr, "snr", ranges)
    return arr.astype(np.float32)
