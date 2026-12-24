"""Vector (flat + dict) observation builders.

Both :class:`FlatObservation` and :class:`DictObservation` assemble the
same components from :mod:`~marlin.observation.components`; they differ
only in how the result is shaped (concatenated 1-D vs named dict of arrays).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.config.schema import ObservationConfig
from marlin.observation.components import (
    extract_action_sizes,
    extract_bathymetry,
    date_time_width,
    extract_battery,
    extract_date_time,
    extract_history,
    extract_ocean_bounds,
    extract_platform_location,
    extract_platform_orientation,
    extract_platform_velocity,
    extract_snr,
    extract_source_bearing,
    extract_ssp_profile,
    resolve_norm_ranges,
)

if TYPE_CHECKING:
    from marlin.env.state import EnvState


# ── abstract base ─────────────────────────────────────────────────────


class ObservationBuilder(ABC):
    """Interface for all observation builders."""

    @abstractmethod
    def build_space(self) -> gym.Space:
        """Construct the Gymnasium observation space."""

    @abstractmethod
    def observe(self, state: EnvState) -> NDArray | dict[str, NDArray]:
        """Build one observation from environment state."""


# ── flat observation ──────────────────────────────────────────────────


class FlatObservation(ObservationBuilder):
    """Concatenated 1-D normalised observation vector."""

    def __init__(self, config: ObservationConfig, obs_size: int | None = None) -> None:
        self.config = config
        self._size = obs_size
        self._do_norm = config.normalize
        self._ranges = resolve_norm_ranges(config.norm_ranges)
        self._low_vec: NDArray | None = None

    # Number of samples for variable-length obs components
    _BATHY_SAMPLES: int = 16
    _SSP_SAMPLES: int = 16

    def _ssp_samples(self) -> int:
        """Slots of the sound-speed component: 16 under every encoding but 'fixed', which is sized by
        its depth list, ``len(ssp_fixed_depths_m) * (3 if ssp_fine_channels else 1)`` (72 by default)."""
        cfg = self.config
        if getattr(cfg, "environment_encoding", "absolute") == "fixed":
            depths = getattr(cfg, "ssp_fixed_depths_m", None) or []
            return len(depths) * (3 if getattr(cfg, "ssp_fine_channels", True) else 1)
        return self._SSP_SAMPLES

    # ── prog-v2 (3 Nov 2026): date-time component ──────────────────────────────────────────────────
    def _date_time_samples(self) -> int:
        """Slots of the date-time component: 0 unless ``components.date_time.enabled``, else 2 per feature."""
        dt = getattr(self.config.components, "date_time", None)
        if dt is None or not getattr(dt, "enabled", False):
            return 0
        return date_time_width(dt.day_of_year, dt.hour_of_day)

    def _date_time_slices(self) -> list[tuple[int, int]]:
        """Index range of the date-time component (empty when disabled): right after the sound-speed component."""
        return [(a, b) for name, a, b in self.layout() if name == "date_time"]

    def layout(self) -> list[tuple[str, int, int]]:
        """The flat vector's components in order, as ``(name, start, stop)``; the widths sum to the observation size.

        Order: platform_location, platform_orientation, platform_velocity, ocean_bounds, battery, bathymetry,
        sound_speed_profile, date_time, source_bearing, snr, action_sizes, history (the history is always last, so its SNR
        entries are at ``size - 4 * history_steps + 3 + 4 j``).
        """
        c = self.config.components
        widths = [
            ("platform_location", 3 if c.platform_location else 0),
            ("platform_orientation", 1 if c.platform_orientation else 0),
            ("platform_velocity", 1 if c.platform_velocity else 0),
            ("ocean_bounds", 5 if c.ocean_bounds else 0),
            ("battery", 1),
            ("bathymetry", self._BATHY_SAMPLES if c.bathymetry else 0),
            ("sound_speed_profile", self._ssp_samples() if c.sound_speed_profile else 0),
            ("date_time", self._date_time_samples()),
            ("source_bearing", 2 if c.source_bearing else 0),
            ("snr", 1 if c.snr else 0),
            ("action_sizes", 3 if getattr(c, "action_sizes", False) else 0),
            ("history", c.history_steps * 4),
        ]
        out: list[tuple[str, int, int]] = []
        off = 0
        for name, w in widths:
            if w > 0:
                out.append((name, off, off + w))
                off += w
        return out
    # ── end prog-v2 block ──────────────────────────────────────────────────────────────────────────

    def _compute_size(self) -> int:
        c = self.config.components
        size = 0
        if c.platform_location:
            size += 3
        if c.platform_orientation:
            size += 1
        if c.platform_velocity:
            size += 1
        if c.ocean_bounds:
            size += 5
        size += 1  # battery
        if c.bathymetry:
            size += self._BATHY_SAMPLES
        if c.sound_speed_profile:
            size += self._ssp_samples()
        size += self._date_time_samples()  # prog-v2: 0 unless components.date_time.enabled
        if c.source_bearing:
            size += 2  # sin(θ), cos(θ)
        if c.snr:
            size += 1
        if getattr(c, "action_sizes", False):
            size += 3
        size += c.history_steps * 4
        return size

    def _action_slices(self) -> list[tuple[int, int]]:
        """Index range of the action_sizes component (empty when disabled)."""
        return [(a, b) for name, a, b in self.layout() if name == "action_sizes"]

    def _env_slices(self) -> list[tuple[int, int]]:
        """Index ranges of the bathymetry and sound-speed components, in order."""
        c = self.config.components
        off = (3 if c.platform_location else 0) + (1 if c.platform_orientation else 0)
        off += (1 if c.platform_velocity else 0) + (5 if c.ocean_bounds else 0) + 1  # battery
        out: list[tuple[int, int]] = []
        if c.bathymetry:
            out.append((off, off + self._BATHY_SAMPLES))
            off += self._BATHY_SAMPLES
        if c.sound_speed_profile:
            out.append((off, off + self._ssp_samples()))
        return out

    def _low(self) -> NDArray:
        """Lower bound per component: 0, or -1 for deviation-encoded environmental components."""
        low = np.zeros(self._size, dtype=np.float32)
        if getattr(self.config, "environment_encoding", "absolute") in ("deviation", "deviation_log", "split", "fixed"):
            for a, b in self._env_slices():
                low[a:b] = -1.0
        for a, b in self._date_time_slices():  # prog-v2: sin/cos in [-1, 1]
            low[a:b] = -1.0
        return low

    def build_space(self) -> gym.spaces.Box:
        if self._size is None:
            self._size = self._compute_size()
        return gym.spaces.Box(
            low=self._low() if self._do_norm else -np.inf,
            high=1.0 if self._do_norm else np.inf,
            shape=(self._size,),
            dtype=np.float32,
        )

    def observe(self, state: EnvState) -> NDArray:
        parts = self._extract_parts(state)
        obs = np.concatenate(parts).astype(np.float32)
        if self._size is not None and len(obs) != self._size:
            if len(obs) < self._size:
                obs = np.pad(obs, (0, self._size - len(obs)))
            else:
                obs = obs[: self._size]
        # Runtime integrity checks — catch normalisation or feature bugs
        # before they poison training for hours.
        if not np.all(np.isfinite(obs)):
            bad = np.where(~np.isfinite(obs))[0]
            raise ValueError(
                f"FlatObservation produced non-finite values at indices {bad}: "
                f"obs={obs}"
            )
        if self._do_norm:
            if self._size is None:
                self._size = obs.size
            if self._low_vec is None or self._low_vec.size != obs.size:
                self._low_vec = self._low()
            if np.any(obs < self._low_vec - 1e-5) or obs.max() > 1.0 + 1e-5:
                raise ValueError(
                    f"FlatObservation with normalize=True produced out-of-range "
                    f"values: min={obs.min():.4f}, max={obs.max():.4f}. "
                    f"Check NORM_RANGES in observation/components.py."
                )
        return obs

    # shared component extraction
    def _extract_parts(self, state: EnvState) -> list[NDArray]:
        c = self.config.components
        rng = self._ranges
        parts: list[NDArray] = []
        if c.platform_location:
            parts.append(
                extract_platform_location(
                    state.platform_position, self._do_norm, ranges=rng
                )
            )
        if c.platform_orientation:
            parts.append(
                extract_platform_orientation(
                    state.platform_orientation, self._do_norm, ranges=rng
                )
            )
        if c.platform_velocity:
            parts.append(
                extract_platform_velocity(
                    state.platform_velocity, self._do_norm, ranges=rng
                )
            )
        if c.ocean_bounds:
            parts.append(
                extract_ocean_bounds(
                    state.x_size,
                    state.y_size,
                    state.z_size,
                    self._do_norm,
                    ranges=rng,
                )
            )
        parts.append(extract_battery(state.battery_hours, self._do_norm, ranges=rng))
        cfg = self.config
        if c.bathymetry:
            parts.append(
                extract_bathymetry(
                    state.seabed_section if state.seabed_section is not None else state.bathymetry_grid,
                    self._BATHY_SAMPLES, self._do_norm, ranges=rng,
                    encoding=getattr(cfg, "environment_encoding", "absolute"), reference_depth_m=getattr(cfg, "reference_depth_m", 3900.0),
                    scale_m=getattr(cfg, "depth_deviation_scale_m", 4000.0), depth_min_m=getattr(cfg, "depth_min_m", 10.0),
                )
            )
        if c.sound_speed_profile:
            profile = state.conditioning_profile if state.conditioning_profile is not None else state.ssp_grid
            if state.conditioning_profile is None and getattr(cfg, "ssp_zero_when_idealised", False):
                profile = None  # an idealised ocean carries no environmental information: observe zeros
            depths = state.conditioning_depths if state.conditioning_profile is not None else None
            encoding = getattr(cfg, "environment_encoding", "absolute")
            if depths is None and profile is not None and encoding in ("deviation", "deviation_log", "split", "fixed"):
                depths = np.linspace(0.0, state.z_size, len(profile))
            section = state.seabed_section
            water_depth = float(section[0]) if section is not None and section.size else None
            split_kw = {}
            if encoding == "split":
                split_kw = {
                    "climatology": getattr(state, "climatology_profile", None),
                    "label_depths_m": getattr(cfg, "ssp_label_depths_m", None),
                    "state_depths_m": getattr(cfg, "ssp_state_depths_m", None),
                    "state_knee_m_s": getattr(cfg, "sound_speed_state_knee_m_s", 2.0),
                    "state_scale_m_s": getattr(cfg, "sound_speed_state_scale_m_s", 40.0),
                }
            elif encoding == "fixed":
                split_kw = {
                    "fixed_depths_m": getattr(cfg, "ssp_fixed_depths_m", None),
                    "reference_speed_m_s": getattr(cfg, "ssp_reference_speed_m_s", 1500.0),
                    "half_range_m_s": getattr(cfg, "ssp_half_range_m_s", 60.0),
                    "fine_channels": getattr(cfg, "ssp_fine_channels", True),
                    "fine_period_m_s": getattr(cfg, "ssp_fine_period_m_s", 12.0),
                }
            parts.append(
                extract_ssp_profile(
                    profile, self._ssp_samples(), self._do_norm, ranges=rng, depths=depths,
                    encoding=encoding, axis_speed_m_s=getattr(cfg, "reference_axis_speed_m_s", 1500.0),
                    scale_m_s=getattr(cfg, "sound_speed_deviation_scale_m_s", 50.0), water_depth_m=water_depth, knee_m_s=getattr(cfg, "sound_speed_knee_m_s", 5.0),
                    **split_kw,
                )
            )
        if self._date_time_samples():  # prog-v2: the episode's date and time (zeros without a dated ocean)
            dt = c.date_time
            parts.append(extract_date_time(getattr(state, "episode_datetime", None), dt.day_of_year, dt.hour_of_day))
        if c.source_bearing:
            parts.append(
                extract_source_bearing(
                    state.platform_position, state.source_position, self._do_norm,
                    ranges=rng,
                )
            )
        if c.snr:
            parts.append(extract_snr(state.snr, self._do_norm, ranges=rng))
        if getattr(c, "action_sizes", False):
            parts.append(extract_action_sizes(getattr(state, "action_sizes", None)))
        parts.append(
            extract_history(
                state.info_history, c.history_steps, self._do_norm, ranges=rng
            )
        )
        return parts


# ── dict observation ──────────────────────────────────────────────────


class DictObservation(ObservationBuilder):
    """Dict observation — named arrays for each component."""

    def __init__(self, config: ObservationConfig) -> None:
        enc = getattr(config, "environment_encoding", "absolute")
        if enc in ("split", "fixed"):
            raise NotImplementedError(f"environment_encoding='{enc}' is implemented for the flat observation only")
        if getattr(getattr(config.components, "date_time", None), "enabled", False):
            raise NotImplementedError("the date_time component is implemented for the flat observation only")
        self.config = config
        self._do_norm = config.normalize
        self._ranges = resolve_norm_ranges(config.norm_ranges)

    # Match FlatObservation sample counts
    _BATHY_SAMPLES: int = 16
    _SSP_SAMPLES: int = 16

    def build_space(self) -> gym.spaces.Dict:
        c = self.config.components
        lo = 0.0 if self._do_norm else -1e6
        hi = 1.0 if self._do_norm else 1e6
        lo_env = -1.0 if (self._do_norm and getattr(self.config, "environment_encoding", "absolute") in ("deviation", "deviation_log", "split")) else lo
        spaces: dict[str, gym.Space] = {}

        if c.platform_location:
            spaces["location"] = gym.spaces.Box(lo, hi, shape=(3,), dtype=np.float32)
        if c.platform_orientation:
            spaces["orientation"] = gym.spaces.Box(lo, hi, shape=(1,), dtype=np.float32)
        if c.platform_velocity:
            spaces["velocity"] = gym.spaces.Box(lo, hi, shape=(1,), dtype=np.float32)
        if c.ocean_bounds:
            spaces["bounds"] = gym.spaces.Box(lo, hi, shape=(5,), dtype=np.float32)
        spaces["battery"] = gym.spaces.Box(lo, hi, shape=(1,), dtype=np.float32)
        if c.bathymetry:
            spaces["bathymetry"] = gym.spaces.Box(
                lo_env, hi, shape=(self._BATHY_SAMPLES,), dtype=np.float32
            )
        if c.sound_speed_profile:
            spaces["ssp"] = gym.spaces.Box(
                lo_env, hi, shape=(self._SSP_SAMPLES,), dtype=np.float32
            )
        if c.source_bearing:
            spaces["source_bearing"] = gym.spaces.Box(
                lo, hi, shape=(2,), dtype=np.float32
            )
        if c.snr:
            spaces["snr"] = gym.spaces.Box(lo, hi, shape=(1,), dtype=np.float32)
        spaces["history"] = gym.spaces.Box(
            lo, hi, shape=(c.history_steps * 4,), dtype=np.float32
        )

        return gym.spaces.Dict(spaces)

    def observe(self, state: EnvState) -> dict[str, NDArray]:
        c = self.config.components
        rng = self._ranges
        obs: dict[str, NDArray] = {}

        if c.platform_location:
            obs["location"] = extract_platform_location(
                state.platform_position, self._do_norm, ranges=rng
            )
        if c.platform_orientation:
            obs["orientation"] = extract_platform_orientation(
                state.platform_orientation, self._do_norm, ranges=rng
            )
        if c.platform_velocity:
            obs["velocity"] = extract_platform_velocity(
                state.platform_velocity, self._do_norm, ranges=rng
            )
        if c.ocean_bounds:
            obs["bounds"] = extract_ocean_bounds(
                state.x_size,
                state.y_size,
                state.z_size,
                self._do_norm,
                ranges=rng,
            )
        obs["battery"] = extract_battery(state.battery_hours, self._do_norm, ranges=rng)
        if c.bathymetry:
            obs["bathymetry"] = extract_bathymetry(
                state.bathymetry_grid, self._BATHY_SAMPLES, self._do_norm, ranges=rng,
                encoding=getattr(self.config, "environment_encoding", "absolute"), reference_depth_m=getattr(self.config, "reference_depth_m", 3900.0),
                scale_m=getattr(self.config, "depth_deviation_scale_m", 4000.0), depth_min_m=getattr(self.config, "depth_min_m", 10.0),
            )
        if c.sound_speed_profile:
            obs["ssp"] = extract_ssp_profile(
                state.ssp_grid, self._SSP_SAMPLES, self._do_norm, ranges=rng,
                depths=None if state.ssp_grid is None else np.linspace(0.0, state.z_size, len(state.ssp_grid)),
                encoding=getattr(self.config, "environment_encoding", "absolute"), axis_speed_m_s=getattr(self.config, "reference_axis_speed_m_s", 1500.0),
                scale_m_s=getattr(self.config, "sound_speed_deviation_scale_m_s", 50.0), knee_m_s=getattr(self.config, "sound_speed_knee_m_s", 5.0),
            )
        if c.source_bearing:
            obs["source_bearing"] = extract_source_bearing(
                state.platform_position, state.source_position, self._do_norm,
                ranges=rng,
            )
        if c.snr:
            obs["snr"] = extract_snr(state.snr, self._do_norm, ranges=rng)
        obs["history"] = extract_history(
            state.info_history, c.history_steps, self._do_norm, ranges=rng
        )
        # Runtime integrity checks — as in FlatObservation.
        for key, arr in obs.items():
            if not np.all(np.isfinite(arr)):
                bad = np.where(~np.isfinite(arr))[0]
                raise ValueError(
                    f"DictObservation[{key}] produced non-finite values at "
                    f"indices {bad}: arr={arr}"
                )
            lo_k = -1.0 if (key in ("bathymetry", "ssp") and getattr(self.config, "environment_encoding", "absolute") in ("deviation", "deviation_log")) else 0.0
            if self._do_norm and (arr.min() < lo_k - 1e-5 or arr.max() > 1.0 + 1e-5):
                raise ValueError(
                    f"DictObservation[{key}] with normalize=True produced "
                    f"out-of-range values: min={arr.min():.4f}, "
                    f"max={arr.max():.4f}. Check NORM_RANGES."
                )
        return obs
