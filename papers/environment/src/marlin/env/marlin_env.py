"""MARLIN3 Gymnasium environment — thin orchestrator.

Delegates to modular components:

- **Ocean** — spatial grid, SSP, bathymetry, sediment
- **Acoustics** — propagation model → PL
- **Entities** — source, platform (movement + sensor)
- **Noise** — ambient noise model
- **Observation** — obs builder (flat / dict / image)
- **Reward** — reward function
- **Termination** — episode end conditions
- **Rendering** — visualisation (optional)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from marlin.acoustics import PLResult, create_propagation
from marlin.acoustics.cached import CachedPropagation
from marlin.config.enums import PropagationMode
from marlin.config.loader import load_config
from marlin.config.schema import MarlinConfig
from marlin.entities import create_platform, create_source
from marlin.entities.platform import Platform
from marlin.entities.source import Source
from marlin.env.state import EnvState
from marlin.env.termination import TerminationChecker
from marlin.noise import create_noise
from marlin.noise.models import NoiseModel
from marlin.observation import create_observation
from marlin.observation.vector_obs import ObservationBuilder
from marlin.ocean import create_ocean
from marlin.ocean.base import BaseOcean
from marlin.reward import create_reward
from marlin.reward.fisher import FisherInformation
from marlin.reward.rewards import RewardFunction

logger = logging.getLogger(__name__)


#: Pinned start depths that the local water column cannot hold are replaced by
#: this fraction of the column (source: half, platform: a quarter), the rule of
#: the system paper's transfer test at shelf and shallow sites.
SOURCE_SHALLOW_FRACTION = 0.5
PLATFORM_SHALLOW_FRACTION = 0.25


class MarlinEnv(gym.Env):
    """MARLIN3 Gymnasium environment.

    A modular, configurable RL environment for underwater acoustic
    source detection and localisation.

    Parameters
    ----------
    config
        Path to a JSON config file, a dict, or a pre-validated
        :class:`~marlin.config.schema.MarlinConfig`.
    render_mode
        ``"human"`` for interactive display, ``"rgb_array"`` for
        numpy image arrays (for GIF recording).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        config: str | Path | dict | MarlinConfig = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode

        # ── load config ───────────────────────────────────────────────
        if config is None:
            from marlin.config.defaults import DEFAULT_ENV_CONFIG

            self.cfg = load_config(DEFAULT_ENV_CONFIG)
        elif isinstance(config, MarlinConfig):
            self.cfg = config
        elif isinstance(config, dict):
            self.cfg = load_config(config)
        else:
            self.cfg = load_config(config)

        # ── build components ──────────────────────────────────────────
        self._rng = np.random.default_rng()  # re-seeded in reset()
        self.ocean: BaseOcean = create_ocean(self.cfg.ocean)
        self.source: Source = create_source(self.cfg.source, rng=self._rng)
        self.platform: Platform = create_platform(self.cfg.platform, rng=self._rng)
        self.platform.bathymetry_fn = self.ocean.get_bathymetry_at
        self.propagation = create_propagation(self.cfg.propagation)
        self.noise_model: NoiseModel = create_noise(self.cfg.noise, rng=self._rng)
        self.obs_builder: ObservationBuilder = create_observation(self.cfg.observation)
        self.reward_fn: RewardFunction = create_reward(self.cfg.reward)
        movement = self.platform.movement
        self._volumetric = movement is not None and movement.dof == 3
        self.termination = TerminationChecker(self.cfg.termination, depth_limits=self._volumetric)
        self._fisher = FisherInformation.for_reward(self.cfg.reward, self.cfg.platform.sensor)

        # Cached (median) propagation
        self._cached_prop: CachedPropagation | None = None
        if self.cfg.propagation.mode == PropagationMode.MEDIAN:
            self._cached_prop = CachedPropagation(
                self.propagation,
                self.ocean,
                slice_resolution_m=self.cfg.propagation.slice_resolution_m,
            )

        # ── spaces ────────────────────────────────────────────────────
        self.observation_space = self.obs_builder.build_space()

        if movement is not None and movement.n_actions > 0:
            self.action_space = gym.spaces.Discrete(movement.n_actions)
        else:
            self.action_space = gym.spaces.Box(
                low=0.0,
                high=2 * np.pi,
                shape=(1,),
                dtype=np.float32,
            )

        # ── state ─────────────────────────────────────────────────────
        self._step_count = 0
        self._last_pl_result: PLResult | None = None
        self._detection_positions: list[tuple[float, float]] = []
        self._renderer = None
        self._state = self._build_state()

        logger.info(
            "MarlinEnv ready — ocean=%s, prop=%s, obs=%s, reward=%s",
            self.cfg.ocean.type,
            self.cfg.propagation.model,
            self.cfg.observation.type,
            self.cfg.reward.type,
        )

        # Startup diagnostic: one-off observation-space sanity check.
        # Builds an initial observation and reports its range so any
        # normalisation regression is visible in the training log.
        try:
            _init_obs = self.obs_builder.observe(self._state)
            if isinstance(_init_obs, dict):
                mins = {k: float(np.min(v)) for k, v in _init_obs.items()}
                maxs = {k: float(np.max(v)) for k, v in _init_obs.items()}
                logger.info(
                    "Obs diagnostic (normalize=%s): min-by-key=%s, max-by-key=%s",
                    self.cfg.observation.normalize,
                    mins,
                    maxs,
                )
            else:
                logger.info(
                    "Obs diagnostic (normalize=%s): shape=%s, min=%.4f, max=%.4f, mean=%.4f",
                    self.cfg.observation.normalize,
                    _init_obs.shape,
                    float(_init_obs.min()),
                    float(_init_obs.max()),
                    float(_init_obs.mean()),
                )
        except Exception as _e:  # pragma: no cover — diagnostic only
            logger.warning("Obs diagnostic failed: %s", _e)

    # ── Gymnasium API ─────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the environment to the initial state.

        Parameters
        ----------
        seed
            Optional RNG seed.
        options
            Optional per-episode overrides.

        Returns
        -------
        tuple
            ``(observation, info)``
        """
        super().reset(seed=seed)

        # Re-seed the master RNG **in place**. The source, sensor, and
        # noise model hold references to this generator object, so
        # rebinding self._rng to a fresh generator would leave their
        # randomness unseeded across resets (same-seed episodes would
        # then differ whenever a stochastic component draws — found by
        # the seeded-determinism requirement in openspec/specs/
        # reinforcement-learning).
        if seed is not None:
            self._rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state

        self.source.reset()
        self.platform.reset()
        self.noise_model.reset()
        self.reward_fn.reset()
        self._step_count = 0
        self._detection_positions = []

        # SSP mismatch: re-sample the profile, and for a multi-site ocean
        # the site, BEFORE the start positions are drawn, so that the depth
        # rule of _random_start_depth reads the seabed of this episode's
        # site and not the previous one's (found 12 Oct 2026 on the first
        # four-site M1 smoke test).
        from marlin.ocean.mismatch import MismatchOcean
        from marlin.ocean.multisite import MultiSiteOcean

        if isinstance(self.ocean, (MismatchOcean, MultiSiteOcean)):
            self.ocean.resample_ssp(seed)

        # ── Randomise positions if config says "random" ───────────
        self._maybe_randomise_positions()

        # Snapshot the post-randomisation start position so oracle
        # efficiency can be computed at episode end (see step()).
        self._start_position = self.platform.position.copy()

        # Pre-compute median PL if applicable
        if self._cached_prop is not None:
            self._cached_prop.precompute(
                self.source.frequency,
                self.source.xy,
                self.source.depth,
                self.platform.depth,
            )

        # Initial propagation
        pl_result = self._run_propagation()
        noise_level = self.noise_model.sample()
        reading = self.platform.take_reading(
            self.source.source_level,
            noise_level,
            pl_result.pl_at_receiver,
        )

        self._state = self._build_state()
        self._state.snr = reading.snr
        self._state.detected = reading.detected
        self._state.transmission_loss = pl_result.pl_at_receiver
        self._state.update_range()
        self._last_pl_result = pl_result

        obs = self.obs_builder.observe(self._state)
        info = {
            "snr": reading.snr,
            "detected": reading.detected,
            "range_to_source": self._state.range_to_source,
            "noise_level_db": noise_level,
            "noise_components_db": self.noise_model.component_levels(),
        }
        if hasattr(self.ocean, "last_draw"):
            info["profile_draw"] = dict(self.ocean.last_draw)
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute one environment step.

        Parameters
        ----------
        action
            Action from the agent.

        Returns
        -------
        tuple
            ``(obs, reward, terminated, truncated, info)``
        """
        dt = self.cfg.time_step_s
        self._step_count += 1

        # 1. Move platform
        self.platform.take_step(action, dt)

        # Clamp platform x/y to ocean bounds when the termination config
        # disables OOB termination. Without this, a policy that drifts
        # outside the domain would wander indefinitely and receive no
        # feedback. Clipping keeps the platform on the boundary, where
        # subsequent actions can still move it back toward the source.
        if not self.cfg.termination.out_of_bounds:
            self.platform.position[0] = float(
                np.clip(self.platform.position[0], 0.0, self.ocean.x_size)
            )
            self.platform.position[1] = float(
                np.clip(self.platform.position[1], 0.0, self.ocean.y_size)
            )

        # 2. Move source (if mobile)
        bounds = (self.ocean.x_size, self.ocean.y_size)
        self.source.step(dt, bounds)

        # 3. Update state
        self._state = self._build_state()
        self._state.step_count = self._step_count
        self._state.update_range()

        # 4. Check termination
        term_info = self.termination.check(self._state)
        terminated = term_info["terminated"]

        # 5. Propagation & detection
        #
        # The terminal step previously skipped the propagation call and
        # returned "snr": 0.0 by default, which produced a misleading
        # zero at the end of every logged SNR trace.  We now always
        # compute the sonar equation for the current geometry so the
        # terminal step reports the correct received SNR.
        info: dict[str, Any] = {
            "detected": False,
            "snr": 0.0,
            "range_to_source": self._state.range_to_source,
            **term_info,
        }

        pl_result = self._run_propagation()
        noise_level = self.noise_model.sample()
        reading = self.platform.take_reading(
            self.source.source_level,
            noise_level,
            pl_result.pl_at_receiver,
        )
        self._state.snr = reading.snr
        self._state.detected = reading.detected
        self._state.transmission_loss = pl_result.pl_at_receiver
        self._last_pl_result = pl_result
        info["detected"] = reading.detected
        info["snr"] = reading.snr
        info["noise_level_db"] = noise_level
        if self._fisher is not None:
            info["fisher_information"] = self._fisher.at(
                self.platform.position,
                reading.snr,
                loss_at=lambda p: self._run_propagation(p).pl_at_receiver,
                water_depth_at=self.ocean.get_bathymetry_at,
                x_size=self.ocean.x_size,
                y_size=self.ocean.y_size,
            )

        # Track cumulative detection positions for rendering.
        if reading.detected and not terminated:
            pos = self.platform.position
            self._detection_positions.append((float(pos[0]), float(pos[1])))

        # 6. Observation
        obs = self.obs_builder.observe(self._state)

        # 7. Reward
        reward = self.reward_fn.compute(self._state, info)

        # Runtime integrity checks — surface silent reward-pipeline bugs.
        if not np.isfinite(reward):
            raise ValueError(
                f"MarlinEnv reward is non-finite: {reward}. "
                f"Check reward function {type(self.reward_fn).__name__}."
            )
        # Warn (not raise) on large magnitudes — they'll work but critics
        # struggle when reward scale is 1000× obs scale ([0,1]).
        if not hasattr(self, "_reward_warned") and abs(reward) > 10.0:
            import logging

            logging.getLogger("marlin.env").warning(
                "Large reward magnitude detected: %.2f. For stable PPO "
                "training prefer |reward| <= 10 (matches normalised obs "
                "scale). Consider scaling terminal_bonus/step_penalty "
                "in env_config.json.",
                reward,
            )
            self._reward_warned = True

        # Oracle efficiency at episode end — enables evaluating how close
        # the policy is to a straight-line-from-start baseline. Oracle
        # assumes: constant velocity, straight-line bearing to source,
        # stops when it enters the termination range sphere.
        if terminated:
            source_xy = np.asarray(self.source.position[:2], dtype=np.float64)
            start_xy = np.asarray(self._start_position[:2], dtype=np.float64)
            start_dist = float(np.linalg.norm(source_xy - start_xy))
            min_range = float(self.cfg.termination.min_range_m)
            step_m = float(self.platform.velocity) * float(self.cfg.time_step_s)
            if step_m > 0:
                oracle_steps = max(1, int(np.ceil(max(start_dist - min_range, 0.0) / step_m)))
            else:
                oracle_steps = 1
            agent_steps = max(1, int(self._step_count))
            # Oracle efficiency only credited when the agent genuinely
            # reached the termination sphere (not battery timeout / OOB).
            reached_source = bool(info.get("reached_source", False))
            info["oracle_steps"] = oracle_steps
            info["agent_steps"] = agent_steps
            info["start_distance_m"] = start_dist
            info["oracle_efficiency"] = (
                float(oracle_steps / agent_steps) if reached_source else 0.0
            )

        return obs, reward, terminated, False, info

    def render(self) -> NDArray | None:
        """Render the current state.

        Returns
        -------
        ndarray or None
            RGB image array if ``render_mode="rgb_array"``, otherwise ``None``.
        """
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from marlin.rendering.renderer import MarlinRenderer

            self._renderer = MarlinRenderer(self.cfg.rendering, self.render_mode)

        frame = self._renderer.render(
            ocean=self.ocean,
            platform=self.platform,
            source=self.source,
            pl_result=self._last_pl_result,
            state=self._state,
            detections=self._detection_positions,
        )
        # Gymnasium: only "rgb_array" returns the frame.
        return frame if self.render_mode == "rgb_array" else None

    def close(self) -> None:
        """Clean up resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ── internal ──────────────────────────────────────────────────────

    def _run_propagation(self, receiver: NDArray | None = None) -> PLResult:
        """Run acoustic propagation from the source to a receiver.

        The receiver is the platform unless a position ``[x, y, z]`` is given.

        Fast paths
        ----------
        * **Spherical spreading** — analytic scalar PL from slant range;
          avoids the expensive ``ocean.get_slice()`` entirely.
        * **Cached / median** — interpolates from the pre-computed PL
          field using only horizontal range + receiver depth; also
          skips ``ocean.get_slice()``.
        """
        # ── Ultra-fast path: spherical spreading ──────────────────
        from marlin.acoustics.spherical import SphericalSpreading

        if receiver is None:
            receiver = self.platform.position
        if isinstance(self.propagation, SphericalSpreading):
            return self._run_spherical_fast(receiver)

        receiver_xy = (float(receiver[0]), float(receiver[1]))
        receiver_depth = float(receiver[2])

        # ── Fast cached (median) path — range + depth only ─────
        if self._cached_prop is not None and self._cached_prop.is_ready:
            dx = receiver_xy[0] - self.source.position[0]
            dy = receiver_xy[1] - self.source.position[1]
            horiz_range = float(np.sqrt(dx * dx + dy * dy))
            return self._cached_prop.run_at(
                horiz_range,
                receiver_depth,
                self.source.frequency,
                self.source.depth,
            )

        # ── Full propagation (PyRAM / CuPyRAM) ───────────────────
        sl = self.ocean.get_slice(
            self.source.xy,
            receiver_xy,
            resolution=self.cfg.propagation.slice_resolution_m,
            source_depth=self.source.depth,
            receiver_depth=receiver_depth,
        )
        return self.propagation.run(
            sl,
            self.source.frequency,
            self.source.depth,
            receiver_depth,
        )

    def _run_spherical_fast(self, receiver: NDArray) -> PLResult:
        """Analytic spherical PL without building an ocean slice.

        Only computes the scalar PL at the receiver.  The full PL grid
        is generated lazily on :meth:`render` if needed.
        """
        import time as _time

        t0 = _time.perf_counter()

        # 3-D Euclidean distance, clamped at the 1 m source-level
        # reference distance (marlin.constants).
        from marlin.constants import (
            SOURCE_LEVEL_REFERENCE_DISTANCE,
            SPHERICAL_SPREADING_COEFF,
        )

        sp = self.source.position  # [x, y, z]
        pp = receiver
        dx = pp[0] - sp[0]
        dy = pp[1] - sp[1]
        dz = pp[2] - sp[2]
        horiz = np.sqrt(dx * dx + dy * dy)
        r_ref = float(SOURCE_LEVEL_REFERENCE_DISTANCE)
        slant = max(np.sqrt(horiz * horiz + dz * dz), r_ref)
        pl_rx = float(SPHERICAL_SPREADING_COEFF) * float(np.log10(slant / r_ref))

        # Minimal PLResult — avoids allocating large grids each step
        return PLResult(
            pl_grid=np.empty((0, 0)),  # placeholder
            pl_at_receiver=pl_rx,
            ranges=np.array([0.0, horiz]),
            depths=np.array([0.0]),
            frequency=self.source.frequency,
            source_depth=float(sp[2]),
            receiver_depth=float(pp[2]),
            runtime_s=_time.perf_counter() - t0,
            model_name="spherical",
            bathymetry_section=np.array([self.ocean.z_size, self.ocean.z_size]),
        )

    def _build_state(self) -> EnvState:
        """Construct an :class:`EnvState` from current component states."""
        # Environmental observation features (spec: "Environmental
        # observation components describe the local seabed and the
        # conditioning profile"). The seabed section runs from the platform
        # along its heading, first sample the water depth beneath it, so the
        # policy can tell a shelf from an abyssal plain and see the seabed it
        # is heading for. The profile is the ocean's conditioning profile
        # (the ensemble median of a mismatch ocean, the estimate a vehicle
        # would carry), never the true profile of the episode, so the
        # observation does not leak what the policy is meant to be robust to.
        bathy_grid = getattr(self.ocean, "_bathy_2d", None)
        ssp_grid = None
        if self.ocean.sound_speeds is not None:
            ss = self.ocean.sound_speeds
            if ss.ndim == 3:
                # (Nx, Ny, Nz) → centre column, for rendering and image obs
                ssp_grid = ss[ss.shape[0] // 2, ss.shape[1] // 2, :]
            elif ss.ndim == 1:
                ssp_grid = ss
        seabed_section = self._seabed_section()
        conditioning_profile = self._conditioning_profile()
        conditioning_depths = None
        if conditioning_profile is not None:
            z_vals = np.asarray(getattr(self.ocean, "z_vals", np.empty(0)), dtype=float)
            if z_vals.size == conditioning_profile.size:
                conditioning_depths = z_vals

        return EnvState(
            platform_position=self.platform.position.copy(),
            platform_orientation=self.platform.orientation.copy(),
            platform_velocity=self.platform.velocity,
            battery_hours=self.platform.battery_hours,
            info_history=self.platform.info_history,
            source_position=self.source.position.copy(),
            source_level=self.source.source_level,
            frequency=self.source.frequency,
            x_size=self.ocean.x_size,
            y_size=self.ocean.y_size,
            z_size=self.ocean.z_size,
            seabed_depth=self._seabed_depth(),
            step_count=self._step_count,
            bathymetry_grid=bathy_grid,
            ssp_grid=ssp_grid,
            seabed_section=seabed_section,
            conditioning_profile=conditioning_profile,
            conditioning_depths=conditioning_depths,
        )

    # ── Position randomisation (curriculum "random" mode) ─────────

    def _maybe_randomise_positions(self) -> None:
        """If config specifies ``position_m = "random"`` for source or
        platform, sample a random position within the ocean domain.

        Horizontal margins of 5 % are applied so the entity doesn't start
        on the very edge.  Depth is sampled between 50 m and 90 % of local
        bathymetry (or ``z_size``) unless the entity's ``random_depth_m``
        is set, in which case the depth is held at that value and only the
        horizontal position is drawn (constant-depth randomisation).
        """
        margin = 0.05  # 5 % of domain as buffer

        if isinstance(self.cfg.source.position_m, str) and self.cfg.source.position_m == "random":
            x = self._rng.uniform(self.ocean.x_size * margin, self.ocean.x_size * (1 - margin))
            y = self._rng.uniform(self.ocean.y_size * margin, self.ocean.y_size * (1 - margin))
            z = self._random_start_depth(
                x, y, self.cfg.source.random_depth_m, SOURCE_SHALLOW_FRACTION
            )
            self.source.reset(np.array([x, y, z]))
            logger.debug("Source randomised to [%.0f, %.0f, %.0f]", x, y, z)

        if (
            isinstance(self.cfg.platform.position_m, str)
            and self.cfg.platform.position_m == "random"
        ):
            # Enforce a minimum horizontal distance from the source so the
            # platform cannot spawn inside the terminal-range zone (which
            # would hand the agent a free reward) and has meaningful
            # navigation to perform. Reject-sample up to 100 tries.
            min_dist = max(
                3.0 * float(self.cfg.termination.min_range_m),
                0.25 * min(self.ocean.x_size, self.ocean.y_size),
            )
            source_xy = np.asarray(self.source.position[:2], dtype=np.float64)
            x = y = 0.0
            for _attempt in range(100):
                x = self._rng.uniform(
                    self.ocean.x_size * margin,
                    self.ocean.x_size * (1 - margin),
                )
                y = self._rng.uniform(
                    self.ocean.y_size * margin,
                    self.ocean.y_size * (1 - margin),
                )
                if np.linalg.norm(np.array([x, y]) - source_xy) >= min_dist:
                    break
            else:
                logger.warning(
                    "Could not satisfy min_dist=%.0f m from source after "
                    "100 samples; using last candidate.",
                    min_dist,
                )
            z = self._random_start_depth(
                x, y, self.cfg.platform.random_depth_m, PLATFORM_SHALLOW_FRACTION
            )
            self.platform.reset(np.array([x, y, z]))
            logger.debug("Platform randomised to [%.0f, %.0f, %.0f]", x, y, z)

    def _seabed_depth(self) -> float | None:
        """Water depth beneath the platform, when the seabed ending needs it."""
        if not (self.cfg.termination.out_of_bounds and self._volumetric):
            return None
        pos = self.platform.position
        return float(self.ocean.get_bathymetry_at(float(pos[0]), float(pos[1])))

    #: Samples and length of the seabed section observed along the heading.
    SEABED_SECTION_SAMPLES = 16
    SEABED_SECTION_FRACTION = 0.5  # of the shorter domain side

    def _seabed_section(self) -> NDArray[np.float64] | None:
        """Water depth beneath the platform and along its heading.

        ``SEABED_SECTION_SAMPLES`` depths from the platform position out to
        ``SEABED_SECTION_FRACTION`` of the shorter domain side along the
        current heading, the first sample at the platform. Points beyond the
        domain are clamped to its edge, so a platform facing the boundary
        sees the depth at the edge repeated.
        """
        ocean = self.ocean
        if getattr(ocean, "_bathy_interp", None) is None:
            return None
        pos = np.asarray(self.platform.position, dtype=float)
        ori = np.asarray(self.platform.orientation, dtype=float)
        heading = np.arctan2(ori[1], ori[0]) if ori.size >= 2 else 0.0
        length = self.SEABED_SECTION_FRACTION * min(ocean.x_size, ocean.y_size)
        r = np.linspace(0.0, length, self.SEABED_SECTION_SAMPLES)
        x = np.clip(pos[0] + r * np.cos(heading), 0.0, ocean.x_size)
        y = np.clip(pos[1] + r * np.sin(heading), 0.0, ocean.y_size)
        return np.asarray(ocean._bathy_interp(np.column_stack([x, y])), dtype=float)

    def _conditioning_profile(self) -> NDArray[np.float64] | None:
        """The sound speed profile the policy is conditioned on.

        A mismatch or multi-site ocean exposes its ensemble median through
        ``get_median_ssp``; that estimate is observed, not the profile drawn
        for the episode. Other oceans expose the column at the platform.
        """
        ocean = self.ocean
        if hasattr(ocean, "get_conditioning_ssp"):
            return np.asarray(ocean.get_conditioning_ssp(), dtype=float)
        if hasattr(ocean, "get_median_ssp"):
            return np.asarray(ocean.get_median_ssp(), dtype=float)
        if ocean.sound_speeds is None:
            return None
        ss = ocean.sound_speeds
        if ss.ndim == 3:
            if getattr(ocean, "_ss_interp", None) is not None:
                _, prof = ocean.get_ssp_at(
                    float(self.platform.position[0]), float(self.platform.position[1])
                )
                return np.asarray(prof, dtype=float)
            return ss[ss.shape[0] // 2, ss.shape[1] // 2, :]
        return ss if ss.ndim == 1 else None

    def _random_start_depth(
        self, x: float, y: float, fixed: float | None, shallow_fraction: float = 0.9
    ) -> float:
        """Depth for a randomised start at horizontal position (x, y).

        Returns ``fixed`` when the entity config pins ``random_depth_m``,
        unless the water at (x, y) is too shallow for it, in which case the
        depth is ``shallow_fraction`` of the local water column: half for
        the source and a quarter for the platform, the rule of the system
        paper's nine-site transfer test, so that a stage mixing deep and
        shelf sites starts every episode in the water. Otherwise a uniform
        draw between 50 m and 90 % of the local bathymetry (or ``z_size``).
        """
        water = min(self.ocean.z_size, self.ocean.get_bathymetry_at(x, y))
        if fixed is not None:
            return float(min(fixed, water * shallow_fraction))
        z_max = water * 0.9
        return float(self._rng.uniform(50.0, max(60.0, z_max)))


# "Marlin-v3" is registered with Gymnasium in marlin/__init__.py, which
# always runs before this module is imported.
