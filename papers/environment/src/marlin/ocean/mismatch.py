"""SSP mismatch ocean — real ocean that swaps its SSP each episode.

Extends :class:`~marlin.ocean.real.RealOcean` to replace the sound-speed
field on each call to :meth:`resample_ssp`, using profiles drawn from
:class:`~marlin.ocean.ssp_sampler.SSPMismatchSampler`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.real import RealOcean
from marlin.ocean.ssp_sampler import SSPMismatchSampler

if TYPE_CHECKING:
    from marlin.config.schema import OceanConfig

logger = logging.getLogger(__name__)


def blend_profile(
    median: NDArray[np.float64],
    sample: NDArray[np.float64],
    scale: float,
) -> NDArray[np.float64]:
    r"""Scale a sampled profile's deviation from the median.

    .. math:: c_{\text{eff}}(z) = c_{\text{med}}(z)
        + \lambda \,(c_{\text{sample}}(z) - c_{\text{med}}(z))

    The pooled mismatch standard deviation scales linearly
    (:math:`\sigma_{\text{eff}} = \lambda\,\sigma_{\text{pool}}`) while the
    vertical structure of the real profile is preserved.  λ = 1 returns the
    sample unchanged; λ = 0 returns the median.  This is the severity axis
    used to ramp environmental randomisation in mismatch curricula.
    """
    return median + scale * (sample - median)


def _resolve_pool_path(path: str | None) -> Path | None:
    """The profile pool file named by ``ssp_mismatch.profile_cache``.

    A relative path is resolved against the repository root (the parent of
    ``src``), so a configuration archived with a repository-relative path
    loads the same pool from any working directory; a path that exists only
    relative to the working directory is accepted as a fallback. A pool that
    has to be built is saved at the root-resolved path. Until 23 Sep 2026 the
    path was taken relative to the working directory only, and a run started
    elsewhere rebuilt a different pool from CMEMS and saved it there without
    saying so.
    """
    if not path:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    root = Path(__file__).resolve().parents[3]
    if (root / p).exists():
        return root / p
    if (Path.cwd() / p).exists():
        return Path.cwd() / p
    return root / p


class MismatchOcean(RealOcean):
    """Real ocean with per-episode SSP mismatch.

    On :meth:`resample_ssp`, the 3-D sound-speed field is rebuilt using a
    randomly sampled profile from the mismatch library, while bathymetry and
    sediment stay fixed.

    Parameters
    ----------
    config
        Must have ``ocean.type = "mismatch"`` and ``ssp_mismatch.enabled = True``.
    """

    def __init__(self, config: OceanConfig) -> None:
        super().__init__(config)

        # Build or load the mismatch sampler
        mismatch = config.ssp_mismatch
        self._sampler = SSPMismatchSampler()

        pool_path = _resolve_pool_path(mismatch.profile_cache)
        if pool_path is not None and pool_path.exists():
            self._sampler.load(str(pool_path))
        else:
            if mismatch.profile_cache:
                logger.warning(
                    "SSP profile pool %s not found (tried the working directory and the "
                    "repository root); building a new pool from CMEMS, which is not the "
                    "archived one.",
                    mismatch.profile_cache,
                )
            logger.info("Building SSP mismatch profiles from CMEMS...")
            reg = config.region
            n_days = mismatch.n_profiles
            if mismatch.sigma_target is not None:
                # Histogram matching selects n_profiles out of a larger
                # candidate pool; without the surplus it is a no-op.
                n_days = mismatch.n_candidates or min(4 * mismatch.n_profiles, 1400)
            self._sampler.build_from_region(
                lat_min=reg.lat_min,
                lat_max=reg.lat_max,
                lon_min=reg.lon_min,
                lon_max=reg.lon_max,
                year=config.time.year,
                n_days=n_days,
                target_depths=self.z_vals,
            )

            # Calibrate the pool via histogram matching if sigma_target set
            if mismatch.sigma_target is not None:
                logger.info(
                    "Calibrating SSP pool with sigma_target=%.4f m/s ...",
                    mismatch.sigma_target,
                )
                reference = self._sampler.median_profile
                candidates = self._sampler._cache._profiles.copy()
                self._sampler.build_histogram_matched(
                    reference_profile=reference,
                    candidate_profiles=candidates,
                    depths=self._sampler.depths,
                    sigma_target=mismatch.sigma_target,
                    n_select=mismatch.n_profiles,
                )

            if pool_path is not None:
                self._sampler.save(str(pool_path))

        # The mismatch ocean's sound-speed field is range-independent:
        # every column is the blended profile c_λ(z). The CMEMS snapshot
        # field RealOcean loaded (a single date) is discarded — before
        # 2026-09-03 it was kept as the baseline and scaled by
        # c_sample/c_med, so λ = 0 ran the dated snapshot (horizontally
        # varying, up to ~19 m/s from the ensemble median in the ATL3
        # patch) rather than the median the stage descriptions state.
        self._median_profile = self._sampler.median_profile
        self._mismatch_scale = float(mismatch.mismatch_scale)
        self._observed_profile = str(mismatch.observed_profile)
        self._lag_days = (
            float(mismatch.lag_days_min),
            None if mismatch.lag_days_max is None else float(mismatch.lag_days_max),
        )
        if self._observed_profile == "lagged" and self._sampler.dates is None:
            raise ValueError(
                "ssp_mismatch.observed_profile = 'lagged' needs a pool that carries dates "
                f"(key 'dates' in {mismatch.profile_cache}); rebuild the pool with "
                "build_site_ensemble.py"
            )
        self._rng = np.random.default_rng()
        self._range_independent_profile: NDArray[np.float64] | None = None
        self._conditioning_profile: NDArray[np.float64] = self._median_profile.copy()
        #: What the last reset drew: true index, estimate index, lag in days.
        self.last_draw: dict = {
            "true_index": None,
            "estimate_index": None,
            "lag_days": None,
            "observed": self._observed_profile,
        }
        if self.sound_speeds is not None:
            self._set_range_independent_field(self._median_profile)
            self._build_interpolators()

    def _load_hydrography(self, config: OceanConfig) -> None:
        """Build the water column from the profile pool when one is cached.

        The mismatch ocean replaces the CMEMS field with the blended profile,
        so only the depth grid is needed; the pool carries that grid (built on
        the same ``vertical_m`` lattice), which makes construction independent
        of the Copernicus service. Without a pool file the real-ocean loader
        (cache or download) is used.
        """
        pool = (
            _resolve_pool_path(config.ssp_mismatch.profile_cache) if config.ssp_mismatch else None
        )
        if pool is not None and pool.exists():
            d = np.load(pool)
            self.z_vals = np.asarray(d["depths"], dtype=np.float64)
            nx, ny = len(self.x_vals), len(self.y_vals)
            self.sound_speeds = np.broadcast_to(
                np.asarray(d["median"], dtype=np.float64), (nx, ny, self.z_vals.size)
            ).copy()
            logger.info("MismatchOcean water column built from pool %s (no CMEMS fetch)", pool)
            return
        super()._load_hydrography(config)

    def _set_range_independent_field(self, profile: NDArray[np.float64]) -> None:
        """Fill the 3-D field with one profile and remember it for fast slices."""
        nx, ny = self.sound_speeds.shape[:2]
        self.sound_speeds = np.broadcast_to(
            np.asarray(profile, dtype=np.float64), (nx, ny, profile.size)
        ).copy()
        self._range_independent_profile = np.asarray(profile, dtype=np.float64).copy()

    # ── per-episode resampling ────────────────────────────────────────

    def resample_ssp(self, seed: int | None = None) -> None:
        """Replace the sound-speed field with a sampled profile.

        Called at the start of each RL episode in the ``env.reset()`` method.

        Parameters
        ----------
        seed
            Optional RNG seed for reproducibility.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        i_true = self._sampler.sample_index(self._rng)
        new_profile = np.asarray(self._sampler.profiles[i_true], dtype=np.float64)
        if self._mismatch_scale != 1.0:
            new_profile = blend_profile(self._median_profile, new_profile, self._mismatch_scale)
        self._draw_conditioning_profile(i_true, new_profile)

        if self.sound_speeds is None:
            return

        # Every (x, y) column is the blended profile: the field is
        # range-independent, so PE slices carry exactly one profile.
        self._set_range_independent_field(new_profile)

        # Rebuild interpolator
        self._build_interpolators()

        # The field changed: invalidate any cached propagation results.
        self.bump_field_version()

    def _draw_conditioning_profile(self, i_true: int, true_profile: NDArray[np.float64]) -> None:
        """Set the profile the policy observes for this episode.

        ``median``: the pool median, the climatological estimate.
        ``true``: the profile in the water, so there is no mismatch.
        ``lagged``: a dated estimate from the same pool, the profile whose
        date is nearest to ``lag`` days before the drawn profile's date, with
        the lag drawn uniformly in the configured window. Where the record
        holds no earlier profile inside the window (its first weeks), the
        nearest later one is used instead, so the estimate is always a real
        state of this site at a known distance in time from the truth.
        """
        # Attributes default so that an ocean assembled without __init__ (the
        # determinism conformance tests build one that way) behaves as "median".
        mode = getattr(self, "_observed_profile", "median")
        lo, hi = getattr(self, "_lag_days", (1.0, None))
        est_index, lag = None, None
        if mode == "true":
            cond = true_profile
        elif mode == "lagged":
            dates = self._sampler.dates
            lag = float(self._rng.uniform(lo, hi))
            t0 = dates[i_true]
            # positive = older than the truth
            age = (t0 - dates).astype("timedelta64[D]").astype(float)
            window = (age >= lo) & (age <= hi)
            if not window.any():
                window = (age <= -lo) & (age >= -hi)
            if window.any():
                cand = np.flatnonzero(window)
                est_index = int(cand[np.argmin(np.abs(np.abs(age[cand]) - lag))])
                lag = float(abs(age[est_index]))
                cond = np.asarray(self._sampler.profiles[est_index], dtype=np.float64)
            else:
                cond = self._median_profile
        else:
            cond = self._median_profile
        self._conditioning_profile = np.asarray(cond, dtype=np.float64).copy()
        self.last_draw = {
            "true_index": int(i_true),
            "estimate_index": est_index,
            "lag_days": lag,
            "observed": mode,
        }

    def get_conditioning_ssp(self) -> NDArray[np.float64]:
        """The profile the policy is conditioned on this episode (see ``observed_profile``)."""
        return self._conditioning_profile.copy()

    def get_median_ssp(self) -> NDArray[np.float64]:
        """Return the median SSP used for training propagation."""
        return self._median_profile.copy()

    @property
    def sampler(self) -> SSPMismatchSampler:
        """Access the underlying sampler for inspection."""
        return self._sampler
