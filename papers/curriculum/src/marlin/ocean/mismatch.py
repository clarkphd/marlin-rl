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

from marlin.ocean.real import RealOcean, signed_to_latlon
from marlin.ocean.ssp_sampler import SSPMismatchSampler

if TYPE_CHECKING:
    from marlin.config.schema import OceanConfig

logger = logging.getLogger(__name__)

#: Spawn key of the ocean's own random stream on seeded resets (ssp_mismatch.seed_mode = 'independent').
_OCEAN_STREAM = 0x4F43454E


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


#: Across-date standard deviation (m/s) at or below which a pool level is constant padding.
PADDING_STD_M_S = 1e-6

#: observed_profile = 'selected': band about sigma_target, as factors, within which the
#: selected set's pooled RMS deviation counts as supported; outside it a warning is logged
#: once per truth index.
SELECTED_RMS_BAND = (0.75, 1.25)


def varying_levels(profiles: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Mask of the pool levels that carry real variation between dates.

    A pool built on a simulation grid deeper than the valid CMEMS column is
    padded below that column, and the padding takes one of two forms, both
    excluded here: a constant filler, whose across-date standard deviation is
    at most :data:`PADDING_STD_M_S`; and the edge extension of ``np.interp``
    (the form of the Paper C pools), which carries each date's own bottom
    value down the rest of the grid, so that every padded level equals the
    deepest level on every date and its across-date standard deviation is
    that of the last valid level, not zero. The second form is the trailing
    run of levels identical to the deepest level on every date, when that run
    is longer than the deepest level alone.
    """
    P = np.asarray(profiles, dtype=np.float64)
    varying = P.std(axis=0) > PADDING_STD_M_S
    n_levels = P.shape[1]
    same_as_bottom = np.all(P == P[:, -1:], axis=0)
    k = n_levels
    while k > 0 and same_as_bottom[k - 1]:
        k -= 1
    if k < n_levels - 1:
        varying[k:] = False
    return varying


def pooled_pair_std(
    profiles: NDArray[np.float64], varying: NDArray[np.bool_] | None = None
) -> float:
    r"""``sigma_rand``: pooled standard deviation of the difference between two random pool states.

    The per-depth difference :math:`c_j(z) - c_i(z)` between two states of
    the pool drawn uniformly without replacement, pooled over every unordered
    pair and over the varying levels (:func:`varying_levels`). Either state
    may be the truth, so the difference is symmetric about zero and its
    standard deviation is its root mean square, which over all pairs has the
    closed form

    .. math:: \sigma_{\text{rand}}^2 = \frac{1}{|Z|} \sum_{z \in Z}
        \frac{1}{\binom{n}{2}} \sum_{i<j} (c_j(z) - c_i(z))^2
        = \frac{2}{|Z|} \sum_{z \in Z} \operatorname{var}_{n-1}(c(z)),

    twice the mean unbiased across-date variance over the varying levels. It
    is exact for any pool size and needs no pair enumeration or subsample.
    """
    P = np.asarray(profiles, dtype=np.float64)
    n = P.shape[0]
    if n < 2:
        raise ValueError(f"sigma_rand needs at least two pool profiles, got {n}")
    mask = varying_levels(P) if varying is None else np.asarray(varying, dtype=bool)
    if not mask.any():
        raise ValueError("sigma_rand: every level of the pool is padding (no across-date variation)")
    return float(np.sqrt(2.0 * np.mean(P[:, mask].var(axis=0, ddof=1))))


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

class SiteField3D:
    """A site's daily 3-D sound speed fields on an ocean's local grid (6 Nov 2026).

    Reads ``<site>_field3d.npz`` (experiments/paper_c/build_site_field3d.py: the CMEMS columns of the box and a margin,
    on the pool's depth grid, each date anchored so its box-mean is the pool profile) and precomputes, for every
    (x, y) node of the ocean's grid, the bilinear weights of its four surrounding CMEMS columns at the node's own
    latitude and longitude (the UTM mapping of the seabed and sediment). :meth:`field` then returns a date's
    (Nx, Ny, Nz) field with one weighted sum.
    """

    def __init__(self, path: Path, ocean) -> None:
        d = np.load(path)
        self.path = path
        self.dates = [str(x)[:10] for x in d["dates"]]
        self.index = {dt: k for k, dt in enumerate(self.dates)}
        lat = np.asarray(d["lat"], dtype=np.float64)
        lon = np.asarray(d["lon"], dtype=np.float64)
        depths = np.asarray(d["depths"], dtype=np.float64)
        z = np.asarray(ocean.z_vals, dtype=np.float64)
        if depths.size != z.size or not np.allclose(depths, z):
            raise ValueError(f"{path}: depth grid ({depths.size} levels) is not the ocean's ({z.size} levels)")
        if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
            raise ValueError(f"{path}: latitude and longitude must be ascending")
        self.c = np.asarray(d["c"], dtype=np.float32)  # (date, lat, lon, depth)
        self.lat, self.lon = lat, lon
        nx, ny = len(ocean.x_vals), len(ocean.y_vals)
        lat_n, lon_n = np.empty((nx, ny)), np.empty((nx, ny))
        for i, x in enumerate(ocean.x_vals):
            for j, y in enumerate(ocean.y_vals):
                lat_n[i, j], lon_n[i, j] = signed_to_latlon(
                    x + ocean.easting_offset, y + ocean.northing_offset, ocean.utm_zone[0])
        if lat_n.min() < lat[0] or lat_n.max() > lat[-1] or lon_n.min() < lon[0] or lon_n.max() > lon[-1]:
            raise ValueError(f"{path}: the CMEMS grid does not cover the ocean's box (rebuild with a wider margin)")
        fi = np.interp(lat_n, lat, np.arange(lat.size))
        fj = np.interp(lon_n, lon, np.arange(lon.size))
        self._i0 = np.clip(np.floor(fi).astype(np.intp), 0, lat.size - 2)
        self._j0 = np.clip(np.floor(fj).astype(np.intp), 0, lon.size - 2)
        wi, wj = (fi - self._i0)[..., None], (fj - self._j0)[..., None]
        self._w = ((1 - wi) * (1 - wj), (1 - wi) * wj, wi * (1 - wj), wi * wj)

    def field(self, date: str) -> NDArray[np.float64]:
        """The (Nx, Ny, Nz) sound speed of ``date`` (YYYY-MM-DD) on the ocean's grid."""
        return self.on_grid(self.c[self.index[str(date)[:10]]].astype(np.float64))

    def on_grid(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """(lat, lon, Nz) columns of the file's grid -> the (Nx, Ny, Nz) field on the ocean's grid."""
        i0, j0 = self._i0, self._j0
        w00, w01, w10, w11 = self._w
        return w00 * c[i0, j0] + w01 * c[i0, j0 + 1] + w10 * c[i0 + 1, j0] + w11 * c[i0 + 1, j0 + 1]


class VolumeEstimateSet:
    """Selected estimate volumes of a site (13 Nov 2026, observed_profile = 'volume').

    Reads the pair of files written by experiments/paper_c/build_ch6_selected_volume.py: ``<stem>.npz`` (for every
    reference date the K rows of the record selected so that (c_obs - c_true) / sigma_c(z) over the whole domain
    follows N(0, 1)) and ``<stem>.npy`` (the selected GLORYS12 reanalysis volumes, unmodified, on the columns of the
    site's field file and the native levels, memory-mapped so that the environment processes of a node share one
    copy). :meth:`field` puts a row on the ocean's grid: linear in depth through the native levels, held constant
    below the deepest, then the bilinear column weights of :class:`SiteField3D`.
    """

    def __init__(self, sel_path: Path, record_path: Path, field3d: SiteField3D, ocean) -> None:
        import json

        d = np.load(sel_path, allow_pickle=False)
        self.path = sel_path
        self.sel = np.asarray(d["sel"], dtype=np.intp)
        self.n_truth, self.K = self.sel.shape
        self.truth_dates = [str(x)[:10] for x in d["truth_dates"]]
        self.used_dates = [str(x)[:10] for x in d["used_dates"]]
        self.attrs = json.loads(str(d["attrs_json"]))
        self.sigma_target = float(self.attrs["sigma_target"])
        self.rms_u = np.asarray(d["stat_rms_u"], dtype=np.float64)
        self.fallback = np.asarray(d["fallback"], dtype=bool)
        #: reference dates that may be drawn (all of them unless a tolerance is given to :meth:`restrict`)
        self.usable = np.arange(self.n_truth, dtype=np.intp)
        dn = np.asarray(d["depth_native"], dtype=np.float64)
        self.record = np.load(record_path, mmap_mode="r")
        want = (len(self.used_dates), field3d.lat.size, field3d.lon.size, dn.size)
        if self.record.shape != want:
            raise ValueError(f"{record_path}: shape {self.record.shape}, expected {want}")
        if not (np.allclose(d["lat"], field3d.lat, atol=1e-3) and np.allclose(d["lon"], field3d.lon, atol=1e-3)):
            raise ValueError(f"{sel_path}: columns differ from those of {field3d.path}")
        if int(self.sel.max()) >= want[0]:
            raise ValueError(f"{sel_path}: a selected row is outside {record_path}")
        z = np.asarray(ocean.z_vals, dtype=np.float64)
        self._k = np.clip(np.searchsorted(dn, z, side="right") - 1, 0, dn.size - 2)
        self._w = np.clip((z - dn[self._k]) / (dn[self._k + 1] - dn[self._k]), 0.0, 1.0)
        self._field3d = field3d

    def restrict(self, tolerance: float | None) -> None:
        """Draw only the reference dates whose selected set has |rms u - 1| <= ``tolerance`` (None = all dates)."""
        if tolerance is None:
            return
        self.usable = np.flatnonzero(np.abs(self.rms_u - 1.0) <= float(tolerance)).astype(np.intp)
        if self.usable.size == 0:
            raise ValueError(f"{self.path}: no reference date within {tolerance} of rms u = 1")

    def field(self, row: int) -> NDArray[np.float64]:
        """The (Nx, Ny, Nz) estimate volume of record row ``row`` on the ocean's grid."""
        c = np.asarray(self.record[int(row)], dtype=np.float64)  # (lat, lon, native level)
        return self._field3d.on_grid(c[..., self._k] * (1.0 - self._w) + c[..., self._k + 1] * self._w)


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
        mismatch = config.ssp_mismatch
        pool_path = _resolve_pool_path(mismatch.profile_cache)
        if mismatch.observed_profile in ("ch6", "volume") and (pool_path is None or not pool_path.exists()):
            raise FileNotFoundError(
                f"ssp_mismatch.observed_profile = '{mismatch.observed_profile}' needs the site's pool file for the depth grid and median "
                f"(profile_cache = {mismatch.profile_cache!r} not found); it never builds one from CMEMS"
            )
        super().__init__(config)

        # Build or load the mismatch sampler
        self._sampler = SSPMismatchSampler()

        if pool_path is not None and pool_path.exists():
            self._sampler.load(str(pool_path))
        else:
            if mismatch.profile_cache:
                logger.warning(
                    "SSP profile pool %s not found (tried the working directory and the "
                    "repository root); building a new pool from CMEMS, which is not the "
                    "archived one.", mismatch.profile_cache,
                )
            logger.info("Building SSP mismatch profiles from CMEMS...")
            reg = config.region
            n_days = mismatch.n_profiles
            # Under observed_profile = 'forecast' or 'selected' sigma_target is the spread
            # of the estimate's error, not a calibration target for the pool itself.
            calibrate_pool = mismatch.sigma_target is not None and mismatch.observed_profile not in ("forecast", "selected")
            if calibrate_pool:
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
            if calibrate_pool:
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
        self._lag_days = (float(mismatch.lag_days_min), None if mismatch.lag_days_max is None else float(mismatch.lag_days_max))
        if self._observed_profile == "lagged" and self._sampler.dates is None:
            raise ValueError(
                "ssp_mismatch.observed_profile = 'lagged' needs a pool that carries dates "
                f"(key 'dates' in {mismatch.profile_cache}); rebuild the pool with build_site_ensemble.py"
            )
        # Forecast-error estimates: 'forecast' scales the difference between two pool
        # states to sigma_target; 'selected' draws an unmodified state from the set whose
        # pooled deviation from the truth is histogram-matched to N(0, sigma_target^2).
        self._sigma_target = None if mismatch.sigma_target is None else float(mismatch.sigma_target)
        self._sigma_rand: float | None = None
        self._forecast_scale: float | None = None
        self._varying_levels: NDArray[np.bool_] | None = None
        self._selection_alpha = float(getattr(mismatch, "selection_alpha", 2.0))
        self._selection_k = int(getattr(mismatch, "selection_k", 20))
        #: observed_profile = 'selected': truth index -> (selected indices, n_candidates, fallback, selected_rms).
        self._selection_cache: dict[int, tuple[NDArray[np.intp], int, bool, float]] = {}
        if self._observed_profile in ("forecast", "selected"):
            if self._sigma_target is None or not self._sigma_target > 0.0:
                raise ValueError(
                    f"ssp_mismatch.observed_profile = '{self._observed_profile}' needs ssp_mismatch.sigma_target > 0 "
                    "(the forecast-error sound-speed uncertainty of the site, m/s)"
                )
            if self._sampler.n_profiles < 2:
                raise ValueError(
                    f"ssp_mismatch.observed_profile = '{self._observed_profile}' needs at least two pool profiles "
                    f"(pool {mismatch.profile_cache} holds {self._sampler.n_profiles})"
                )
            self._varying_levels = varying_levels(self._sampler.profiles)
            if not self._varying_levels.any():
                raise ValueError(f"every level of the pool {mismatch.profile_cache} is padding (no across-date variation)")
        if self._observed_profile == "forecast":
            self._sigma_rand = pooled_pair_std(self._sampler.profiles, self._varying_levels)
            self._forecast_scale = self._sigma_target / self._sigma_rand
            logger.info(
                "Forecast-error estimate: sigma_target=%.4f m/s, sigma_rand=%.4f m/s over %d of %d "
                "levels, scale s=%.4f",
                self._sigma_target, self._sigma_rand, int(self._varying_levels.sum()),
                self._varying_levels.size, self._forecast_scale,
            )
        elif self._observed_profile == "selected":
            logger.info(
                "Selected estimate: sigma_target=%.4f m/s, pre-filter alpha=%.2f, K=%d, over %d of %d levels",
                self._sigma_target, self._selection_alpha, self._selection_k,
                int(self._varying_levels.sum()), self._varying_levels.size,
            )
        #: observed_profile = 'ch6': the per-truth selected sets (thesis chapter 6, precomputed).
        self._ch6 = None
        self._ch6_role = str(getattr(mismatch, "ch6_role", "obs_varies"))
        self._ch6_truth = str(getattr(mismatch, "ch6_truth", "pool"))
        self._ch6_pool_index: NDArray[np.intp] | None = None
        self._seed_mode = str(getattr(mismatch, "seed_mode", "coupled"))
        if self._observed_profile == "ch6":
            from marlin.ocean.ch6_selection import Ch6SelectedSet

            ch6_path = _resolve_pool_path(getattr(mismatch, "ch6_selection_file", None))
            if ch6_path is None or not ch6_path.exists():
                raise FileNotFoundError(
                    f"ssp_mismatch.ch6_selection_file {getattr(mismatch, 'ch6_selection_file', None)!r} not found "
                    "(build it with experiments/paper_c/build_ch6_selected.py)"
                )
            self._ch6 = Ch6SelectedSet(ch6_path)
            z_pool = np.asarray(self._sampler.depths, dtype=np.float64)
            if self._ch6.depth_sim.shape != z_pool.shape or not np.allclose(self._ch6.depth_sim, z_pool):
                raise ValueError(
                    f"{ch6_path}: simulator depth grid ({self._ch6.depth_sim.size} levels to "
                    f"{self._ch6.depth_sim[-1]:.0f} m) differs from the pool's ({z_pool.size} levels to {z_pool[-1]:.0f} m)"
                )
            if self._ch6_role not in ("obs_varies", "truth_varies"):
                raise ValueError(f"ssp_mismatch.ch6_role must be 'obs_varies' or 'truth_varies', got {self._ch6_role!r}")
            if self._ch6_truth == "pool":
                # Each truth column's date -> the pool profile of that date (the water of every other stage).
                pool_dates = self._sampler.dates
                if pool_dates is None:
                    raise ValueError("ssp_mismatch.ch6_truth = 'pool' needs a pool that carries dates")
                lookup = {str(d)[:10]: k for k, d in enumerate(np.asarray(pool_dates))}
                missing = [d for d in self._ch6.truth_dates if str(d)[:10] not in lookup]
                if missing:
                    raise ValueError(f"{ch6_path}: {len(missing)} truth date(s) not in the pool, e.g. {missing[:3]}")
                self._ch6_pool_index = np.array([lookup[str(d)[:10]] for d in self._ch6.truth_dates], dtype=np.intp)
            elif self._ch6_truth != "column":
                raise ValueError(f"ssp_mismatch.ch6_truth must be 'pool' or 'column', got {self._ch6_truth!r}")
            logger.info(
                "Chapter 6 sets %s: %d truths x K=%d, %d candidates, sigma_target=%.4f m/s, role %s, %d truth(s) "
                "selected with replacement", ch6_path, self._ch6.n_truth, self._ch6.K, self._ch6.cand_native.shape[0],
                self._ch6.sigma_target, self._ch6_role, int(self._ch6.fallback.sum()),
            )
        self._rng = np.random.default_rng()
        self._range_independent_profile: NDArray[np.float64] | None = None
        self._conditioning_profile: NDArray[np.float64] = self._median_profile.copy()
        #: What the last reset drew: true index, estimate index, lag in days; under
        #: 'forecast' also the scale s, sigma_target, sigma_rand and the realised
        #: pooled std of the estimate's error over the varying levels.
        self.last_draw: dict = {"true_index": None, "estimate_index": None, "lag_days": None, "observed": self._observed_profile}
        if self.sound_speeds is not None:
            self._set_range_independent_field(self._median_profile)
            self._build_interpolators()
        #: Range-dependent 3-D water (6 Nov 2026): the site's daily fields, or None (one profile in every column).
        self._field3d: SiteField3D | None = None
        self._ssp_range_step_m: float | None = None
        #: Volume estimate (13 Nov 2026): the selected estimate volumes of observed_profile = 'volume', and the
        #: (Nx, Ny, Nz) field the observed profile is read from at the platform position (None: one profile an episode).
        self._volume: VolumeEstimateSet | None = None
        self._volume_pool_index: NDArray[np.intp] | None = None
        self._observed_field: NDArray[np.float64] | None = None
        self._field3d_observed = str(getattr(mismatch, "field_3d_observed", "domain_mean"))
        if self._field3d_observed not in ("domain_mean", "local"):
            raise ValueError(f"ssp_mismatch.field_3d_observed must be 'domain_mean' or 'local', got {self._field3d_observed!r}")
        if getattr(mismatch, "field_3d_cache", None):
            self._init_field3d(mismatch)
        if self._observed_profile == "volume" and self._volume is None:
            raise ValueError("ssp_mismatch.observed_profile = 'volume' needs field_3d_cache (the water of the episode)")
        if self._field3d_observed == "local" and (self._field3d is None or self._observed_profile not in ("true", "volume")):
            raise ValueError("ssp_mismatch.field_3d_observed = 'local' needs field_3d_cache and observed_profile = 'true' "
                             "(a volume estimate is read at the platform position whatever this option says)")

    def _init_field3d(self, mismatch) -> None:
        """Load the site's daily 3-D fields; refuse a configuration whose water is not a pool date's state."""
        path = _resolve_pool_path(mismatch.field_3d_cache)
        if path is None or not path.exists():
            raise FileNotFoundError(f"ssp_mismatch.field_3d_cache = {mismatch.field_3d_cache!r} not found")
        if self._sampler.dates is None:
            raise ValueError("ssp_mismatch.field_3d_cache needs a pool that carries dates")
        if getattr(self, "_ch6", None) is not None:
            if self._ch6_role != "obs_varies" or getattr(self, "_ch6_pool_index", None) is None:
                raise ValueError("field_3d_cache with observed_profile = 'ch6' needs ch6_truth = 'pool' and "
                                 "ch6_role = 'obs_varies', so that the water is the pool's state of a date")
        elif self._mismatch_scale != 1.0:
            raise ValueError("field_3d_cache needs mismatch_scale = 1: the water must be a pool date's state, not a blend")
        self._field3d = SiteField3D(path, self)
        missing = [str(d)[:10] for d in np.asarray(self._sampler.dates) if str(d)[:10] not in self._field3d.index]
        if missing:
            raise ValueError(f"{path} has no field for {len(missing)} pool date(s), e.g. {missing[:3]}")
        self._ssp_range_step_m = float(mismatch.field_3d_range_step_m)
        if self._observed_profile == "volume":
            sel_path = _resolve_pool_path(getattr(mismatch, "volume_selection_file", None))
            if sel_path is None or not sel_path.exists():
                raise FileNotFoundError(
                    f"ssp_mismatch.volume_selection_file {getattr(mismatch, 'volume_selection_file', None)!r} not found "
                    "(build it with experiments/paper_c/build_ch6_selected_volume.py)")
            rec_path = sel_path.with_suffix(".npy")
            if not rec_path.exists():
                raise FileNotFoundError(f"{rec_path} (the volumes of {sel_path.name}) not found")
            self._volume = VolumeEstimateSet(sel_path, rec_path, self._field3d, self)
            self._volume.restrict(getattr(mismatch, "volume_rms_tolerance", None))
            lookup = {str(d)[:10]: k for k, d in enumerate(np.asarray(self._sampler.dates))}
            missing = [d for d in self._volume.truth_dates if d not in lookup]
            if missing:
                raise ValueError(f"{sel_path}: {len(missing)} reference date(s) not in the pool, e.g. {missing[:3]}")
            self._volume_pool_index = np.array([lookup[d] for d in self._volume.truth_dates], dtype=np.intp)
            logger.info("Volume estimate sets %s: %d of %d reference dates x K=%d, %d volumes, sigma_target=%.4f m/s",
                        sel_path, self._volume.usable.size, self._volume.n_truth, self._volume.K, self._volume.record.shape[0],
                        self._volume.sigma_target)
        logger.info("MismatchOcean: 3-D water from %s (%d dates, %d x %d columns, sampled every %.0f m along a slice)",
                    path, len(self._field3d.dates), self._field3d.c.shape[1], self._field3d.c.shape[2],
                    self._ssp_range_step_m)

    def _load_hydrography(self, config: OceanConfig) -> None:
        """Build the water column from the profile pool when one is cached.

        The mismatch ocean replaces the CMEMS field with the blended profile,
        so only the depth grid is needed; the pool carries that grid (built on
        the same ``vertical_m`` lattice), which makes construction independent
        of the Copernicus service. Without a pool file the real-ocean loader
        (cache or download) is used.
        """
        pool = _resolve_pool_path(config.ssp_mismatch.profile_cache) if config.ssp_mismatch else None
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

    def resample_ssp(self, seed: int | np.random.SeedSequence | None = None) -> None:
        """Replace the sound-speed field with a sampled profile.

        Called at the start of each RL episode in the ``env.reset()`` method.

        Parameters
        ----------
        seed
            Optional RNG seed for reproducibility: an integer reset seed, or a
            ``SeedSequence`` (a multisite ocean with ``site_seed_mode =
            "independent"`` passes the profile stream it spawned from the reset
            seed, so the profile draw is independent of its site draw).
        """
        if seed is not None:
            if isinstance(seed, np.random.SeedSequence) or getattr(self, "_seed_mode", "coupled") == "coupled":
                self._rng = np.random.default_rng(seed)
            else:
                # Its own stream: the environment draws the geometry from default_rng(seed) too.
                self._rng = np.random.default_rng(np.random.SeedSequence([int(seed), _OCEAN_STREAM]))

        volume_row: int | None = None
        if getattr(self, "_ch6", None) is not None:
            new_profile = self._draw_ch6_pair()
            pool_index = (int(self._ch6_pool_index[self.last_draw["true_index"]])
                          if getattr(self, "_ch6_pool_index", None) is not None else None)
        elif getattr(self, "_volume", None) is not None:
            # Volume estimate: a reference date i, then a member k of its selected set (the ocean's generator, in that
            # order). The water is the field of the reference date; the estimate is the selected volume, unmodified.
            v = self._volume
            i = int(v.usable[int(self._rng.integers(0, v.usable.size))])
            k = int(self._rng.integers(0, v.K))
            volume_row = int(v.sel[i, k])
            pool_index = int(self._volume_pool_index[i])
            new_profile = np.asarray(self._sampler.profiles[pool_index], dtype=np.float64)
            self.last_draw = {
                "true_index": pool_index, "estimate_index": volume_row, "lag_days": None, "observed": "volume",
                "reference_index": i, "member": k, "truth_date": v.truth_dates[i],
                "candidate_date": v.used_dates[volume_row], "sigma_target": v.sigma_target,
                "set_rms_u": float(v.rms_u[i]), "replacement_fallback": bool(v.fallback[i]),
            }
            self.last_draw["lag_days"] = float(
                (np.datetime64(v.used_dates[volume_row]) - np.datetime64(v.truth_dates[i])).astype("timedelta64[D]").astype(float))
        else:
            i_true = self._sampler.sample_index(self._rng)
            pool_index = int(i_true)
            new_profile = np.asarray(self._sampler.profiles[i_true], dtype=np.float64)
            if self._mismatch_scale != 1.0:
                new_profile = blend_profile(
                    self._median_profile, new_profile, self._mismatch_scale
                )
            self._draw_conditioning_profile(i_true, new_profile)

        if self.sound_speeds is None:
            return

        if getattr(self, "_field3d", None) is not None:
            # Range-dependent 3-D water: the truth date's field (its box-mean is new_profile); the policy's observation
            # is set above as before.
            date = str(np.asarray(self._sampler.dates)[pool_index])[:10]
            self.sound_speeds = self._field3d.field(date)
            self._range_independent_profile = None
            self.last_draw = {**self.last_draw, "field_3d_date": date}
            if volume_row is not None:
                # The observed profile is the column of the estimate volume at the platform position
                # (get_conditioning_ssp_at); the profile without a position is the domain mean of the estimate.
                self._observed_field = self._volume.field(volume_row)
                self._conditioning_profile = self._observed_field.mean(axis=(0, 1))
                err = self._observed_field - self.sound_speeds
                self.last_draw = {**self.last_draw, "realised_mean": float(err.mean()),
                                  "realised_rms": float(np.sqrt(np.mean(err**2)))}
            elif getattr(self, "_field3d_observed", "domain_mean") == "local":
                self._observed_field = self.sound_speeds  # observed_profile = 'true': the local column of the water
            else:
                self._observed_field = None
        else:
            self._observed_field = None
            # Every (x, y) column is the blended profile: the field is
            # range-independent, so PE slices carry exactly one profile.
            self._set_range_independent_field(new_profile)

        # Rebuild interpolator
        self._build_interpolators()

        # The field changed: invalidate any cached propagation results.
        self.bump_field_version()

    def _draw_conditioning_profile(self, i_true: int, true_profile: NDArray[np.float64]) -> None:
        r"""Set the profile the policy observes for this episode.

        ``median``: the pool median, the climatological estimate.
        ``true``: the profile in the water, so there is no mismatch.
        ``lagged``: a dated estimate from the same pool, the profile whose
        date is nearest to ``lag`` days before the drawn profile's date, with
        the lag drawn uniformly in the configured window. Where the record
        holds no earlier profile inside the window (its first weeks), the
        nearest later one is used instead, so the estimate is always a real
        state of this site at a known distance in time from the truth.
        ``forecast``: an estimate whose error has the published forecast
        error of the ocean model, :math:`c_{\text{est}} = c_{\text{true}} +
        s\,(c_j - c_i)`, where :math:`c_i` is the pool state drawn as the
        truth (so :math:`c_{\text{est}} = c_{\text{true}} + s\,(c_j -
        c_{\text{true}})` at severity 1), :math:`j` is a second state drawn
        uniformly from the pool excluding :math:`i` with the ocean's own
        generator, and :math:`s = \sigma_{\text{target}} / \sigma_{\text{rand}}`
        (:func:`pooled_pair_std`). The error keeps the vertical structure of a
        real difference between two states of this site, its pooled standard
        deviation over the varying levels is :math:`\sigma_{\text{target}}`
        in expectation at every severity, and the padded levels carry none.
        ``selected``: an unmodified pool state, drawn uniformly (with the
        ocean's generator) from the set :meth:`_selected_set` matches to the
        truth: the thesis chapter 6 selection applied per episode, so the
        estimate is always a real state of this site whose deviation from the
        truth has, pooled over the selected set, the spread
        :math:`\sigma_{\text{target}}` as far as the pool supports it.
        """
        # Attributes default so that an ocean assembled without __init__ (the
        # determinism conformance tests build one that way) behaves as "median".
        mode = getattr(self, "_observed_profile", "median")
        lo, hi = getattr(self, "_lag_days", (1.0, None))
        est_index, lag = None, None
        extra: dict = {}
        if mode == "true":
            cond = true_profile
        elif mode == "forecast":
            n = self._sampler.n_profiles
            j = int(self._rng.integers(0, n - 1))
            if j >= i_true:
                j += 1  # uniform over the n - 1 other states
            est_index = j
            s = float(self._forecast_scale)
            c_i = np.asarray(self._sampler.profiles[i_true], dtype=np.float64)
            c_j = np.asarray(self._sampler.profiles[j], dtype=np.float64)
            cond = np.asarray(true_profile, dtype=np.float64) + s * (c_j - c_i)
            err = (cond - true_profile)[self._varying_levels]
            extra = {
                "scale": s,
                "sigma_target": float(self._sigma_target),
                "sigma_rand": float(self._sigma_rand),
                "realised_std": float(np.sqrt(np.mean(err**2))),
            }
        elif mode == "selected":
            selected, n_candidates, fallback, selected_rms = self._selected_set(i_true)
            j = int(selected[int(self._rng.integers(0, selected.size))])
            est_index = j
            cond = np.asarray(self._sampler.profiles[j], dtype=np.float64)
            err = (cond - true_profile)[self._varying_levels]
            extra = {
                "n_candidates": int(n_candidates),
                "n_selected": int(selected.size),
                "fallback": bool(fallback),
                "selected_rms": float(selected_rms),
                "realised_std": float(np.sqrt(np.mean(err**2))),
                "sigma_target": float(self._sigma_target),
            }
        elif mode == "lagged":
            dates = self._sampler.dates
            lag = float(self._rng.uniform(lo, hi))
            t0 = dates[i_true]
            age = (t0 - dates).astype("timedelta64[D]").astype(float)  # positive = older than the truth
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
        self.last_draw = {"true_index": int(i_true), "estimate_index": est_index, "lag_days": lag, "observed": mode, **extra}

    def _draw_ch6_pair(self) -> NDArray[np.float64]:
        r"""Draw this episode's thesis chapter 6 pair; set the observed profile; return the water's profile.

        A truth column :math:`i` is drawn uniformly from the file's truths, then a member
        :math:`k` of its selected set uniformly (both with the ocean's generator, in that
        order), and :math:`j = \text{sel}[i, k]`. Under ``ch6_role = "obs_varies"`` (the
        chapter's use) the water carries the truth :math:`c_i` and the policy observes the
        candidate :math:`c_j`; under ``"truth_varies"`` the policy observes :math:`c_i` (what
        the forecast gives) and the water carries :math:`c_j`, a plausible true ocean about
        that estimate. Both are unmodified CMEMS columns, on the simulator grid by
        ``np.interp`` from their native levels. ``last_draw`` records ``true_index`` = the
        truth column :math:`i` of the set and ``estimate_index`` = the candidate :math:`j`
        whatever the role, ``member`` :math:`k`, the role, the dates, and the realised
        mismatch :math:`c_j - c_i` on the native levels (pooled over many draws its spread
        is the selected sets' :math:`\approx \sigma_{\text{target}}`).
        """
        s = self._ch6
        i = int(self._rng.integers(0, s.n_truth))
        k = int(self._rng.integers(0, s.K))
        j = int(s.sel[i, k])
        if getattr(self, "_ch6_pool_index", None) is not None:
            # ch6_truth = 'pool': the water of every other stage, and the selected deviation added to it
            # (np.interp holds the deviation at its deepest native value below the column).
            truth_sim = np.asarray(self._sampler.profiles[int(self._ch6_pool_index[i])], dtype=np.float64)
            dev = s.candidate_native(j) - s.truth_native[i]
            # A candidate of the corrected construction is undefined (NaN) below its own deepest level:
            # the deviation is interpolated through its defined levels and held at the deepest of them.
            ok = np.isfinite(dev)
            if int(ok.sum()) < 2:
                raise ValueError(f"chapter 6 candidate {j} has fewer than two defined levels in {s.path}")
            cand_sim = truth_sim + np.interp(s.depth_sim, s.depth_native[ok], dev[ok])
        else:
            truth_sim = np.asarray(s.truth_sim[i], dtype=np.float64)
            cand_sim = s.candidate_sim(j)
        if not (np.all(np.isfinite(truth_sim)) and np.all(np.isfinite(cand_sim))):
            raise ValueError(f"chapter 6 pair (truth {i}, candidate {j}) is not finite in {s.path}")
        if self._ch6_role == "truth_varies":
            water, observed = cand_sim, truth_sim
        else:
            water, observed = truth_sim, cand_sim
        self._conditioning_profile = np.asarray(observed, dtype=np.float64).copy()
        d = s.candidate_native(j) - s.truth_native[i]
        d = d[np.isfinite(d)]
        self.last_draw = {
            "true_index": i, "estimate_index": j, "lag_days": s.lag_days(i, j), "observed": "ch6",
            "ch6_role": self._ch6_role, "member": k,
            "truth_date": str(s.truth_dates[i]), "candidate_date": str(s.cand_dates[j]),
            "candidate_lat": float(s.cand_latlon[j, 0]), "candidate_lon": float(s.cand_latlon[j, 1]),
            "realised_mean": float(np.mean(d)), "realised_std": float(np.std(d)),
            "realised_rms": float(np.sqrt(np.mean(d**2))), "sigma_target": float(s.sigma_target),
            "replacement_fallback": bool(s.fallback[i]), "ch6_truth": getattr(self, "_ch6_truth", "column"),
        }
        return np.asarray(water, dtype=np.float64).copy()

    def _selected_set(self, i_true: int) -> tuple[NDArray[np.intp], int, bool, float]:
        r"""The states a ``selected`` estimate is drawn from for truth ``i_true`` (cached).

        The candidates are the other pool states; the pre-filter keeps those
        whose pooled RMS over the varying levels of :math:`c_k - c_i`,
        :math:`\sqrt{\langle (c_k - c_i)^2 \rangle_z}`, is at most
        ``selection_alpha`` :math:`\sigma_{\text{target}}`. This departs from
        the chapter 6 pre-filter (:meth:`SSPMismatchSampler.build_histogram_matched`,
        ``np.std`` over depth, which removes the depth-mean offset and keeps
        the shape only): the paper's calibrated quantity is the pooled RMS,
        which includes the offset, and on offset-dominated shelf columns a
        shape-only filter passes large uniform offsets that the histogram
        match cannot absorb (Celtic Sea training pool, 11 varying levels,
        median |offset| 3.6 m/s against 3.1 m/s of structure: pooled 4.8 m/s
        for a 3.2 m/s target with the shape filter, 3.4 m/s with this one).
        From the candidates :meth:`SSPMismatchSampler.greedy_histogram_selection`
        picks ``selection_k`` states (capped at the number of candidates)
        whose pooled per-level deviations best match :math:`\mathcal{N}(0,
        \sigma_{\text{target}}^2)` over 40 bins spanning :math:`\pm 4
        \sigma_{\text{target}}`. With fewer than two candidates the method
        falls back to the single nearest state in RMS deviation and says so.
        The pre-filter and the matching use the raw pool states (at severity
        1 the truth in the water is :math:`c_i`), as in chapter 6.

        The set's achieved pooled RMS deviation from the truth is returned
        (``last_draw["selected_rms"]``) and, when it lies outside
        :data:`SELECTED_RMS_BAND` times :math:`\sigma_{\text{target}}`, a
        warning is logged once per truth index: the candidate count triggers
        the fallback, the band shows where the pool does not support the target.

        Returns
        -------
        (selected, n_candidates, fallback, selected_rms)
            Pool indices of the selected states, the number of candidates
            that passed the pre-filter, whether the fallback was used, and
            the pooled RMS deviation of the selected states from the truth.
        """
        cached = self._selection_cache.get(int(i_true))
        if cached is not None:
            return cached
        sigma = float(self._sigma_target)
        P = np.asarray(self._sampler.profiles, dtype=np.float64)[:, self._varying_levels]
        n = P.shape[0]
        cand = np.delete(np.arange(n), int(i_true))
        delta = P[cand] - P[int(i_true)][None, :]
        dev_rms = np.sqrt(np.mean(delta**2, axis=1))
        keep = dev_rms <= self._selection_alpha * sigma
        n_candidates = int(keep.sum())
        if n_candidates < 2:
            selected = cand[[int(np.argmin(dev_rms))]]
            fallback = True
        else:
            order = SSPMismatchSampler.greedy_histogram_selection(
                delta[keep], sigma, min(self._selection_k, n_candidates), n_bins=40
            )
            selected = cand[keep][order]
            fallback = False
        selected = np.asarray(selected, dtype=np.intp)
        selected_rms = float(np.sqrt(np.mean((P[selected] - P[int(i_true)][None, :]) ** 2)))
        lo, hi = SELECTED_RMS_BAND
        if not (lo * sigma <= selected_rms <= hi * sigma):
            logger.warning(
                "Selected estimate, truth %d: the %d selected state(s) have a pooled RMS deviation of "
                "%.3f m/s, outside [%.2f, %.2f] x sigma_target = %.3f m/s (%d candidate(s) passed the "
                "pre-filter%s); the pool does not support the target for this truth",
                int(i_true), selected.size, selected_rms, lo, hi, sigma, n_candidates,
                ", fallback to the nearest state" if fallback else "",
            )
        result = (selected, n_candidates, fallback, selected_rms)
        self._selection_cache[int(i_true)] = result
        return result

    def get_conditioning_ssp(self) -> NDArray[np.float64]:
        """The profile the policy is conditioned on this episode (see ``observed_profile``)."""
        return self._conditioning_profile.copy()

    def get_conditioning_ssp_at(self, x: float, y: float) -> NDArray[np.float64]:
        """The observed profile at horizontal position (x, y) of the domain (m).

        With a volume estimate (observed_profile = 'volume') this is the column of the estimate volume at (x, y);
        with field_3d_observed = 'local' it is the column of the water there. Bilinear between the four surrounding
        (x, y) nodes, a position outside the grid taken at the edge. Every other configuration observes one profile an
        episode and returns :meth:`get_conditioning_ssp`.
        """
        f = getattr(self, "_observed_field", None)
        if f is None:
            return self.get_conditioning_ssp()
        xv, yv = np.asarray(self.x_vals, dtype=np.float64), np.asarray(self.y_vals, dtype=np.float64)
        fi = float(np.interp(x, xv, np.arange(xv.size)))
        fj = float(np.interp(y, yv, np.arange(yv.size)))
        i0, j0 = min(int(fi), xv.size - 2), min(int(fj), yv.size - 2)
        wi, wj = fi - i0, fj - j0
        return ((1 - wi) * (1 - wj) * f[i0, j0] + (1 - wi) * wj * f[i0, j0 + 1]
                + wi * (1 - wj) * f[i0 + 1, j0] + wi * wj * f[i0 + 1, j0 + 1])

    def get_median_ssp(self) -> NDArray[np.float64]:
        """Return the median SSP used for training propagation."""
        return self._median_profile.copy()

    @property
    def sampler(self) -> SSPMismatchSampler:
        """Access the underlying sampler for inspection."""
        return self._sampler

    # ── prog-v2 (3 Nov 2026): the episode's date, for the date-time observation ──────────────────────
    def get_episode_datetime(self) -> np.datetime64 | None:
        """The date of the ocean state in the water this episode; reads ``last_draw``, draws nothing.

        The drawn truth's date, ``sampler.dates[last_draw["true_index"]]``, under every pool mode
        (an estimate's own date, under 'lagged' say, is not the episode's: the vehicle knows today's
        date); under observed_profile = 'ch6' the truth column's date in either role, since the
        selected set is built about that truth. None before the first reset, for a pool without
        dates, and at mismatch_scale 0, where the water is the pool median, which has no date.
        """
        draw = getattr(self, "last_draw", None) or {}
        if draw.get("observed") == "ch6":
            d = draw.get("truth_date")
            return None if d is None else np.datetime64(d)
        i = draw.get("true_index")
        if i is None or float(getattr(self, "_mismatch_scale", 1.0)) == 0.0:
            return None
        dates = self._sampler.dates
        if dates is None:
            return None
        return np.datetime64(dates[int(i)])
    # ── end prog-v2 block ────────────────────────────────────────────────────────────────────────────
