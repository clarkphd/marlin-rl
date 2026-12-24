"""SSP mismatch sampler — draws alternate sound-speed profiles.

Wraps :class:`~marlin.data.cache.SSPCache` with a CMEMS download method
for building profile libraries, simulating the sim-to-real gap in SSP
knowledge during RL evaluation.

The key contribution (Paper C) is :meth:`SSPMismatchSampler.build_histogram_matched`,
which uses a greedy selection + swap-refinement procedure to ensure the
pooled mismatch distribution between the selected profiles and a reference
profile approximates :math:`\\mathcal{N}(0, \\sigma_{\\text{target}}^2)`.
This is preferable to naive uniform sampling, which typically over-represents
large mismatches and produces non-Gaussian pooled distributions.

Typical usage
-------------
::

    sampler = SSPMismatchSampler()
    sigma_target = sampler.compute_sigma_target_from_rmsd(
        mean_T=mean_T, mean_S=mean_S, depths=depths,
        rmsd_T=rmsd_T_profile, rmsd_S=rmsd_S_profile,
    )
    sampler.build_histogram_matched(
        reference_profile=c_true,
        candidate_profiles=candidate_pool,
        depths=depths,
        sigma_target=sigma_target,
        n_select=200,
    )
    c_obs = sampler.sample()
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from marlin.data.cache import SSPCache

logger = logging.getLogger(__name__)


class SSPMismatchSampler:
    """Library of alternate sound-speed profiles.

    Delegates storage and I/O to :class:`SSPCache`.  This class adds:

    - :meth:`build_from_region` — download CMEMS data and populate the
      cache using naive uniform sampling (fast, no calibration).
    - :meth:`build_histogram_matched` — select a calibrated subset of
      candidate profiles whose pooled mismatch approximates
      :math:`\\mathcal{N}(0, \\sigma_{\\text{target}}^2)` (Paper C method).
    - :meth:`compute_sigma_target_from_rmsd` — derive the scalar target
      mismatch from published CMEMS RMSD depth profiles.

    Parameters
    ----------
    cache_path
        Path to a ``.npz`` file containing keys ``depths``, ``profiles``.
    """

    def __init__(self, cache_path: str | Path | None = None) -> None:
        self._cache = SSPCache(cache_path) if cache_path else SSPCache.__new__(SSPCache)
        if not cache_path:
            # Initialise empty cache (no file)
            self._cache.path = Path("_unused_")
            self._cache._depths = None
            self._cache._profiles = None
            self._cache._median = None

    # ── delegated properties ──────────────────────────────────────────

    @property
    def depths(self) -> NDArray[np.float64]:
        return self._cache.depths

    @property
    def median_profile(self) -> NDArray:
        return self._cache.median

    @property
    def n_profiles(self) -> int:
        return self._cache.n_profiles

    # ── I/O (delegated) ──────────────────────────────────────────────

    def load(self, path: str | Path) -> None:
        """Load profiles from a ``.npz`` cache."""
        self._cache = SSPCache(path)
        logger.info("Loaded %d SSP profiles from %s", self.n_profiles, path)

    def save(self, path: str | Path) -> Path:
        """Save profiles to ``.npz``."""
        self._cache.path = Path(path)
        self._cache.save()
        return Path(path)

    # ── sigma_target derivation (Paper C §2.3) ────────────────────────

    @staticmethod
    def compute_sigma_target_from_rmsd(
        mean_T: NDArray[np.float64],
        mean_S: NDArray[np.float64],
        depths: NDArray[np.float64],
        rmsd_T: NDArray[np.float64],
        rmsd_S: NDArray[np.float64],
        z_min: float | None = None,
        z_max: float | None = None,
    ) -> float:
        r"""Derive a scalar :math:`\sigma_{\text{target}}` from CMEMS RMSD profiles.

        Propagates published CMEMS temperature/salinity RMSD values through
        the Mackenzie equation to obtain a depth-dependent sound-speed
        uncertainty :math:`\sigma_c(z)`, then collapses to a scalar via a
        depth-averaged RMS (Paper C Eq. 4):

        .. math::

            \sigma_{\text{target}} = \sqrt{
                \frac{1}{z_{\max}-z_{\min}}
                \int_{z_{\min}}^{z_{\max}} \sigma_c^2(z)\,dz
            }

        Parameters
        ----------
        mean_T, mean_S
            Representative mean temperature (°C) and salinity (PSU)
            profiles at each depth level.
        depths
            Depth levels in metres (same length as mean_T/mean_S).
        rmsd_T, rmsd_S
            RMSD of temperature (°C) and salinity (PSU) from CMEMS
            quality-assessment reports, at the same depth levels.
        z_min, z_max
            Depth range over which to integrate (m).  Defaults to the
            full range of *depths*.

        Returns
        -------
        float
            Scalar :math:`\sigma_{\text{target}}` (m/s).
        """
        from marlin.ocean.sound_speed import mackenzie_ssp

        depths = np.asarray(depths, dtype=float)
        mean_T = np.asarray(mean_T, dtype=float)
        mean_S = np.asarray(mean_S, dtype=float)
        rmsd_T = np.asarray(rmsd_T, dtype=float)
        rmsd_S = np.asarray(rmsd_S, dtype=float)

        c_plus = mackenzie_ssp(mean_T + rmsd_T, mean_S + rmsd_S, depths)
        c_minus = mackenzie_ssp(mean_T - rmsd_T, mean_S - rmsd_S, depths)
        sigma_c = 0.5 * np.abs(c_plus - c_minus)

        # Depth-averaged RMS
        if z_min is None:
            z_min = float(depths[0])
        if z_max is None:
            z_max = float(depths[-1])
        mask = (depths >= z_min) & (depths <= z_max)
        if mask.sum() < 2:
            raise ValueError(
                f"Too few depth levels between z_min={z_min} and z_max={z_max}."
            )
        dz = np.diff(depths[mask])
        sigma2_mid = 0.5 * (sigma_c[mask][:-1] ** 2 + sigma_c[mask][1:] ** 2)
        sigma_target = float(np.sqrt(np.sum(sigma2_mid * dz) / (z_max - z_min)))
        logger.info("Computed sigma_target = %.4f m/s", sigma_target)
        return sigma_target

    # ── histogram-matched selection (Paper C §2.5) ────────────────────

    def build_histogram_matched(
        self,
        reference_profile: NDArray[np.float64],
        candidate_profiles: NDArray[np.float64],
        depths: NDArray[np.float64],
        sigma_target: float,
        n_select: int = 200,
        n_bins: int = 40,
        alpha_prefilter: float = 2.0,
        n_swap_rounds: int = 3,
        rng: np.random.Generator | None = None,
    ) -> None:
        r"""Select a calibrated subset of candidate profiles.

        Uses a greedy forward-selection followed by stochastic swap
        refinement to build a pool of *n_select* profiles whose pooled
        per-depth mismatch values approximate
        :math:`\mathcal{N}(0, \sigma_{\text{target}}^2)` (Paper C §2.5).

        Algorithm
        ---------
        1. Pre-filter: remove candidates with
           :math:`\text{std}(\Delta c) > \alpha \cdot \sigma_{\text{target}}`.
        2. Discretise the target Gaussian into *n_bins* histogram bins
           spanning :math:`\pm 4\sigma_{\text{target}}`.
        3. Compute per-candidate histogram contributions :math:`h_k`.
        4. Greedy selection: iteratively add the candidate that minimises
           the :math:`L_1` distance between the running histogram and the
           target.
        5. Swap refinement: for *n_swap_rounds* passes, randomly propose
           swapping a selected profile with an unselected one and accept
           if the swap reduces histogram error.

        Parameters
        ----------
        reference_profile
            The "ground-truth" SSP (:math:`c_{\text{true}}`), shape ``(D,)``.
        candidate_profiles
            Pool of candidate :math:`c_{\text{obs}}` profiles, shape
            ``(N, D)``.
        depths
            Depth levels in metres, shape ``(D,)``.
        sigma_target
            Target mismatch standard deviation (m/s).
        n_select
            Number of profiles to select.
        n_bins
            Number of histogram bins spanning :math:`\pm 4\sigma_{\text{target}}`.
        alpha_prefilter
            Pre-filter multiplier; profiles with
            :math:`\text{std}(\Delta c) > \alpha \cdot \sigma_{\text{target}}`
            are excluded.
        n_swap_rounds
            Number of stochastic swap-refinement passes.
        rng
            NumPy random generator for reproducibility.
        """
        if rng is None:
            rng = np.random.default_rng()

        reference_profile = np.asarray(reference_profile, dtype=float)
        candidate_profiles = np.asarray(candidate_profiles, dtype=float)
        depths = np.asarray(depths, dtype=float)

        N, D = candidate_profiles.shape
        assert reference_profile.shape == (D,), "reference_profile shape mismatch"

        # ── 1. Pre-filter extreme outliers ──
        delta = candidate_profiles - reference_profile[np.newaxis, :]  # (N, D)
        std_per_candidate = np.std(delta, axis=1)
        keep_mask = std_per_candidate <= alpha_prefilter * sigma_target
        filtered = candidate_profiles[keep_mask]
        delta_filtered = delta[keep_mask]
        n_filtered = filtered.shape[0]
        logger.info(
            "Pre-filter: kept %d / %d candidates (alpha=%.1f, sigma_target=%.3f m/s)",
            n_filtered, N, alpha_prefilter, sigma_target,
        )
        if n_filtered <= n_select:
            logger.warning(
                "Histogram matching is a no-op: %d candidates after the pre-filter for "
                "n_select=%d, so every candidate is selected and the pooled mismatch is the "
                "candidate pool's own spread, not sigma_target=%.3f m/s. Supply a candidate "
                "pool several times larger than n_select (ssp_mismatch.n_candidates).",
                n_filtered, n_select, sigma_target,
            )
            n_select = n_filtered

        # ── 2. Target histogram ──
        bin_edges = np.linspace(-4 * sigma_target, 4 * sigma_target, n_bins + 1)
        # Target counts scaled to match total number of mismatch values
        total_values = n_select * D
        bin_width = bin_edges[1] - bin_edges[0]
        target_pdf = np.exp(
            -0.5 * ((bin_edges[:-1] + bin_width / 2) / sigma_target) ** 2
        )
        target_pdf /= target_pdf.sum()
        target_counts = target_pdf * total_values  # float counts

        # ── 3. Per-candidate histogram contributions ──
        contrib = np.zeros((n_filtered, n_bins), dtype=np.float64)
        for i in range(n_filtered):
            contrib[i], _ = np.histogram(delta_filtered[i], bins=bin_edges)

        # ── 4. Greedy forward selection ──
        selected = []
        unselected = list(range(n_filtered))
        current_hist = np.zeros(n_bins, dtype=np.float64)

        for _ in range(n_select):
            if not unselected:
                break
            # L1 distance to target after adding each candidate
            costs = np.array(
                [
                    np.sum(np.abs(current_hist + contrib[k] - target_counts))
                    for k in unselected
                ]
            )
            best_idx = int(np.argmin(costs))
            best_k = unselected[best_idx]
            selected.append(best_k)
            current_hist += contrib[best_k]
            unselected.pop(best_idx)

        logger.info("Greedy selection: %d profiles selected.", len(selected))
        logger.info(
            "After greedy: pooled std = %.4f m/s (target = %.4f m/s)",
            float(np.std(delta_filtered[selected])),
            sigma_target,
        )

        # ── 5. Swap refinement ──
        selected_set = set(selected)
        unselected_set = set(unselected)

        for round_idx in range(n_swap_rounds):
            n_improved = 0
            sel_list = list(selected_set)
            rng.shuffle(sel_list)  # type: ignore[arg-type]
            for s_idx in sel_list:
                if not unselected_set:
                    break
                current_err = np.sum(np.abs(current_hist - target_counts))
                # Try a random unselected candidate
                u_idx = int(rng.choice(list(unselected_set)))
                candidate_hist = (
                    current_hist - contrib[s_idx] + contrib[u_idx]
                )
                new_err = np.sum(np.abs(candidate_hist - target_counts))
                if new_err < current_err:
                    current_hist = candidate_hist
                    selected_set.discard(s_idx)
                    selected_set.add(u_idx)
                    unselected_set.discard(u_idx)
                    unselected_set.add(s_idx)
                    n_improved += 1
            logger.info(
                "Swap round %d/%d: %d swaps accepted.", round_idx + 1, n_swap_rounds, n_improved
            )

        selected_profiles = filtered[list(selected_set)]
        logger.info(
            "Final pool: %d profiles, pooled std = %.4f m/s (target = %.4f m/s)",
            len(selected_profiles),
            float(np.std(selected_profiles - reference_profile[np.newaxis, :])),
            sigma_target,
        )

        # The pool's median is the profile the selection was matched against,
        # so blending (Eq. blend) and the conditioning profile use the same
        # reference as the calibration; the per-depth median of the selected
        # set is not a real state and is not that reference.
        self._cache.build_from_array(
            depths=depths,
            profiles=selected_profiles,
            median=reference_profile,
        )

    @staticmethod
    def greedy_histogram_selection(
        delta: NDArray[np.float64],
        sigma_target: float,
        n_select: int,
        n_bins: int = 40,
    ) -> NDArray[np.intp]:
        r"""Greedy L1 histogram matching of pooled deviations to :math:`\mathcal{N}(0, \sigma_{\text{target}}^2)`.

        Steps 2 to 4 of :meth:`build_histogram_matched` (target histogram,
        per-candidate contributions, greedy forward selection) on an explicit
        set of deviations, without the pre-filter, the swap refinement or any
        change to the sampler: the per-episode selection of
        ``observed_profile = "selected"`` calls it once per truth.

        Parameters
        ----------
        delta
            Per-candidate deviations from the reference, shape ``(N, D)``
            (already pre-filtered; the levels are those the match is pooled over).
        sigma_target
            Target standard deviation of the pooled deviations (m/s).
        n_select
            Number of candidates to select (capped at ``N``).
        n_bins
            Number of histogram bins spanning :math:`\pm 4\sigma_{\text{target}}`.

        Returns
        -------
        ndarray
            Row indices into ``delta`` of the selected candidates, in selection
            order. Deterministic: ties go to the lowest index.
        """
        delta = np.asarray(delta, dtype=float)
        if delta.ndim != 2 or delta.shape[0] == 0:
            raise ValueError(f"delta must be (N, D) with N >= 1, got shape {delta.shape}")
        N, D = delta.shape
        n_select = int(min(n_select, N))
        if n_select < 1:
            raise ValueError("n_select must be at least 1")

        bin_edges = np.linspace(-4 * sigma_target, 4 * sigma_target, n_bins + 1)
        bin_width = bin_edges[1] - bin_edges[0]
        target_pdf = np.exp(-0.5 * ((bin_edges[:-1] + bin_width / 2) / sigma_target) ** 2)
        target_pdf /= target_pdf.sum()
        target_counts = target_pdf * (n_select * D)

        contrib = np.empty((N, n_bins), dtype=np.float64)
        for i in range(N):
            contrib[i], _ = np.histogram(delta[i], bins=bin_edges)

        selected: list[int] = []
        unselected = np.arange(N)
        current = np.zeros(n_bins, dtype=np.float64)
        for _ in range(n_select):
            costs = np.sum(np.abs(current[None, :] + contrib[unselected] - target_counts[None, :]), axis=1)
            best = int(np.argmin(costs))
            k = int(unselected[best])
            selected.append(k)
            current += contrib[k]
            unselected = np.delete(unselected, best)
        return np.asarray(selected, dtype=np.intp)

    # ── construction (naive) ──────────────────────────────────────────

    def build_from_region(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        year: int = 2023,
        n_days: int = 32,
        target_depths: NDArray | None = None,
    ) -> None:
        """Download CMEMS time series and build a profile library.

        Downloads temperature and salinity for *n_days* consecutive days,
        computes Mackenzie SSP at each time step, and stores the resulting
        profiles.

        .. note::
            This method stores profiles without histogram matching.  For
            calibrated mismatch sampling as described in Paper C, use
            :meth:`build_histogram_matched` instead.
        """
        from datetime import datetime, timedelta

        import copernicusmarine as cm

        from marlin.ocean.sound_speed import mackenzie_ssp_from_potential as mack

        # CMEMS analysis-and-forecast catalogue covers roughly the four
        # most recent years up to ~now. Stepping by a fixed 11-day stride
        # from Jan 1 of *year* runs past the catalogue cutoff once n_days
        # exceeds ~130 — every later day is silently skipped, capping the
        # candidate pool. Spread *n_days* samples evenly across the four
        # years preceding the configured *year* so that asking for more
        # candidates actually returns more profiles.
        window_days = 4 * 365
        end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
        start_date = end_date - timedelta(days=window_days - 1)
        stride_days = 1.0 if n_days <= 1 else (window_days - 1) / (n_days - 1)
        date_strides = [
            start_date + timedelta(days=int(round(i * stride_days)))
            for i in range(n_days)
        ]

        profiles_list: list[NDArray] = []
        for date in date_strides:
            date_str = date.strftime("%Y-%m-%d")
            try:
                ds_t = cm.open_dataset(
                    dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i",
                    variables=["thetao"],
                    minimum_latitude=lat_min,
                    maximum_latitude=lat_max,
                    minimum_longitude=lon_min,
                    maximum_longitude=lon_max,
                    start_datetime=date_str,
                    end_datetime=date_str,
                )
                ds_s = cm.open_dataset(
                    dataset_id="cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i",
                    variables=["so"],
                    minimum_latitude=lat_min,
                    maximum_latitude=lat_max,
                    minimum_longitude=lon_min,
                    maximum_longitude=lon_max,
                    start_datetime=date_str,
                    end_datetime=date_str,
                )
                T = (
                    ds_t["thetao"]
                    .isel(time=0)
                    .mean(dim=["latitude", "longitude"])
                    .values
                )
                S = ds_s["so"].isel(time=0).mean(dim=["latitude", "longitude"]).values
                D = ds_t["depth"].values

                valid = ~(np.isnan(T) | np.isnan(S))
                if valid.sum() < 5:
                    continue
                # thetao is POTENTIAL temperature; Mackenzie takes IN-SITU.
                ss = mack(
                    T[valid], S[valid], D[valid], 0.5 * (lat_min + lat_max)
                )
                if target_depths is not None:
                    ss = np.interp(target_depths, D[valid], ss)
                else:
                    if self.n_profiles == 0 and target_depths is None:
                        target_depths = D[valid]
                    ss = np.interp(target_depths, D[valid], ss)  # type: ignore[arg-type]

                profiles_list.append(ss)
                ds_t.close()
                ds_s.close()
            except Exception as exc:
                logger.warning("Skipping day %s: %s", date_str, exc)
                continue

        if not profiles_list:
            raise RuntimeError("Failed to download any SSP profiles.")

        self._cache.build_from_array(
            depths=target_depths,  # type: ignore[arg-type]
            profiles=np.array(profiles_list),
        )
        logger.info("Built %d SSP mismatch profiles.", self.n_profiles)

    # ── sampling ──────────────────────────────────────────────────────

    @property
    def dates(self) -> NDArray | None:
        """Dates of the pool profiles (datetime64[D]) when the pool carries them."""
        return self._cache.dates

    @property
    def profiles(self) -> NDArray[np.float64]:
        """All pool profiles, shape (N, D)."""
        return self._cache.profiles

    def sample_index(self, rng: np.random.Generator | None = None) -> int:
        """Index of a uniformly drawn pool profile."""
        return self._cache.sample_index(rng)

    def sample(self, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
        """Draw one SSP profile from the library."""
        return self._cache.sample(rng)
