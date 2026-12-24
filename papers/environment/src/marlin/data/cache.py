"""SSP profile cache for fast re-use across episodes.

Stores precomputed SSP samples (e.g. from CMEMS) in a compressed ``.npz``
file so that the expensive ocean-download step only happens once.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class SSPCache:
    """Load / save / query a bank of sound-speed profiles.

    The cache is a simple ``.npz`` archive with keys:

    * ``depths``  – 1-D depth axis (Nz,)
    * ``profiles`` – 2-D profile matrix (N_profiles, Nz)
    * ``median`` – 1-D median profile (Nz,)
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._depths: NDArray | None = None
        self._profiles: NDArray | None = None
        self._median: NDArray | None = None

        if self.path.exists():
            self._load()

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def _load(self) -> None:
        data = np.load(self.path)
        self._depths = data["depths"]
        self._profiles = data["profiles"]
        self._median = data.get("median", np.median(self._profiles, axis=0))
        self._dates = (
            np.asarray(data["dates"]).astype("datetime64[D]") if "dates" in data.files else None
        )
        logger.info(
            "SSPCache loaded %d profiles from %s",
            len(self._profiles),
            self.path,
        )

    def save(self) -> None:
        """Persist current cache to disk."""
        if self._depths is None or self._profiles is None:
            raise RuntimeError("Nothing to save — build or load first")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self._dates is None else {"dates": self._dates.astype(str)}
        np.savez_compressed(
            self.path,
            depths=self._depths,
            profiles=self._profiles,
            median=self._median,
            **extra,
        )
        logger.info("SSPCache saved %d profiles to %s", len(self._profiles), self.path)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build_from_array(
        self,
        depths: NDArray,
        profiles: NDArray,
        median: NDArray | None = None,
        dates: NDArray | None = None,
    ) -> None:
        """Create cache from existing arrays.

        Parameters
        ----------
        depths
            1-D depth axis (Nz,).
        profiles
            2-D (N_profiles, Nz) sound-speed matrix.
        median
            Reference profile to store as the pool median. A histogram-matched
            pool passes the profile it was matched against, so that the
            deviation scaling and the conditioning profile use the same
            reference as the calibration; by default the per-depth median of
            *profiles* is stored.
        """
        self._depths = np.asarray(depths)
        self._profiles = np.asarray(profiles)
        self._median = (
            np.median(self._profiles, axis=0)
            if median is None
            else np.asarray(median, dtype=float)
        )
        self._dates = None if dates is None else np.asarray(dates).astype("datetime64[D]")

    def build_from_cmems(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        depth_max: float = 6000.0,
        **kwargs,
    ) -> None:
        """Download CMEMS data and extract SSP columns.

        Extra keyword arguments are forwarded to
        :func:`~marlin.data.cmems.download_cmems_ssp`.
        """
        from marlin.data.cmems import download_cmems_ssp

        data = download_cmems_ssp(
            lat_min=lat_min,
            lat_max=lat_max,
            lon_min=lon_min,
            lon_max=lon_max,
            depth_max=depth_max,
            **kwargs,
        )
        # Reshape (time, depth, lat, lon) → (N, depth)
        ssp = data.sound_speed  # (T, D, Lat, Lon)
        Nt, Nd, Nlat, Nlon = ssp.shape
        profiles = ssp.reshape(Nt * Nlat * Nlon, Nd)

        # Remove any all-NaN profiles
        valid = ~np.any(np.isnan(profiles), axis=1)
        profiles = profiles[valid]

        self._depths = data.depths
        self._profiles = profiles
        self._median = np.median(profiles, axis=0)
        logger.info("Built SSP cache: %d valid profiles", len(profiles))

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def depths(self) -> NDArray:
        if self._depths is None:
            raise RuntimeError("Cache not initialised")
        return self._depths

    @property
    def n_profiles(self) -> int:
        return 0 if self._profiles is None else len(self._profiles)

    @property
    def median(self) -> NDArray:
        if self._median is None:
            raise RuntimeError("Cache not initialised")
        return self._median

    @property
    def dates(self) -> NDArray | None:
        """ISO dates of the profiles (datetime64[D]) when the pool carries them."""
        return self._dates

    @property
    def profiles(self) -> NDArray:
        if self._profiles is None:
            raise RuntimeError("Cache not initialised")
        return self._profiles

    def sample_index(self, rng: np.random.Generator | None = None) -> int:
        """Index of a uniformly drawn profile."""
        if self._profiles is None or len(self._profiles) == 0:
            raise RuntimeError("Cache is empty — build first")
        rng = rng or np.random.default_rng()
        return int(rng.integers(0, len(self._profiles)))

    def sample(self, rng: np.random.Generator | None = None) -> NDArray:
        """Return a random SSP column from the cache."""
        if self._profiles is None or len(self._profiles) == 0:
            raise RuntimeError("Cache is empty — build first")
        rng = rng or np.random.default_rng()
        idx = rng.integers(0, len(self._profiles))
        return self._profiles[idx]

    def sample_batch(self, n: int, rng: np.random.Generator | None = None) -> NDArray:
        """Return *n* random profiles as (n, Nz) array."""
        if self._profiles is None:
            raise RuntimeError("Cache is empty")
        rng = rng or np.random.default_rng()
        idxs = rng.integers(0, len(self._profiles), size=n)
        return self._profiles[idxs]
