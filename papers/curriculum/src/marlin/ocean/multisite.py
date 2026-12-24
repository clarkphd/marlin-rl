"""Multi-site ocean — draws the site, then the profile, at every reset.

The M1 stage of the curriculum paper trains one policy across several real
environments. Each site is a complete :class:`~marlin.ocean.mismatch.MismatchOcean`
(its own region, seabed, sediment, ensemble and severity); this class holds the
set and, on :meth:`resample_ssp`, draws one site from the reset seed (uniformly,
or stratified by seed with ``ocean.site_selection``; the profile stream coupled
to or independent of the site stream with ``ocean.site_seed_mode``),
resamples that site's profile, and adopts the site's grids so that every
consumer of the ocean interface (slices, bathymetry, sediment, the cached
propagation field) sees the active site. The sites must share the domain
extent so that observation normalisation and position randomisation are
unchanged between episodes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.base import BaseOcean
from marlin.ocean.mismatch import MismatchOcean

if TYPE_CHECKING:
    from marlin.config.schema import OceanConfig
    from marlin.ocean.ssp_sampler import SSPMismatchSampler

logger = logging.getLogger(__name__)

#: Relative tolerance on the domain extent between sites.
EXTENT_RTOL = 0.05

_ADOPTED = (
    "x_vals", "y_vals", "z_vals", "sound_speeds", "_bathy_2d", "_density", "_ssr",
    "_attenuation", "_ss_interp", "_bathy_interp", "_density_interp", "_ssr_interp",
    "_attn_interp", "_range_independent_profile", "_median_profile", "_mismatch_scale",
    "_sediment_gradient_s", "_sediment_gradient_layer_m", "_conditioning_profile", "_ssp_range_step_m",
)


class MultiSiteOcean(BaseOcean):
    """A set of mismatch oceans, one of which is active per episode.

    Parameters
    ----------
    config
        ``ocean.type = "multisite"`` with ``ocean.sites`` holding one full
        ocean block per site (each normally ``type = "mismatch"``).
    """

    def __init__(self, config: OceanConfig) -> None:
        super().__init__(config)
        if not config.sites:
            raise ValueError("ocean.type = 'multisite' needs at least one entry in ocean.sites")
        self._sites: list[MismatchOcean] = []
        for i, site_cfg in enumerate(config.sites):
            from marlin.ocean.factory import create_ocean

            ocean = create_ocean(site_cfg)
            if not isinstance(ocean, MismatchOcean):
                raise ValueError(f"ocean.sites[{i}] must be a mismatch ocean, got type {site_cfg.type!r}")
            self._sites.append(ocean)
        ref = self._sites[0]
        for i, site in enumerate(self._sites[1:], start=1):
            for axis in ("x_size", "y_size"):
                a, b = getattr(ref, axis), getattr(site, axis)
                if abs(a - b) > EXTENT_RTOL * max(a, b):
                    raise ValueError(
                        f"ocean.sites[{i}] {axis} = {b:.0f} m differs from site 0 ({a:.0f} m) by more "
                        f"than {EXTENT_RTOL:.0%}; the sites of a multi-site stage must share the ground size (a 44 km box is 43 to 44.5 km after UTM gridding)"
                    )
        self._rng = np.random.default_rng()
        # Seeding of the (site, profile) draw on seeded resets; the getattr defaults keep
        # configs built before these fields existed on the legacy behaviour.
        self._site_seed_mode = str(getattr(config, "site_seed_mode", "coupled"))
        self._site_selection = str(getattr(config, "site_selection", "random"))
        self._active_index = 0
        self._adopt(0)
        logger.info(
            "MultiSiteOcean ready: %d sites, domain %.1f km x %.1f km, seabeds %s m, "
            "site_seed_mode=%s, site_selection=%s",
            len(self._sites), self.x_size / 1000.0, self.y_size / 1000.0,
            [round(float(np.median(s._bathy_2d))) for s in self._sites],
            self._site_seed_mode, self._site_selection,
        )

    # ── site switching ────────────────────────────────────────────────

    def _adopt(self, index: int) -> None:
        """Point every grid, interpolator and profile at site ``index``."""
        site = self._sites[index]
        self._active_index = index
        for name in _ADOPTED:
            if hasattr(site, name):
                setattr(self, name, getattr(site, name))

    @property
    def active_site_index(self) -> int:
        """Index into ``config.sites`` of the site of the current episode."""
        return self._active_index

    @property
    def active_site(self) -> MismatchOcean:
        """The mismatch ocean of the current episode."""
        return self._sites[self._active_index]

    @property
    def sites(self) -> list[MismatchOcean]:
        """All site oceans, in configuration order."""
        return list(self._sites)

    # ── per-episode resampling ────────────────────────────────────────

    def resample_ssp(self, seed: int | None = None) -> None:
        """Draw the site, then that site's profile, from ``seed``.

        The same seed reproduces the same (site, profile) pair under every
        mode. How a seeded reset seeds the two draws follows the ocean config:

        ``site_seed_mode = "coupled"`` (legacy): the site generator and the
        site's own profile generator are both seeded with ``seed``, so a
        single-site evaluation of one site reproduces its profiles, but the
        site and the profile index come from the same first draw of the same
        stream: on seeded episodes each site sees only one slice of its record.
        ``"independent"``: ``SeedSequence(seed).spawn(2)`` gives one stream for
        the site and an independent one for the profile.

        ``site_selection = "random"`` (legacy): the site is drawn uniformly.
        ``"stratified"``: a seeded reset takes ``site = seed % n_sites``, so the
        consecutive seeds of a gate evaluation cycle through the sites evenly.
        Unseeded resets draw the site uniformly under every mode.
        """
        n_sites = len(self._sites)
        site_seed: int | np.random.SeedSequence | None = seed
        profile_seed: int | np.random.SeedSequence | None = seed
        if seed is not None and self._site_seed_mode == "independent":
            site_seed, profile_seed = np.random.SeedSequence(int(seed)).spawn(2)
        if site_seed is not None:
            self._rng = np.random.default_rng(site_seed)
        if seed is not None and self._site_selection == "stratified":
            index = int(seed) % n_sites
        else:
            index = int(self._rng.integers(n_sites))
        self._sites[index].resample_ssp(profile_seed)
        self._adopt(index)
        self.bump_field_version()

    def get_median_ssp(self) -> NDArray[np.float64]:
        """Median profile of the active site."""
        return self.active_site.get_median_ssp()

    def get_conditioning_ssp(self) -> NDArray[np.float64]:
        """The active site's conditioning profile for this episode."""
        return self.active_site.get_conditioning_ssp()

    def get_conditioning_ssp_at(self, x: float, y: float) -> NDArray[np.float64]:
        """The active site's observed profile at horizontal position (x, y)."""
        return self.active_site.get_conditioning_ssp_at(x, y)

    @property
    def last_draw(self) -> dict:
        """The active site's last draw, with the site index added."""
        return {**self.active_site.last_draw, "site_index": self._active_index}

    @property
    def sampler(self) -> SSPMismatchSampler:
        """Sampler of the active site."""
        return self.active_site.sampler

    # prog-v2 (3 Nov 2026): the date-time observation reads the active site's episode date.
    def get_episode_datetime(self) -> np.datetime64 | None:
        """The date of the active site's ocean state this episode (see MismatchOcean.get_episode_datetime)."""
        return self.active_site.get_episode_datetime()
