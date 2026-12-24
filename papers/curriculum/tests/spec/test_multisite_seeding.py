"""Conformance tests for curriculum-training / Requirement: Multi-site seeding decouples and stratifies the site draw.

The curriculum's gate evaluations seed every episode (base + episode). Under the legacy
coupled seeding the site and the site's profile index are both the first draw of a
generator seeded with that value, so each site sees only one slice of its record on gate
episodes. These tests pin the legacy pairs, and check that the independent mode spreads
every site's profiles over its whole record and that stratified selection balances the sites.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from marlin.config.loader import load_config
from marlin.ocean import create_ocean

N_PROFILES = 40
ATL3 = {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8}
DEPTHS_M = (4924.0, 4000.0, 150.0, 120.0)
#: A gate-evaluation seed base of the curriculum runner (seed 42, stage index 4).
GATE_BASE = 42 * 100_000 + 5 * 1_000


def _pool(path, seed: int, offset: float) -> str:
    rng = np.random.default_rng(seed)
    depths = np.arange(0.0, 5720.0 + 5.0, 10.0)
    base = 1500.0 + offset + 0.016 * depths - 20.0 * np.exp(-depths / 300.0)
    profiles = base[None, :] + rng.normal(0.0, 1.0, (N_PROFILES, 1)) * np.exp(-depths / 200.0)[None, :]
    np.savez(path, depths=depths, profiles=profiles, median=np.median(profiles, axis=0))
    return str(path)


def _site(pool: str, depth_m: float) -> dict:
    return {
        "type": "mismatch",
        "region": ATL3,
        "gebco_path": None,
        "bathymetry": {"type": "flat", "depth_m": depth_m},
        "resolution": {"horizontal_m": 2000.0},
        "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0},
    }


@pytest.fixture(scope="module")
def four_sites(tmp_path_factory):
    d = tmp_path_factory.mktemp("pools")
    return [_site(_pool(d / f"site{i}.npz", i + 1, 2.0 * i), depth) for i, depth in enumerate(DEPTHS_M)]


def _ocean(sites, **seeding):
    cfg = load_config({}, overrides={"ocean": {"type": "multisite", "sites": sites, **seeding}})
    return create_ocean(cfg.ocean)


def _draw(ocean, seed):
    ocean.resample_ssp(seed)
    return ocean.active_site_index, ocean.last_draw["true_index"]


def _legacy_pair(seed: int, n_sites: int, n_profiles: int) -> tuple[int, int]:
    """The draw of MultiSiteOcean.resample_ssp before 24 Oct 2026, written out."""
    site = int(np.random.default_rng(seed).integers(n_sites))
    profile = int(np.random.default_rng(seed).integers(0, n_profiles))
    return site, profile


def _halves_by_site(ocean, seeds, n_sites):
    halves = {k: set() for k in range(n_sites)}
    indices = {k: set() for k in range(n_sites)}
    for seed in seeds:
        site, idx = _draw(ocean, seed)
        halves[site].add(idx >= N_PROFILES // 2)
        indices[site].add(idx)
    return halves, indices


class TestMultiSiteSeeding:
    """Requirement: Multi-site seeding decouples and stratifies the site draw"""

    def test_defaults_are_the_legacy_modes(self, four_sites):
        ocean = _ocean(four_sites)
        assert ocean._site_seed_mode == "coupled"
        assert ocean._site_selection == "random"

    @pytest.mark.parametrize("explicit", [False, True])
    def test_defaults_reproduce_the_legacy_pairs(self, four_sites, explicit):
        seeding = {"site_seed_mode": "coupled", "site_selection": "random"} if explicit else {}
        ocean = _ocean(four_sites, **seeding)
        for seed in (0, 1, 7, 123, 4_204_000, 4_204_037, GATE_BASE + 99):
            site, idx = _draw(ocean, seed)
            assert (site, idx) == _legacy_pair(seed, len(four_sites), N_PROFILES), seed
            pool = ocean.active_site.sampler.profiles
            assert np.array_equal(ocean._range_independent_profile, np.asarray(pool[idx], dtype=np.float64))

    def test_legacy_coupling_slices_each_site_record(self, four_sites):
        """The defect the independent mode fixes: under coupled seeding no site sees both halves."""
        ocean = _ocean(four_sites)
        halves, _ = _halves_by_site(ocean, range(GATE_BASE, GATE_BASE + 400), len(four_sites))
        assert all(len(h) == 1 for h in halves.values()), halves

    @pytest.mark.parametrize("selection", ["random", "stratified"])
    def test_independent_streams_spread_every_site_over_its_record(self, four_sites, selection):
        ocean = _ocean(four_sites, site_seed_mode="independent", site_selection=selection)
        halves, indices = _halves_by_site(ocean, range(GATE_BASE, GATE_BASE + 400), len(four_sites))
        for site in range(len(four_sites)):
            assert halves[site] == {False, True}, (site, sorted(indices[site]))
            # ~100 draws of 40 profiles cover about 92 % of the record; require three quarters.
            assert len(indices[site]) >= 0.75 * N_PROFILES, (site, len(indices[site]))

    def test_independent_mode_still_visits_every_site_at_random(self, four_sites):
        ocean = _ocean(four_sites, site_seed_mode="independent")
        sites = [_draw(ocean, seed)[0] for seed in range(GATE_BASE, GATE_BASE + 400)]
        counts = np.bincount(sites, minlength=len(four_sites))
        assert counts.min() >= 60, counts  # 100 expected per site

    @pytest.mark.parametrize("mode", ["coupled", "independent"])
    @pytest.mark.parametrize("k", [1, 25])
    def test_stratified_selection_balances_the_sites_exactly(self, four_sites, mode, k):
        n = len(four_sites)
        ocean = _ocean(four_sites, site_seed_mode=mode, site_selection="stratified")
        seeds = range(GATE_BASE + 3, GATE_BASE + 3 + n * k)
        sites = []
        for seed in seeds:
            site, _ = _draw(ocean, seed)
            assert site == seed % n
            expected = four_sites[site]["bathymetry"]["depth_m"]
            assert ocean.get_bathymetry_at(10_000.0, 10_000.0) == pytest.approx(expected)
            sites.append(site)
        assert np.bincount(sites, minlength=n).tolist() == [k] * n

    @pytest.mark.parametrize("seeding", [
        {},
        {"site_seed_mode": "independent"},
        {"site_selection": "stratified"},
        {"site_seed_mode": "independent", "site_selection": "stratified"},
    ])
    def test_same_seed_same_site_and_profile(self, four_sites, seeding):
        ocean = _ocean(four_sites, **seeding)
        first = _draw(ocean, 4_204_011)
        field = ocean.sound_speeds.copy()
        _draw(ocean, 9)
        ocean.resample_ssp(None)
        assert _draw(ocean, 4_204_011) == first
        assert np.array_equal(ocean.sound_speeds, field)

    def test_unseeded_resets_stay_random_under_stratified(self, four_sites):
        ocean = _ocean(four_sites, site_seed_mode="independent", site_selection="stratified")
        _draw(ocean, GATE_BASE)  # a seeded reset first, as at the start of a training env
        sites = {_draw(ocean, None)[0] for _ in range(200)}
        assert sites == set(range(len(four_sites)))

    def test_unknown_modes_are_rejected(self, four_sites):
        with pytest.raises(ValidationError):
            load_config({}, overrides={"ocean": {"type": "multisite", "sites": four_sites, "site_seed_mode": "shared"}})
        with pytest.raises(ValidationError):
            load_config({}, overrides={"ocean": {"type": "multisite", "sites": four_sites, "site_selection": "roundrobin"}})

    def test_env_reset_seed_reaches_the_stratified_draw(self, four_sites):
        """The gate evaluation path: env.reset(seed=base + ep) selects site (base + ep) % n."""
        import gymnasium as gym

        cfg = load_config({}, overrides={
            "ocean": {"type": "multisite", "sites": four_sites[:2], "domain": {"z_m": 5720.0},
                      "site_seed_mode": "independent", "site_selection": "stratified"},
            "source": {"position_m": "random", "random_depth_m": 50.0},
            "platform": {"position_m": "random", "random_depth_m": 50.0, "battery_hours": 2.0},
            "propagation": {"model": "spherical"},
            "termination": {"out_of_bounds": False},
        })
        env = gym.make("Marlin-v3", config=cfg)
        try:
            u = env.unwrapped
            for ep in range(6):
                env.reset(seed=GATE_BASE + ep)
                assert u.ocean.active_site_index == (GATE_BASE + ep) % 2
        finally:
            env.close()
