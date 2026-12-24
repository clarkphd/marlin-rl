"""Conformance tests for curriculum-training / Requirement: A chapter 6 episode pairs a truth with a member of its selected set.

The environment mode observed_profile = 'ch6' (thesis chapter 6 sets).

A synthetic pool (30 states, 40 levels of 10 m, as test_forecast_mode.py) gives the
simulator grid and the median; a synthetic selected-set file in the layout of
experiments/paper_c/build_ch6_selected.py gives the truths and their selected sets.
LEGACY_DRAWS pins the draws of every other mode recorded with the main checkout's code
of 3 Nov 2026 before the ch6 mode existed (record_legacy.py in the session scratchpad):
the ch6 mode must leave them byte-identical.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from marlin.config.loader import load_config
from marlin.ocean import create_ocean
from marlin.ocean.ch6_selection import Ch6SelectedSet

REPO = Path(__file__).resolve().parents[2]
POOL_DIGEST = "bf79fc3abd99f6ce"
N_TRUTH, N_CAND, K = 6, 40, 5
NATIVE = np.array([0.5, 5.0, 15.0, 40.0, 80.0, 150.0, 250.0, 350.0])

LEGACY_DRAWS = {
    "median": {
        0: (25, None, None, "75307210c1ed747b", "fe26e40e10b7c19b"),
        1: (14, None, None, "75307210c1ed747b", "6b1088ac0688be0d"),
        2: (25, None, None, "75307210c1ed747b", "fe26e40e10b7c19b"),
        3: (24, None, None, "75307210c1ed747b", "7330b308c2453bb2"),
        11: (4, None, None, "75307210c1ed747b", "9f6b801c27806ce8"),
        42: (2, None, None, "75307210c1ed747b", "bca5285196fe5709"),
        1234: (29, None, None, "75307210c1ed747b", "cb7fe590a19480b5"),
        100000: (4, None, None, "75307210c1ed747b", "9f6b801c27806ce8"),
        4204000: (4, None, None, "75307210c1ed747b", "9f6b801c27806ce8"),
    },
    "true": {
        0: (25, None, None, "fe26e40e10b7c19b", "fe26e40e10b7c19b"),
        1: (14, None, None, "6b1088ac0688be0d", "6b1088ac0688be0d"),
        2: (25, None, None, "fe26e40e10b7c19b", "fe26e40e10b7c19b"),
        3: (24, None, None, "7330b308c2453bb2", "7330b308c2453bb2"),
        11: (4, None, None, "9f6b801c27806ce8", "9f6b801c27806ce8"),
        42: (2, None, None, "bca5285196fe5709", "bca5285196fe5709"),
        1234: (29, None, None, "cb7fe590a19480b5", "cb7fe590a19480b5"),
        100000: (4, None, None, "9f6b801c27806ce8", "9f6b801c27806ce8"),
        4204000: (4, None, None, "9f6b801c27806ce8", "9f6b801c27806ce8"),
    },
    "lagged": {
        0: (25, 23, 12.0, "9666b4915ebc442d", "fe26e40e10b7c19b"),
        1: (14, 8, 36.0, "ba4a4c0993722933", "6b1088ac0688be0d"),
        2: (25, 22, 18.0, "8abea9e3f96fd787", "fe26e40e10b7c19b"),
        3: (24, 22, 12.0, "8abea9e3f96fd787", "7330b308c2453bb2"),
        11: (4, 0, 24.0, "536c6530254b9ff2", "9f6b801c27806ce8"),
        42: (2, 0, 12.0, "536c6530254b9ff2", "bca5285196fe5709"),
        1234: (29, 26, 18.0, "9b34ce31a386179f", "cb7fe590a19480b5"),
        100000: (4, 0, 24.0, "536c6530254b9ff2", "9f6b801c27806ce8"),
        4204000: (4, 0, 24.0, "536c6530254b9ff2", "9f6b801c27806ce8"),
    },
    "forecast": {
        0: (25, 18, None, "1d7dca990b5c606c", "fe26e40e10b7c19b"),
        1: (14, 15, None, "7a3d3c3c732a6220", "6b1088ac0688be0d"),
        2: (25, 7, None, "9ed80f670da2c09a", "fe26e40e10b7c19b"),
        3: (24, 2, None, "d11287c7c2f8b411", "7330b308c2453bb2"),
        11: (4, 3, None, "2b482cbb1a814f62", "9f6b801c27806ce8"),
        42: (2, 23, None, "dbb0594893b6986d", "bca5285196fe5709"),
        1234: (29, 28, None, "f25d302859ff849b", "cb7fe590a19480b5"),
        100000: (4, 3, None, "2b482cbb1a814f62", "9f6b801c27806ce8"),
        4204000: (4, 28, None, "3a521aaa3366842e", "9f6b801c27806ce8"),
    },
    "selected": {
        0: (25, 19, None, "4df6a6d480535234", "fe26e40e10b7c19b"),
        1: (14, 25, None, "fe26e40e10b7c19b", "6b1088ac0688be0d"),
        2: (25, 11, None, "846a41d2055e9a02", "fe26e40e10b7c19b"),
        3: (24, 1, None, "1754ea3fa8afeb39", "7330b308c2453bb2"),
        11: (4, 10, None, "9a0df65fd1b7a248", "9f6b801c27806ce8"),
        42: (2, 13, None, "5b91fa4c10afc10f", "bca5285196fe5709"),
        1234: (29, 13, None, "5b91fa4c10afc10f", "cb7fe590a19480b5"),
        100000: (4, 10, None, "9a0df65fd1b7a248", "9f6b801c27806ce8"),
        4204000: (4, 8, None, "ba4a4c0993722933", "9f6b801c27806ce8"),
    },
    "median_scaled": {
        0: (25, None, None, "75307210c1ed747b", "44493871c479b19b"),
        1: (14, None, None, "75307210c1ed747b", "d608c9fc65053949"),
        2: (25, None, None, "75307210c1ed747b", "44493871c479b19b"),
        3: (24, None, None, "75307210c1ed747b", "9b5be740d33c98cb"),
        11: (4, None, None, "75307210c1ed747b", "4a677b1e05cfb8cf"),
        42: (2, None, None, "75307210c1ed747b", "9bc59d28a510dede"),
        1234: (29, None, None, "75307210c1ed747b", "525c63087b872b1f"),
        100000: (4, None, None, "75307210c1ed747b", "4a677b1e05cfb8cf"),
        4204000: (4, None, None, "75307210c1ed747b", "4a677b1e05cfb8cf"),
    },
}
LEGACY_KEYS = {
    "median": {'observed', 'lag_days', 'estimate_index', 'true_index'},
    "true": {'observed', 'lag_days', 'estimate_index', 'true_index'},
    "lagged": {'observed', 'lag_days', 'estimate_index', 'true_index'},
    "forecast": {'observed', 'sigma_rand', 'realised_std', 'scale', 'sigma_target', 'true_index', 'lag_days', 'estimate_index'},
    "selected": {'observed', 'realised_std', 'n_candidates', 'fallback', 'sigma_target', 'true_index', 'n_selected', 'lag_days', 'selected_rms', 'estimate_index'},
    "median_scaled": {'observed', 'lag_days', 'estimate_index', 'true_index'},
}


def _digest(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()[:16]


def make_pool(path, n_dates=30, n_levels=40, n_padded=10, seed=7) -> str:
    rng = np.random.default_rng(seed)
    depths = np.arange(n_levels) * 10.0
    n_valid = n_levels - n_padded
    base = 1500.0 + 0.016 * depths - 20.0 * np.exp(-depths / 150.0)
    offset = rng.normal(0.0, 0.6, (n_dates, 1))
    surface = rng.normal(0.0, 2.0, (n_dates, 1)) * np.exp(-depths / 100.0)[None, :]
    wiggle = rng.normal(0.0, 0.8, (n_dates, n_levels))
    profiles = base[None, :] + offset + surface + wiggle
    profiles[:, n_valid:] = base[n_valid:]
    dates = (np.datetime64("2023-01-01") + 6 * np.arange(n_dates)).astype(str)
    np.savez(path, depths=depths, profiles=profiles, median=np.median(profiles, axis=0), dates=dates)
    return str(path)


def make_ch6(path, depth_sim, seed=3, fallback_truth=None) -> str:
    """A selected-set file in the build_ch6_selected.py layout (no replacement, K of N_CAND per truth)."""
    rng = np.random.default_rng(seed)
    base = 1500.0 + 0.016 * NATIVE - 20.0 * np.exp(-NATIVE / 150.0)
    truth = (base[None, :] + rng.normal(0, 1.0, (N_TRUTH, NATIVE.size))).astype(np.float32)
    cand = (base[None, :] + rng.normal(0, 1.5, (N_CAND, NATIVE.size))).astype(np.float32)
    sel = np.array([rng.choice(N_CAND, K, replace=False) for _ in range(N_TRUTH)], dtype=np.int32)
    fb = np.zeros(N_TRUTH, dtype=bool)
    if fallback_truth is not None:
        fb[fallback_truth] = True
    tdates = (np.datetime64("2023-01-01") + 6 * np.arange(N_TRUTH)).astype(str)
    cdates = (np.datetime64("2022-12-01") + 3 * np.arange(N_CAND)).astype(str)
    np.savez(path, depth_native=NATIVE, depth_sim=np.asarray(depth_sim, dtype=float),
             truth_native=truth, truth_sim=np.array([np.interp(depth_sim, NATIVE, t.astype(float)) for t in truth]),
             truth_dates=tdates, cand_native=cand, cand_dates=cdates,
             cand_latlon=np.column_stack([np.full(N_CAND, 45.0), np.linspace(-8.4, -7.6, N_CAND)]),
             sel=sel, replacement_fallback=fb, attrs_json=np.array(json.dumps({"sigma_target": 1.2, "K": K})))
    return str(path)


def _block(pool, **mismatch) -> dict:
    # The tests below pin the construction as built on 3 Nov 2026 (column truth, the ocean seeded with default_rng(seed));
    # the defaults of 4 Nov (ch6_truth = 'pool', seed_mode = 'independent') are tested in TestPoolTruthAndOwnStream.
    if mismatch.get("observed_profile") == "ch6":
        mismatch.setdefault("ch6_truth", "column")
    mismatch.setdefault("seed_mode", "coupled")
    return {"type": "mismatch", "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
            "gebco_path": None, "bathymetry": {"type": "flat", "depth_m": 280.0}, "resolution": {"horizontal_m": 2000.0},
            "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0, **mismatch}}


def _ocean(pool, **mismatch):
    return create_ocean(load_config({}, overrides={"ocean": _block(pool, **mismatch)}).ocean)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("ch6env")
    pool = make_pool(d / "pool.npz")
    assert _digest(np.load(pool)["profiles"]) == POOL_DIGEST
    depth_sim = np.load(pool)["depths"]
    return {"pool": pool, "ch6": make_ch6(d / "ch6.npz", depth_sim), "dir": d, "depth_sim": depth_sim}


@pytest.fixture(scope="module")
def sets(files):
    return Ch6SelectedSet(files["ch6"])


class TestCh6Draw:
    def test_truth_in_the_water_and_a_member_of_its_set_observed(self, files, sets):
        o = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        for seed in range(200):
            o.resample_ssp(seed)
            d = o.last_draw
            i, j, k = d["true_index"], d["estimate_index"], d["member"]
            assert d["observed"] == "ch6" and d["ch6_role"] == "obs_varies"
            assert 0 <= i < N_TRUTH and 0 <= k < K and sets.sel[i, k] == j
            assert j in sets.sel[i].tolist()
            assert np.array_equal(o._range_independent_profile, sets.truth_sim[i])
            assert np.array_equal(o.get_conditioning_ssp(), np.interp(files["depth_sim"], NATIVE, sets.cand_native[j].astype(float)))
            dn = sets.cand_native[j].astype(float) - sets.truth_native[i].astype(float)
            assert d["realised_std"] == pytest.approx(float(np.std(dn)))
            assert d["sigma_target"] == 1.2 and d["truth_date"] == sets.truth_dates[i] and d["candidate_date"] == sets.cand_dates[j]

    def test_truth_varies_swaps_the_roles(self, files, sets):
        a = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        b = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"], ch6_role="truth_varies")
        for seed in range(60):
            a.resample_ssp(seed)
            b.resample_ssp(seed)
            assert (a.last_draw["true_index"], a.last_draw["estimate_index"]) == (b.last_draw["true_index"], b.last_draw["estimate_index"])
            assert np.array_equal(b.get_conditioning_ssp(), a._range_independent_profile)
            assert np.array_equal(b._range_independent_profile, a.get_conditioning_ssp())
            assert b.last_draw["ch6_role"] == "truth_varies"

    def test_the_same_seed_reproduces_the_draw(self, files):
        o1 = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        o2 = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        for seed in (0, 7, 42, 100_000):
            o1.resample_ssp(seed)
            first = (dict(o1.last_draw), _digest(o1.get_conditioning_ssp()), _digest(o1._range_independent_profile))
            o2.resample_ssp(seed + 1)
            o2.resample_ssp(seed)
            assert first == (dict(o2.last_draw), _digest(o2.get_conditioning_ssp()), _digest(o2._range_independent_profile))
        # i then k from the reset seed's generator
        rng = np.random.default_rng(42)
        o1.resample_ssp(42)
        assert (o1.last_draw["true_index"], o1.last_draw["member"]) == (int(rng.integers(0, N_TRUTH)), int(rng.integers(0, K)))

    def test_draws_cover_every_truth_and_member(self, files):
        o = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        seen = set()
        for seed in range(600):
            o.resample_ssp(seed)
            seen.add((o.last_draw["true_index"], o.last_draw["member"]))
        assert seen == {(i, k) for i in range(N_TRUTH) for k in range(K)}

    def test_fallback_flag_is_reported(self, files):
        path = make_ch6(Path(files["dir"]) / "ch6_fb.npz", files["depth_sim"], fallback_truth=2)
        o = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=path)
        flags = {}
        for seed in range(100):
            o.resample_ssp(seed)
            flags[o.last_draw["true_index"]] = o.last_draw["replacement_fallback"]
        assert flags[2] is True and not any(v for i, v in flags.items() if i != 2)

    def test_environment_observes_the_candidate(self, files):
        import gymnasium as gym

        cfg = load_config({}, overrides={
            "ocean": _block(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"]),
            "observation": {"components": {"sound_speed_profile": True}},
            "propagation": {"model": "spherical"}, "termination": {"out_of_bounds": False},
        })
        env = gym.make("Marlin-v3", config=cfg)
        try:
            _, info = env.reset(seed=11)
            u = env.unwrapped
            draw = info["profile_draw"]
            assert draw["observed"] == "ch6"
            assert np.allclose(u._conditioning_profile(), u.ocean.get_conditioning_ssp())
            _, info2 = env.reset(seed=11)
            assert info2["profile_draw"] == draw
        finally:
            env.close()

    def test_multisite_sites_draw_their_own_sets(self, files):
        site = _block(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        cfg = load_config({}, overrides={"ocean": {"type": "multisite", "sites": [site, site],
                                                     "site_seed_mode": "independent"}})
        o = create_ocean(cfg.ocean)
        for seed in range(20):
            o.resample_ssp(seed)
            d = o.last_draw
            assert d["observed"] == "ch6" and d["site_index"] in (0, 1)
            assert np.array_equal(o.get_conditioning_ssp(), o.active_site.get_conditioning_ssp())


class TestCh6Validation:
    def test_needs_a_selection_file(self, files):
        with pytest.raises(ValidationError, match="ch6_selection_file"):
            load_config({}, overrides={"ocean": _block(files["pool"], observed_profile="ch6")})

    def test_needs_severity_one(self, files):
        b = _block(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"])
        b["ssp_mismatch"]["mismatch_scale"] = 0.5
        with pytest.raises(ValidationError, match="mismatch_scale"):
            load_config({}, overrides={"ocean": b})

    def test_unknown_role_is_rejected(self, files):
        with pytest.raises(ValidationError):
            load_config({}, overrides={"ocean": _block(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"], ch6_role="both")})

    def test_depth_grid_must_match_the_pool(self, files):
        path = make_ch6(Path(files["dir"]) / "ch6_grid.npz", np.arange(30) * 10.0)
        with pytest.raises(ValueError, match="depth grid"):
            _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=path)

    def test_missing_files_are_errors_not_downloads(self, files):
        with pytest.raises(FileNotFoundError):
            _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=str(Path(files["dir"]) / "absent.npz"))
        with pytest.raises(FileNotFoundError):
            _ocean(str(Path(files["dir"]) / "absent_pool.npz"), observed_profile="ch6", ch6_selection_file=files["ch6"])

    def test_defaults_leave_the_legacy_modes_alone(self):
        cfg = load_config({}, overrides={})
        assert cfg.ocean.ssp_mismatch.ch6_selection_file is None and cfg.ocean.ssp_mismatch.ch6_role == "obs_varies"


class TestOtherModesUnchanged:
    @pytest.mark.parametrize("mode", sorted(LEGACY_DRAWS))
    def test_draws_match_the_main_checkout_before_ch6(self, files, mode):
        kw = {"median": {}, "true": {}, "median_scaled": {}, "lagged": {"lag_days_min": 5.0, "lag_days_max": 40.0},
              "forecast": {"sigma_target": 1.2}, "selected": {"sigma_target": 1.2}}[mode]
        b = _block(files["pool"], observed_profile=mode.replace("_scaled", ""), **kw)
        if mode == "median_scaled":
            b["ssp_mismatch"]["mismatch_scale"] = 0.5
        o = create_ocean(load_config({}, overrides={"ocean": b}).ocean)
        for seed, (i, j, lag, cond, field) in LEGACY_DRAWS[mode].items():
            o.resample_ssp(seed)
            d = o.last_draw
            assert set(d) == LEGACY_KEYS[mode]
            assert (d["true_index"], d["estimate_index"], d["lag_days"]) == (i, j, lag), seed
            assert _digest(o.get_conditioning_ssp()) == cond, seed
            assert _digest(o._range_independent_profile) == field, seed


SITE_FILE = REPO / "experiments" / "paper_c" / "cache" / "celtic_sea_ch6_selected_train_corrected.npz"


@pytest.mark.skipif(not SITE_FILE.exists(), reason="the stored data of the curriculum paper is not here")
def test_celtic_sea_of_the_training_configuration():
    """Stage 3B at the Celtic Sea, as its configuration file has it, draws from the stored profile sets."""
    config = json.loads((REPO / "experiments" / "paper_b" / "configs" / "cur5_s4b.json").read_text())
    sites = config["curriculum"]["stages"][-1]["env_overrides"]["ocean"]["sites"]
    block = next(b for b in sites if b["ssp_mismatch"]["ch6_selection_file"].endswith(SITE_FILE.name))
    o = create_ocean(load_config({}, overrides={"ocean": block}).ocean)
    s = o._ch6
    assert s.n_truth == 179 and s.K == 200
    for seed in range(30):
        o.resample_ssp(seed)
        d = o.last_draw
        assert d["estimate_index"] in s.sel[d["true_index"]].tolist()
        # ch6_truth is 'pool': the water is the pool profile of the truth's date.
        assert np.array_equal(o._range_independent_profile, o._sampler.profiles[int(o._ch6_pool_index[d["true_index"]])])


class TestPoolTruthAndOwnStream:
    """The defaults of 4 Nov 2026 on the synthetic files: the pool profile of the truth's date is the water, the
    estimate adds the selected deviation, and the ocean's stream is its own."""

    def test_pool_truth_obs_varies(self, files, sets):
        o = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"], ch6_truth="pool", seed_mode="independent")
        pool = np.load(files["pool"])
        by_date = {str(d)[:10]: k for k, d in enumerate(pool["dates"])}
        for seed in range(100):
            o.resample_ssp(seed)
            d = o.last_draw
            i, j = d["true_index"], d["estimate_index"]
            water = pool["profiles"][by_date[str(sets.truth_dates[i])[:10]]]
            np.testing.assert_allclose(o._range_independent_profile, water, atol=1e-12)
            dev = sets.cand_native[j].astype(float) - sets.truth_native[i].astype(float)
            np.testing.assert_allclose(o.get_conditioning_ssp() - water, np.interp(files["depth_sim"], NATIVE, dev), atol=1e-9)
            assert d["ch6_truth"] == "pool"

    def test_pool_truth_truth_varies(self, files, sets):
        o = _ocean(files["pool"], observed_profile="ch6", ch6_selection_file=files["ch6"], ch6_truth="pool",
                   ch6_role="truth_varies", seed_mode="independent")
        pool = np.load(files["pool"])
        by_date = {str(d)[:10]: k for k, d in enumerate(pool["dates"])}
        for seed in range(50):
            o.resample_ssp(seed)
            i, j = o.last_draw["true_index"], o.last_draw["estimate_index"]
            water = pool["profiles"][by_date[str(sets.truth_dates[i])[:10]]]
            np.testing.assert_allclose(o.get_conditioning_ssp(), water, atol=1e-12)
            dev = sets.cand_native[j].astype(float) - sets.truth_native[i].astype(float)
            np.testing.assert_allclose(o._range_independent_profile - water, np.interp(files["depth_sim"], NATIVE, dev), atol=1e-9)

    def test_own_stream_differs_from_default_rng_and_is_reproducible(self, files):
        a = _ocean(files["pool"], observed_profile="lagged", lag_days_min=1.0, lag_days_max=60.0, seed_mode="independent")
        b = _ocean(files["pool"], observed_profile="lagged", lag_days_min=1.0, lag_days_max=60.0, seed_mode="independent")
        c = _ocean(files["pool"], observed_profile="lagged", lag_days_min=1.0, lag_days_max=60.0, seed_mode="coupled")
        same, differ = 0, 0
        for seed in range(100):
            for o in (a, b, c):
                o.resample_ssp(seed)
            same += a.last_draw == b.last_draw
            differ += a.last_draw["true_index"] != c.last_draw["true_index"] or a.last_draw["lag_days"] != c.last_draw["lag_days"]
        assert same == 100 and differ > 50
