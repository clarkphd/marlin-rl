"""Conformance tests for curriculum-training / Requirement: A forecast estimate scales a random pool state to the published forecast error.

The synthetic pool is 30 dated states on a 10 m grid of 40 levels whose last 10
levels are padding identical on every date. The 'lagged' and 'median' draws pinned
in LEGACY_DRAWS were recorded on this pool with the implementation of 31 Oct 2026,
before the forecast mode existed (scratchpad record_legacy_draws.py), so the other
modes are shown to be unchanged by the addition.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from marlin.config.loader import load_config
from marlin.ocean import create_ocean
from marlin.ocean.mismatch import pooled_pair_std, varying_levels

N_DATES, N_LEVELS, N_PADDED = 30, 40, 10
SIGMA_TARGET = 1.2
POOL_DIGEST = "bf79fc3abd99f6ce"
#: Draws of the implementation before the forecast mode, per (mode, seed): true index,
#: estimate index, lag in days, digest of the conditioning profile, digest of the field.
LEGACY_DRAWS = {
    "lagged": {
        0: (25, 23, 12.0, "9666b4915ebc442d", "fe26e40e10b7c19b"),
        1: (14, 8, 36.0, "ba4a4c0993722933", "6b1088ac0688be0d"),
        2: (25, 22, 18.0, "8abea9e3f96fd787", "fe26e40e10b7c19b"),
        3: (24, 22, 12.0, "8abea9e3f96fd787", "7330b308c2453bb2"),
        11: (4, 0, 24.0, "536c6530254b9ff2", "9f6b801c27806ce8"),
        42: (2, 0, 12.0, "536c6530254b9ff2", "bca5285196fe5709"),
        1234: (29, 26, 18.0, "9b34ce31a386179f", "cb7fe590a19480b5"),
        100_000: (4, 0, 24.0, "536c6530254b9ff2", "9f6b801c27806ce8"),
        4_204_000: (4, 0, 24.0, "536c6530254b9ff2", "9f6b801c27806ce8"),
    },
    "median": {
        0: (25, None, None, "75307210c1ed747b", "fe26e40e10b7c19b"),
        1: (14, None, None, "75307210c1ed747b", "6b1088ac0688be0d"),
        2: (25, None, None, "75307210c1ed747b", "fe26e40e10b7c19b"),
        3: (24, None, None, "75307210c1ed747b", "7330b308c2453bb2"),
        11: (4, None, None, "75307210c1ed747b", "9f6b801c27806ce8"),
        42: (2, None, None, "75307210c1ed747b", "bca5285196fe5709"),
        1234: (29, None, None, "75307210c1ed747b", "cb7fe590a19480b5"),
        100_000: (4, None, None, "75307210c1ed747b", "9f6b801c27806ce8"),
        4_204_000: (4, None, None, "75307210c1ed747b", "9f6b801c27806ce8"),
    },
}


def _digest(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()[:16]


def make_pool(path, n_dates=N_DATES, n_levels=N_LEVELS, n_padded=N_PADDED, seed=7) -> str:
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


def _block(pool, **mismatch) -> dict:
    return {"type": "mismatch", "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
            "gebco_path": None, "bathymetry": {"type": "flat", "depth_m": 280.0}, "resolution": {"horizontal_m": 2000.0},
            "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0, **mismatch}}


def _ocean(pool, **mismatch):
    return create_ocean(load_config({}, overrides={"ocean": _block(pool, **mismatch)}).ocean)


@pytest.fixture(scope="module")
def pool(tmp_path_factory) -> str:
    path = make_pool(tmp_path_factory.mktemp("forecast") / "pool.npz")
    assert _digest(np.load(path)["profiles"]) == POOL_DIGEST, "the synthetic pool drifted from the one the legacy draws were recorded on"
    return path


@pytest.fixture(scope="module")
def forecast_ocean(pool):
    return _ocean(pool, observed_profile="forecast", sigma_target=SIGMA_TARGET)


class TestSigmaRand:
    def test_varying_levels_exclude_constant_padding(self, pool):
        mask = varying_levels(np.load(pool)["profiles"])
        assert mask.sum() == N_LEVELS - N_PADDED
        assert not mask[N_LEVELS - N_PADDED:].any() and mask[: N_LEVELS - N_PADDED].all()

    def test_varying_levels_exclude_edge_extended_padding(self):
        """The Paper C pools are built by np.interp from the valid CMEMS levels onto a deeper 10 m grid,
        so below the valid column each date's bottom value is repeated: the padding varies across dates."""
        rng = np.random.default_rng(3)
        cmems_levels = np.array([0.49, 10.0, 25.0, 55.0, 109.73])  # valid column 109.73 m, as the Celtic Sea
        grid = np.arange(0.0, 200.0, 10.0)  # 0..100 m interpolated (11 levels), 110..190 m edge-extended (9)
        profiles = np.array([np.interp(grid, cmems_levels, 1500.0 + rng.normal(0.0, 1.0, cmems_levels.size)) for _ in range(20)])
        assert profiles.std(axis=0).min() > 0.1  # the padded levels are not constant across dates
        mask = varying_levels(profiles)
        assert mask[:11].all() and not mask[11:].any()

    def test_sigma_rand_is_the_all_pairs_pooled_std_over_the_varying_levels(self, pool):
        P = np.load(pool)["profiles"]
        mask = varying_levels(P)
        i, j = np.triu_indices(P.shape[0], k=1)
        brute = float(np.sqrt(np.mean((P[j][:, mask] - P[i][:, mask]) ** 2)))
        assert pooled_pair_std(P) == pytest.approx(brute, rel=1e-12)
        # including the padded levels would dilute it
        assert brute > float(np.sqrt(np.mean((P[j] - P[i]) ** 2)))

    def test_sigma_rand_needs_two_states_and_a_varying_level(self):
        with pytest.raises(ValueError, match="two"):
            pooled_pair_std(np.ones((1, 5)))
        with pytest.raises(ValueError, match="padding"):
            pooled_pair_std(np.ones((4, 5)))


class TestForecastDraw:
    def test_realised_error_averages_sigma_target_over_many_draws(self, forecast_ocean):
        o = forecast_ocean
        realised = []
        for seed in range(2000):
            o.resample_ssp(seed)
            realised.append(o.last_draw["realised_std"])
        realised = np.asarray(realised)
        assert realised.mean() == pytest.approx(SIGMA_TARGET, rel=0.10)
        assert float(np.sqrt(np.mean(realised**2))) == pytest.approx(SIGMA_TARGET, rel=0.05)

    def test_padded_levels_have_no_error_and_the_estimate_is_a_scaled_pool_difference(self, forecast_ocean, pool):
        P = np.load(pool)["profiles"]
        o = forecast_ocean
        n_valid = N_LEVELS - N_PADDED
        for seed in range(25):
            o.resample_ssp(seed)
            d = o.last_draw
            i, j, s = d["true_index"], d["estimate_index"], d["scale"]
            assert j is not None and j != i and 0 <= j < N_DATES
            err = o.get_conditioning_ssp() - o._range_independent_profile
            assert np.all(err[n_valid:] == 0.0)
            assert np.any(err[:n_valid] != 0.0)
            assert np.allclose(o.get_conditioning_ssp(), P[i] + s * (P[j] - P[i]))
            assert d["realised_std"] == pytest.approx(float(np.sqrt(np.mean(err[:n_valid] ** 2))))

    def test_scale_is_sigma_target_over_sigma_rand(self, forecast_ocean, pool):
        o = forecast_ocean
        o.resample_ssp(5)
        d = o.last_draw
        assert d["sigma_target"] == SIGMA_TARGET
        assert d["sigma_rand"] == pytest.approx(pooled_pair_std(np.load(pool)["profiles"]))
        assert d["scale"] == pytest.approx(SIGMA_TARGET / d["sigma_rand"])

    def test_last_draw_fields(self, forecast_ocean):
        o = forecast_ocean
        o.resample_ssp(9)
        d = o.last_draw
        assert set(d) == {"observed", "true_index", "estimate_index", "lag_days", "scale", "sigma_target", "sigma_rand", "realised_std"}
        assert d["observed"] == "forecast" and d["lag_days"] is None
        assert isinstance(d["true_index"], int) and isinstance(d["estimate_index"], int)
        for k in ("scale", "sigma_target", "sigma_rand", "realised_std"):
            assert isinstance(d[k], float) and d[k] > 0.0

    def test_the_same_seed_reproduces_the_draw(self, pool):
        a = _ocean(pool, observed_profile="forecast", sigma_target=SIGMA_TARGET)
        b = _ocean(pool, observed_profile="forecast", sigma_target=SIGMA_TARGET)
        for seed in (0, 7, 123, 4_204_000):
            a.resample_ssp(seed)
            da, ca = dict(a.last_draw), a.get_conditioning_ssp()
            a.resample_ssp(seed + 1)
            a.resample_ssp(seed)
            assert a.last_draw == da and np.array_equal(a.get_conditioning_ssp(), ca)
            b.resample_ssp(seed)
            assert b.last_draw == da and np.array_equal(b.get_conditioning_ssp(), ca)

    def test_the_forecast_error_does_not_scale_with_the_severity(self, pool):
        """At severity 0.5 the truth sits halfway to the median; the estimate's error keeps sigma_target."""
        o = _ocean(pool, observed_profile="forecast", sigma_target=SIGMA_TARGET, mismatch_scale=0.5)
        realised = []
        for seed in range(1500):
            o.resample_ssp(seed)
            realised.append(o.last_draw["realised_std"])
        assert float(np.sqrt(np.mean(np.square(realised)))) == pytest.approx(SIGMA_TARGET, rel=0.05)

    def test_environment_observes_the_estimate_and_reports_the_draw(self, pool):
        import gymnasium as gym

        cfg = load_config({}, overrides={
            "ocean": _block(pool, observed_profile="forecast", sigma_target=SIGMA_TARGET),
            "observation": {"components": {"sound_speed_profile": True}},
            "propagation": {"model": "spherical"}, "termination": {"out_of_bounds": False},
        })
        env = gym.make("Marlin-v3", config=cfg)
        _, info = env.reset(seed=11)
        u = env.unwrapped
        draw = info["profile_draw"]
        assert draw["observed"] == "forecast" and draw["estimate_index"] != draw["true_index"]
        assert draw["sigma_target"] == SIGMA_TARGET and draw["realised_std"] > 0.0
        assert np.allclose(u._conditioning_profile(), u.ocean.get_conditioning_ssp())
        env.close()


class TestForecastValidation:
    @pytest.mark.parametrize("sigma_target", [None, 0.0, -1.0])
    def test_forecast_needs_a_positive_sigma_target(self, pool, sigma_target):
        with pytest.raises(ValueError, match="sigma_target"):
            load_config({}, overrides={"ocean": _block(pool, observed_profile="forecast", sigma_target=sigma_target)})

    def test_forecast_is_an_accepted_mode_and_the_others_keep_sigma_target_optional(self, pool):
        cfg = load_config({}, overrides={"ocean": _block(pool, observed_profile="forecast", sigma_target=0.7)})
        assert cfg.ocean.ssp_mismatch.observed_profile == "forecast"
        for mode in ("median", "true"):
            cfg = load_config({}, overrides={"ocean": _block(pool, observed_profile=mode)})
            assert cfg.ocean.ssp_mismatch.sigma_target is None

    def test_unknown_mode_is_rejected(self, pool):
        with pytest.raises(ValueError, match="forecast"):
            load_config({}, overrides={"ocean": _block(pool, observed_profile="hindcast")})


class TestOtherModesUnchanged:
    @pytest.mark.parametrize("mode", ["lagged", "median"])
    def test_draws_match_the_implementation_before_the_forecast_mode(self, pool, mode):
        kw = {"lag_days_min": 5.0, "lag_days_max": 40.0} if mode == "lagged" else {}
        o = _ocean(pool, observed_profile=mode, **kw)
        for seed, (i, j, lag, cond, field) in LEGACY_DRAWS[mode].items():
            o.resample_ssp(seed)
            d = o.last_draw
            assert set(d) == {"true_index", "estimate_index", "lag_days", "observed"}
            assert (d["true_index"], d["estimate_index"], d["lag_days"]) == (i, j, lag), seed
            assert _digest(o.get_conditioning_ssp()) == cond, seed
            assert _digest(o._range_independent_profile) == field, seed
