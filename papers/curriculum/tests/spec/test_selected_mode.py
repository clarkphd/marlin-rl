"""Conformance tests for curriculum-training / Requirement: A selected estimate is an unmodified pool state matched to the forecast error.

Same synthetic pool as test_forecast_mode.py: 30 dated states on a 10 m grid of 40
levels, the last 10 levels padding identical on every date.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from marlin.config.loader import load_config
from marlin.ocean import create_ocean
from marlin.ocean.mismatch import varying_levels
from marlin.ocean.ssp_sampler import SSPMismatchSampler

N_DATES, N_LEVELS, N_PADDED = 30, 40, 10
SIGMA_TARGET = 1.2
POOL_DIGEST = "bf79fc3abd99f6ce"
SELECTED_KEYS = {"observed", "true_index", "estimate_index", "lag_days", "n_candidates", "n_selected", "fallback", "selected_rms", "realised_std", "sigma_target"}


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


def make_offset_pool(path) -> str:
    """Seven states on 12 levels: the base, four with structure only (RMS ~0.5 m/s from the base), two pure offsets of +-5 m/s."""
    rng = np.random.default_rng(11)
    depths = np.arange(12) * 10.0
    base = 1500.0 + 0.016 * depths
    rows = [base] + [base + rng.normal(0.0, 0.5, depths.size) for _ in range(4)] + [base + 5.0, base - 5.0]
    profiles = np.array(rows)
    np.savez(path, depths=depths, profiles=profiles, median=np.median(profiles, axis=0))
    return str(path)


def _block(pool, depth_m: float = 280.0, **mismatch) -> dict:
    return {"type": "mismatch", "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
            "gebco_path": None, "bathymetry": {"type": "flat", "depth_m": depth_m}, "resolution": {"horizontal_m": 2000.0},
            "ssp_mismatch": {"enabled": True, "profile_cache": pool, "mismatch_scale": 1.0, **mismatch}}


def _ocean(pool, depth_m: float = 280.0, **mismatch):
    return create_ocean(load_config({}, overrides={"ocean": _block(pool, depth_m, **mismatch)}).ocean)


def _rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


@pytest.fixture(scope="module")
def pool(tmp_path_factory) -> str:
    path = make_pool(tmp_path_factory.mktemp("selected") / "pool.npz")
    assert _digest(np.load(path)["profiles"]) == POOL_DIGEST
    return path


@pytest.fixture(scope="module")
def profiles(pool):
    return np.load(pool)["profiles"]


@pytest.fixture(scope="module")
def selected_ocean(pool):
    return _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET)


class TestGreedyHistogramSelection:
    def test_prefers_candidates_with_the_target_spread(self):
        rng = np.random.default_rng(0)
        sigma, D = 1.0, 200
        on_target = rng.normal(0.0, sigma, (15, D))
        too_wide = rng.normal(0.0, 3.0 * sigma, (15, D))
        delta = np.concatenate([too_wide, on_target])
        sel = SSPMismatchSampler.greedy_histogram_selection(delta, sigma, n_select=10, n_bins=40)
        assert sel.shape == (10,) and len(set(sel.tolist())) == 10
        assert (sel >= 15).sum() >= 9  # almost only the on-target rows
        assert np.array_equal(sel, SSPMismatchSampler.greedy_histogram_selection(delta, sigma, 10, 40))

    def test_n_select_is_capped_at_the_candidates(self):
        delta = np.random.default_rng(1).normal(0.0, 1.0, (4, 30))
        sel = SSPMismatchSampler.greedy_histogram_selection(delta, 1.0, n_select=20)
        assert sorted(sel.tolist()) == [0, 1, 2, 3]

    def test_reduces_the_histogram_error_against_the_first_k(self):
        rng = np.random.default_rng(2)
        sigma, D, K = 1.0, 100, 8
        delta = rng.normal(0.0, 1.0, (40, 1)) * rng.uniform(0.3, 3.0, (40, 1)) + rng.normal(0.0, 0.5, (40, D))
        edges = np.linspace(-4 * sigma, 4 * sigma, 41)
        centres = edges[:-1] + 0.5 * (edges[1] - edges[0])
        target = np.exp(-0.5 * (centres / sigma) ** 2)
        target = target / target.sum() * (K * D)

        def l1(rows):
            return float(np.abs(np.histogram(delta[rows].ravel(), bins=edges)[0] - target).sum())

        sel = SSPMismatchSampler.greedy_histogram_selection(delta, sigma, K)
        assert l1(sel) < l1(np.arange(K))


class TestSelectedDraw:
    def test_estimate_is_an_unmodified_pool_state_other_than_the_truth(self, selected_ocean, profiles):
        o = selected_ocean
        for seed in range(100):
            o.resample_ssp(seed)
            d = o.last_draw
            i, j = d["true_index"], d["estimate_index"]
            assert j is not None and j != i and 0 <= j < N_DATES
            assert np.array_equal(o.get_conditioning_ssp(), profiles[j])
            assert not d["fallback"]
            sel, n_cand, fb, srms = o._selection_cache[i]
            assert j in sel.tolist() and sel.size == d["n_selected"] == min(20, n_cand) and n_cand == d["n_candidates"]
            assert len(set(sel.tolist())) == sel.size and i not in sel.tolist()
            assert d["selected_rms"] == srms == pytest.approx(_rms((profiles[sel] - profiles[i])[:, varying_levels(profiles)]))

    def test_realised_std_is_closer_to_sigma_target_than_a_random_state(self, selected_ocean, profiles):
        o = selected_ocean
        mask = varying_levels(profiles)
        rng = np.random.default_rng(99)
        realised, random_state = [], []
        for seed in range(1500):
            o.resample_ssp(seed)
            d = o.last_draw
            i = d["true_index"]
            assert d["realised_std"] == pytest.approx(_rms((profiles[d["estimate_index"]] - profiles[i])[mask]))
            realised.append(d["realised_std"])
            k = int(rng.integers(0, N_DATES - 1))
            k = k + 1 if k >= i else k
            random_state.append(_rms((profiles[k] - profiles[i])[mask]))
        realised, random_state = np.asarray(realised), np.asarray(random_state)
        assert abs(_rms(realised) - SIGMA_TARGET) < abs(_rms(random_state) - SIGMA_TARGET)
        assert abs(realised.mean() - SIGMA_TARGET) < abs(random_state.mean() - SIGMA_TARGET)

    def test_a_smaller_k_matches_more_tightly(self, pool, profiles):
        mask = varying_levels(profiles)
        pooled = {}
        for k in (20, 5):
            o = _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET, selection_k=k)
            vals = []
            for seed in range(1500):
                o.resample_ssp(seed)
                vals.append(o.last_draw["realised_std"])
                assert o.last_draw["n_selected"] <= k
            pooled[k] = _rms(vals)
        assert abs(pooled[5] - SIGMA_TARGET) <= abs(pooled[20] - SIGMA_TARGET)
        assert pooled[5] == pytest.approx(SIGMA_TARGET, rel=0.15)

    def test_fallback_when_sigma_target_is_tiny_and_warns_once_per_truth(self, pool, profiles, caplog):
        import logging

        o = _ocean(pool, observed_profile="selected", sigma_target=1e-3)
        mask = varying_levels(profiles)
        truths = set()
        with caplog.at_level(logging.WARNING, logger="marlin.ocean.mismatch"):
            for seed in range(40):
                o.resample_ssp(seed)
                d = o.last_draw
                i = d["true_index"]
                truths.add(i)
                others = np.delete(np.arange(N_DATES), i)
                nearest = int(others[np.argmin(np.sqrt(np.mean((profiles[others] - profiles[i])[:, mask] ** 2, axis=1)))])
                assert d["fallback"] is True and d["n_candidates"] == 0 and d["n_selected"] == 1
                assert d["estimate_index"] == nearest
                assert np.array_equal(o.get_conditioning_ssp(), profiles[nearest])
                assert d["selected_rms"] == pytest.approx(_rms((profiles[nearest] - profiles[i])[mask]))
                assert d["realised_std"] == pytest.approx(d["selected_rms"]) and d["realised_std"] > 100 * d["sigma_target"]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "Selected estimate" in r.getMessage()]
        assert len(truths) < 40  # some truths were drawn more than once ...
        assert len(warnings) == len(truths)  # ... and each warned exactly once
        assert all("fallback" in r.getMessage() for r in warnings)

    def test_warnings_name_exactly_the_truths_outside_the_band(self, pool, caplog):
        """A supported truth (selected_rms within 0.75..1.25 sigma_target) is silent; an unsupported one warns once."""
        import logging

        o = _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET)
        with caplog.at_level(logging.WARNING, logger="marlin.ocean.mismatch"):
            rms_by_truth = {i: o._selected_set(i)[3] for i in range(N_DATES)}
            for i in range(N_DATES):
                o._selected_set(i)  # cached: no second warning
        outside = {i for i, r in rms_by_truth.items() if not 0.75 * SIGMA_TARGET <= r <= 1.25 * SIGMA_TARGET}
        warned = [int(r.getMessage().split("truth ")[1].split(":")[0]) for r in caplog.records if "Selected estimate" in r.getMessage()]
        assert len(outside) < N_DATES  # the pool supports the target for most truths ...
        assert sorted(warned) == sorted(outside)  # ... and the warnings name exactly the others, once each

    def test_prefilter_uses_the_pooled_rms_so_a_uniform_offset_counts(self, tmp_path):
        """Chapter 6's shape-only (np.std) pre-filter would pass the +-5 m/s offset states; the RMS one does not."""
        pool = make_offset_pool(tmp_path / "offsets.npz")
        P = np.load(pool)["profiles"]
        o = _ocean(pool, depth_m=100.0, observed_profile="selected", sigma_target=1.0)
        sel, n_cand, fb, srms = o._selected_set(0)
        assert n_cand == 4 and not fb
        assert set(sel.tolist()) <= {1, 2, 3, 4} and sel.size == 4
        assert np.std(P[5] - P[0]) < 1e-9 < 2.0 * 1.0 < _rms(P[5] - P[0])  # offset: zero std, RMS 5
        assert srms == pytest.approx(_rms(P[sel] - P[0]))

    def test_the_same_seed_reproduces_the_draw(self, pool):
        a = _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET)
        b = _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET)
        for seed in (0, 7, 123, 4_204_000):
            a.resample_ssp(seed)
            da, ca = dict(a.last_draw), a.get_conditioning_ssp()
            a.resample_ssp(seed + 1)
            a.resample_ssp(seed)
            assert a.last_draw == da and np.array_equal(a.get_conditioning_ssp(), ca)
            b.resample_ssp(seed)
            assert b.last_draw == da and np.array_equal(b.get_conditioning_ssp(), ca)

    def test_selected_set_is_cached_per_truth(self, pool):
        o = _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET)
        assert o._selection_cache == {}
        o.resample_ssp(3)
        i = o.last_draw["true_index"]
        first = o._selected_set(i)
        assert o._selected_set(i) is first
        assert set(o._selection_cache) == {i}

    def test_last_draw_fields(self, selected_ocean):
        o = selected_ocean
        o.resample_ssp(9)
        d = o.last_draw
        assert set(d) == SELECTED_KEYS
        assert d["observed"] == "selected" and d["lag_days"] is None
        assert isinstance(d["true_index"], int) and isinstance(d["estimate_index"], int)
        assert isinstance(d["n_candidates"], int) and isinstance(d["n_selected"], int) and isinstance(d["fallback"], bool)
        assert isinstance(d["realised_std"], float) and isinstance(d["selected_rms"], float) and d["sigma_target"] == SIGMA_TARGET

    def test_estimate_stays_a_pool_state_below_severity_one(self, pool, profiles):
        o = _ocean(pool, observed_profile="selected", sigma_target=SIGMA_TARGET, mismatch_scale=0.5)
        for seed in range(10):
            o.resample_ssp(seed)
            assert np.array_equal(o.get_conditioning_ssp(), profiles[o.last_draw["estimate_index"]])

    def test_environment_observes_the_estimate_and_reports_the_draw(self, pool, profiles):
        import gymnasium as gym

        cfg = load_config({}, overrides={
            "ocean": _block(pool, observed_profile="selected", sigma_target=SIGMA_TARGET),
            "observation": {"components": {"sound_speed_profile": True}},
            "propagation": {"model": "spherical"}, "termination": {"out_of_bounds": False},
        })
        env = gym.make("Marlin-v3", config=cfg)
        _, info = env.reset(seed=11)
        u = env.unwrapped
        draw = info["profile_draw"]
        assert draw["observed"] == "selected" and draw["estimate_index"] != draw["true_index"] and not draw["fallback"]
        assert np.array_equal(u.ocean.get_conditioning_ssp(), profiles[draw["estimate_index"]])
        assert np.allclose(u._conditioning_profile(), u.ocean.get_conditioning_ssp())
        env.close()


class TestSelectedValidation:
    @pytest.mark.parametrize("sigma_target", [None, 0.0, -1.0])
    def test_selected_needs_a_positive_sigma_target(self, pool, sigma_target):
        with pytest.raises(ValueError, match="sigma_target"):
            load_config({}, overrides={"ocean": _block(pool, observed_profile="selected", sigma_target=sigma_target)})

    def test_selection_parameters_have_defaults_and_bounds(self, pool):
        cfg = load_config({}, overrides={"ocean": _block(pool, observed_profile="selected", sigma_target=0.7)})
        m = cfg.ocean.ssp_mismatch
        assert (m.selection_alpha, m.selection_k) == (2.0, 20)
        with pytest.raises(ValueError):
            load_config({}, overrides={"ocean": _block(pool, observed_profile="selected", sigma_target=0.7, selection_alpha=0.0)})
        with pytest.raises(ValueError):
            load_config({}, overrides={"ocean": _block(pool, observed_profile="selected", sigma_target=0.7, selection_k=0)})
