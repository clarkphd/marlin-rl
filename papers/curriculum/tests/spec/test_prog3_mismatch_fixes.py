"""Fixes of 4 Nov 2026 to the profile-mismatch draws and the GPU solver wrapper.

1. ssp_mismatch.seed_mode = 'independent': on a seeded reset the ocean draws from its own stream, so the estimate
   (here the lagged estimate's age) is independent of the source position the environment draws from the same seed;
   'coupled' keeps the earlier default_rng(seed) behaviour.
2. ssp_mismatch.ch6_truth = 'pool': the chapter-6 truth is the pool's profile on the truth's date (the water of every
   other stage) and the estimate is that profile plus the selected candidate's deviation from the truth column; the
   'column' truth held the deep sites constant below ~4000 m and removed the convergence zone.
3. The CuPyRAM wrapper reads cupyram >= 0.3's result dict and raises on failure instead of silently returning
   spherical spreading.
The data-backed tests skip when the ATL3 pool or the chapter-6 set file is absent (e.g. on a cluster node).
"""
from __future__ import annotations

import sys
import types
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
POOL = REPO / "experiments/paper_b/cache/atl3_eval_tb.npz"          # from the data archive (README)
CH6 = REPO / "experiments/paper_c/data/ch6_build/experiments/paper_c/cache/atl3_ch6_selected_eval.npz"


def _env(ssp_mismatch: dict):
    import gymnasium as gym
    import marlin  # noqa: F401
    from marlin.config.loader import _deep_merge, load_config
    from marlin.config.schema import MarlinConfig

    base = load_config(REPO / "experiments/paper_b/env_config_prog_v2.json").model_dump()
    ocean = {"type": "mismatch", "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
             "time": {"year": 2025, "month": 6, "day": 15}, "gebco_path": None,
             "bathymetry": {"type": "flat", "depth_m": 4924.0}, "resolution": {"horizontal_m": 1000.0},
             "ssp_mismatch": {"enabled": True, "sigma_target": None, "n_profiles": 250, "profile_cache": str(POOL),
                              "mismatch_scale": 1.0, **ssp_mismatch}}
    ov = {"propagation": {"model": "spherical"}, "source": {"frequency_hz": 15.0, "position_m": "random"},
          "platform": {"position_m": "random"}, "ocean": ocean}
    return gym.make("Marlin-v3", config=MarlinConfig(**_deep_merge(deepcopy(base), ov)))


def _lag_vs_source(seed_mode: str, n: int = 300) -> tuple[float, float]:
    env = _env({"observed_profile": "lagged", "lag_days_min": 1.0, "lag_days_max": 90.0, "seed_mode": seed_mode})
    u = env.unwrapped
    rows = []
    for sd in range(9_000_000, 9_000_000 + n):
        env.reset(seed=sd)
        rows.append((u.ocean.last_draw["lag_days"], u.source.position[0], u.source.position[1]))
    r = np.asarray(rows, float)
    return float(np.corrcoef(r[:, 0], r[:, 1])[0, 1]), float(np.corrcoef(r[:, 0], r[:, 2])[0, 1])


@pytest.mark.skipif(not POOL.exists(), reason="ATL3 pool not on this machine")
class TestSeedMode:
    """Requirement: A seeded reset can draw the profiles from the ocean's own stream"""

    def test_independent_stream_decouples_estimate_from_geometry(self):
        cx, cy = _lag_vs_source("independent")
        assert abs(cx) < 0.2 and abs(cy) < 0.2, (cx, cy)

    def test_coupled_stream_reproduces_the_earlier_coupling(self):
        cx, cy = _lag_vs_source("coupled")
        assert max(abs(cx), abs(cy)) > 0.5, (cx, cy)

    def test_independent_stream_is_reproducible(self):
        env = _env({"observed_profile": "lagged", "lag_days_min": 1.0, "lag_days_max": 90.0})
        draws = []
        for _ in range(2):
            env.reset(seed=123)
            draws.append(dict(env.unwrapped.ocean.last_draw))
        assert draws[0]["true_index"] == draws[1]["true_index"] and draws[0]["lag_days"] == draws[1]["lag_days"]


@pytest.mark.skipif(not (POOL.exists() and CH6.exists()), reason="ATL3 pool or chapter-6 set not on this machine")
class TestCh6PoolTruth:
    """Requirement: The chapter-6 estimate perturbs the pool profile of the truth's date"""

    def _pairs(self, truth: str, n: int = 60):
        from marlin.ocean.ch6_selection import Ch6SelectedSet

        env = _env({"observed_profile": "ch6", "ch6_selection_file": str(CH6), "ch6_role": "obs_varies", "ch6_truth": truth})
        oc = env.unwrapped.ocean
        s = Ch6SelectedSet(CH6)
        pool = np.load(POOL, allow_pickle=True)
        by_date = {str(d)[:10]: k for k, d in enumerate(pool["dates"])}
        out = []
        for sd in range(n):
            env.reset(seed=sd)
            d = oc.last_draw
            out.append((d, np.asarray(oc._range_independent_profile, float), np.asarray(oc.get_conditioning_ssp(), float),
                        np.asarray(pool["profiles"][by_date[d["truth_date"]]], float), s))
        return out

    def test_water_is_the_pool_profile_and_estimate_adds_the_selected_deviation(self):
        for d, water, obs, pool_c, s in self._pairs("pool"):
            assert np.all(np.isfinite(water)) and np.all(np.isfinite(obs))
            np.testing.assert_allclose(water, pool_c, atol=1e-9)
            dev = s.candidate_native(d["estimate_index"]) - s.truth_native[d["true_index"]]
            np.testing.assert_allclose(obs - water, np.interp(s.depth_sim, s.depth_native, dev), atol=1e-9)

    def test_deep_convergence_zone_survives(self):
        def has_cz(c):
            i = int(np.argmin(c))
            return bool((c[i:] >= c[0]).any())
        pairs = self._pairs("pool")
        assert all(has_cz(w) == has_cz(p) for _, w, _, p, _ in pairs)
        assert sum(has_cz(w) for _, w, _, _, _ in pairs) > 0.6 * len(pairs)

    def test_column_truth_reproduces_the_earlier_construction(self):
        for d, water, obs, _, s in self._pairs("column", n=10):
            np.testing.assert_allclose(water, s.truth_sim[d["true_index"]], atol=1e-9)
            np.testing.assert_allclose(obs, s.candidate_sim(d["estimate_index"]), atol=1e-9)


class TestCuPyRAMWrapper:
    def _slice(self):
        class FakeSlice:
            total_range = 1000.0
            depths = np.linspace(0.0, 100.0, 11)
            bathymetry = np.full(5, 100.0)

            def prepare_for_pyram(self):
                return {k: np.zeros(2) for k in ("z_ss", "rp_ss", "cw", "z_sb", "rp_sb", "cb", "rhob", "attn", "rbzb")}
        return FakeSlice()

    def _install(self, monkeypatch, cls):
        mod = types.ModuleType("cupyram")
        mod.CuPyRAM = cls
        monkeypatch.setitem(sys.modules, "cupyram", mod)

    def test_reads_the_result_dict(self, monkeypatch):
        class Fake:
            def __init__(self, **kw):
                pass

            def run(self):
                return {"TL Grid": np.full((3, 4), 70.0), "TL Line": np.array([60.0, 65.0, 71.5, 72.0]),
                        "Ranges": np.arange(4.0), "Depths": np.arange(3.0), "c0": 1500.0}
        self._install(monkeypatch, Fake)
        from marlin.acoustics.cupyram import CuPyRAMModel

        r = CuPyRAMModel().run(self._slice(), 15.0, 50.0, 20.0)
        assert r.model_name == "cupyram" and r.pl_at_receiver == 72.0 and r.pl_grid.shape == (4, 3)

    def test_failure_raises_instead_of_spherical(self, monkeypatch):
        class Broken:
            def __init__(self, **kw):
                pass

            def run(self):
                raise RuntimeError("CUDA_ERROR_INVALID_IMAGE")
        self._install(monkeypatch, Broken)
        from marlin.acoustics.cupyram import CuPyRAMModel

        with pytest.raises(RuntimeError, match="CuPyRAM propagation failed"):
            CuPyRAMModel().run(self._slice(), 15.0, 50.0, 20.0)


CH6_CORR = CH6.with_name("atl3_ch6_selected_eval_corrected.npz")


@pytest.mark.skipif(not (POOL.exists() and CH6_CORR.exists()), reason="ATL3 pool or the corrected chapter-6 set not on this machine")
class TestCorrectedSets:
    """Requirement: The corrected chapter 6 selection holds every level to the published error at its own depth"""

    def _env(self):
        return _env({"observed_profile": "ch6", "ch6_selection_file": str(CH6_CORR), "ch6_role": "obs_varies", "ch6_truth": "pool"})

    def test_estimate_is_finite_and_the_deviation_is_held_below_the_candidate_column(self):
        from marlin.ocean.ch6_selection import Ch6SelectedSet

        env = self._env()
        oc = env.unwrapped.ocean
        s = Ch6SelectedSet(CH6_CORR)
        undefined_seen = False
        for sd in range(80):
            env.reset(seed=sd)
            d = oc.last_draw
            water = np.asarray(oc._range_independent_profile, float)
            obs = np.asarray(oc.get_conditioning_ssp(), float)
            assert np.all(np.isfinite(water)) and np.all(np.isfinite(obs))
            dev = s.candidate_native(d["estimate_index"]) - s.truth_native[d["true_index"]]
            ok = np.isfinite(dev)
            undefined_seen |= not ok.all()
            np.testing.assert_allclose(obs - water, np.interp(s.depth_sim, s.depth_native[ok], dev[ok]), atol=1e-9)
            assert np.isfinite(d["realised_rms"])
        assert undefined_seen or np.isfinite(s.cand_native).all()

    def test_selected_sets_meet_the_standardised_acceptance(self):
        z = np.load(CH6_CORR, allow_pickle=False)
        sc = np.asarray(z["sigma_c_native"], float)
        u = (z["cand_native"][z["sel"]].astype(float) - z["truth_native"].astype(float)[:, None, :]) / sc[None, None, :]
        rms = np.sqrt(np.nanmean(u**2, axis=(1, 2)))
        assert np.mean(np.abs(rms - 1.0) <= 0.03) >= 0.9
        assert np.nanmean(np.abs(u) > 4.0) < 0.01
