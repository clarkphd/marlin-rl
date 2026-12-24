"""Conformance tests for curriculum-training / Requirement: The chapter 6 selection matches the pooled mismatch to the forecast-error target.

The thesis chapter 6 sound-speed-profile uncertainty construction.

``marlin.ocean.ch6_selection``: the sigma_target recipe, the integer histogram target, the selection (greedy L1,
swaps, restarts, with and without replacement), the candidate pool of a space-time record, and the chapter's own
validation.
"""

from __future__ import annotations

import importlib
import sys
import os
from pathlib import Path

import numpy as np
import pytest

from marlin.ocean import ch6_selection as ch6

REPO = Path(__file__).resolve().parents[2]
CHAPTER_DIR = REPO.parent / "dev" / "sim_to_real" / "sampling_scripts"
T7_PREFIX = Path(os.environ.get("PAPERC_SSP_CACHE", "experiments/paper_c/data/ssp_cache")) / "ssp_cache_86201020a336"  # raw CMEMS; not in the archive
T7_OK = Path(f"{T7_PREFIX}_temp.nc").exists() and Path(f"{T7_PREFIX}_sal.nc").exists()


def chapter_module(name: str):
    """Import a module of the chapter's code (MARLIN2 dev/sim_to_real/sampling_scripts) without leaving its paths behind."""
    if not (CHAPTER_DIR / f"{name}.py").exists():
        pytest.skip(f"chapter code {CHAPTER_DIR / name}.py not available")
    pytest.importorskip("xarray")
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    if not hasattr(np, "trapz"):  # the chapter code predates numpy 2
        np.trapz = np.trapezoid
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(CHAPTER_DIR))
        return importlib.import_module(name)
    finally:
        sys.path[:] = saved


def synthetic_delta(n=300, D=30, seed=0):
    """Candidates whose mismatches range from too narrow to too wide, with offsets."""
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.3, 3.0, (n, 1))
    return rng.normal(0.0, 1.0, (n, D)) * scale + rng.normal(0.0, 0.5, (n, 1))


# ── sigma_target ─────────────────────────────────────────────────────


class TestSigmaTarget:
    def test_rmsd_steps_follow_the_layer_table(self):
        z = np.array([0.5, 4.9, 5.0, 99.9, 100.0, 299.0, 300.0, 799.0, 800.0, 1999.0, 2000.0, 4999.0, 5000.0, 5700.0])
        sT = ch6.rmsd_steps(z, ch6.GLO12_RMSD_T["forecast"])
        assert sT.tolist() == [0.59, 0.59, 0.94, 0.94, 0.86, 0.86, 0.48, 0.48, 0.20, 0.20, 0.28, 0.28, 0.28, 0.28]

    def test_sigma_c_two_sided_and_one_sided(self):
        z = np.array([1.0, 50.0, 500.0])
        T, S = np.array([25.0, 20.0, 8.0]), np.array([36.0, 36.0, 35.0])
        sT, sS = np.array([0.6, 0.9, 0.5]), np.array([0.4, 0.2, 0.08])
        two = ch6.sigma_c_profile(T, S, z, sT, sS, two_sided=True)
        one = ch6.sigma_c_profile(T, S, z, sT, sS, two_sided=False)
        cp = ch6.mackenzie(T + sT, S + sS, z)
        cm = ch6.mackenzie(T - sT, S - sS, z)
        c0 = ch6.mackenzie(T, S, z)
        assert np.allclose(two, 0.5 * np.abs(cp - cm))
        assert np.allclose(one, np.abs(cp - c0))

    def test_trapezoid_depth_rms(self):
        z = np.array([0.0, 10.0, 30.0])
        s = np.array([1.0, 2.0, 2.0])
        expected = np.sqrt((0.5 * (1 + 4) * 10 + 0.5 * (4 + 4) * 20) / 30.0)
        assert ch6.sigma_target_trapezoid(z, s) == pytest.approx(expected)
        assert np.isnan(ch6.sigma_target_trapezoid(z[:1], s[:1]))

    @pytest.mark.skipif(not T7_OK, reason="the chapter's CMEMS cache is not present (PAPERC_SSP_CACHE)")
    def test_chapter_box_values(self):
        """1.341 m/s with the chapter text's recipe, 1.337 m/s with the chapter code's, at 31 N, 44 W."""
        sys.path.insert(0, str(REPO / "experiments" / "paper_c"))
        try:
            st = importlib.import_module("sigma_target_ch6")
        finally:
            sys.path.remove(str(REPO / "experiments" / "paper_c"))
        chk = st.chapter_box_check()
        assert chk["available"]
        assert round(chk["sigma_target_spec_m_s"], 3) == 1.341
        assert round(chk["sigma_target_chapter_code_m_s"], 3) == 1.337


# ── histogram target and bins ────────────────────────────────────────


class TestTarget:
    @pytest.mark.parametrize("K,D,sigma", [(200, 46, 1.34), (20, 44, 1.3375), (200, 23, 3.37), (7, 5, 0.05)])
    def test_counts_are_integers_summing_to_K_times_D(self, K, D, sigma):
        edges = ch6.histogram_edges(sigma)
        n = ch6.target_counts(K * D, edges, sigma)
        assert n.dtype.kind == "i" and (n >= 0).all() and int(n.sum()) == K * D
        # within one count of the Gaussian mass in each bin (largest remainder)
        p = ch6.gaussian_cdf(edges[1:], sigma) - ch6.gaussian_cdf(edges[:-1], sigma)
        raw = p / p.sum() * K * D
        assert np.all(np.abs(n - raw) < 1.0)
        assert np.array_equal(n, n[::-1]) or np.abs(n - n[::-1]).max() <= 1  # symmetric up to the remainder

    def test_forty_bins_over_plus_minus_four_sigma(self):
        e = ch6.histogram_edges(1.4)
        assert e.size == 41 and e[0] == pytest.approx(-5.6) and e[-1] == pytest.approx(5.6)
        assert np.allclose(np.diff(e), 5.6 * 2 / 40)
        assert ch6.histogram_edges(0.01)[-1] == pytest.approx(0.1)  # the chapter's 0.1 m/s floor

    def test_out_of_range_values_are_dropped(self):
        edges = ch6.histogram_edges(1.0)
        delta = np.array([[0.0, 0.5, 4.5, -10.0, np.nan]])
        h = ch6.candidate_histograms(delta, edges)
        assert h.sum() == 2

    def test_matches_the_chapter_target_function(self):
        f15 = chapter_module("fig15_base_random_reject_delta_c")
        for sigma, n_total in [(1.3375, 880), (1.4011, 9200), (3.37, 4600)]:
            edges = ch6.histogram_edges(sigma)
            chap_edges = np.linspace(-max(0.1, 4 * sigma), max(0.1, 4 * sigma), 41)
            assert np.array_equal(edges, chap_edges)
            assert np.array_equal(ch6.target_counts(n_total, edges, sigma), f15.target_hist_counts(n_total, chap_edges, sigma))


# ── selection ────────────────────────────────────────────────────────


class TestSelection:
    def test_without_replacement_selects_K_distinct_candidates(self):
        delta = synthetic_delta()
        r = ch6.select_histogram_matched(delta, 1.0, K=50, rng=3)
        assert r.indices.shape == (50,) and np.unique(r.indices).size == 50
        assert r.indices.min() >= 0 and r.indices.max() < delta.shape[0]
        assert not r.replacement and not r.replacement_fallback and r.accept == "strict"
        assert r.l1 == int(np.abs(r.counts - r.target).sum()) == min(r.l1_per_restart)

    def test_selection_beats_a_random_subset(self):
        delta = synthetic_delta(seed=1)
        sigma, K = 1.0, 40
        r = ch6.select_histogram_matched(delta, sigma, K=K, rng=0)
        edges, target = r.edges, r.target

        def l1(rows):
            return int(np.abs(ch6.candidate_histograms(delta[rows], edges).sum(axis=0) - target).sum())

        rng = np.random.default_rng(5)
        assert r.l1 < min(l1(rng.choice(delta.shape[0], K, replace=False)) for _ in range(50))
        assert abs(delta[r.indices].std() - sigma) < abs(delta.std() - sigma)

    @pytest.mark.parametrize("accept", ["strict", "le"])
    def test_swaps_never_increase_the_error(self, accept):
        for seed in range(6):
            trace: list = []
            r = ch6.select_histogram_matched(synthetic_delta(seed=seed), 1.0, K=30, rng=seed, accept=accept,
                                             restarts=3, trace=trace)
            assert len(trace) == len(r.l1_per_restart)
            for (greedy_l1, path), final in zip(trace, r.l1_per_restart):
                seq = [greedy_l1, *path]
                steps = np.diff(seq)
                assert (steps < 0).all() if accept == "strict" else (steps <= 0).all()
                assert seq[-1] == final

    def test_deterministic_for_a_seed(self):
        delta = synthetic_delta(seed=2)
        a = ch6.select_histogram_matched(delta, 1.0, K=25, rng=11)
        b = ch6.select_histogram_matched(delta, 1.0, K=25, rng=np.random.default_rng(11))
        c = ch6.select_histogram_matched(delta, 1.0, K=25, rng=12)
        assert np.array_equal(a.indices, b.indices) and a.l1 == b.l1
        assert not np.array_equal(np.sort(a.indices), np.sort(c.indices)) or a.l1 == c.l1

    def test_fallback_to_replacement_when_too_few_candidates(self):
        delta = synthetic_delta(n=12, seed=4)
        r = ch6.select_histogram_matched(delta, 1.0, K=30, rng=0)
        assert r.replacement_fallback and r.replacement
        assert r.indices.size == 30 and np.unique(r.indices).size <= 12

    def test_chapter_code_mode_forces_replacement_and_le(self):
        r = ch6.select_histogram_matched(synthetic_delta(seed=6), 1.0, K=20, rng=0, mode="chapter_code")
        assert r.replacement and r.accept == "le" and not r.replacement_fallback
        with pytest.raises(ValueError):
            ch6.select_histogram_matched(synthetic_delta(), 1.0, K=5, mode="other")

    def test_chapter_code_mode_equals_the_chapter_function(self):
        """Draw for draw: fig15.sample_exact_hist_match(allow_replacement=True) and mode='chapter_code'."""
        f15 = chapter_module("fig15_base_random_reject_delta_c")
        rng = np.random.default_rng(9)
        ref_depths = np.array([0.5, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 250.0, 500.0, 1000.0])
        ref = 1500.0 + 0.016 * ref_depths - 25.0 * np.exp(-ref_depths / 120.0)
        cands = []
        for k in range(150):
            nz = int(rng.integers(6, ref_depths.size + 1))  # some shorter columns, edge-extended as in the chapter
            zz = ref_depths[:nz]
            cands.append((ref[:nz] + rng.normal(0, rng.uniform(0.3, 3.0), nz) + rng.normal(0, 0.8), zz))
        pts = rng.uniform(0, 1, (150, 2))
        sigma = 1.2
        for K, seed in [(20, 72), (20, 73), (35, 5)]:
            chap, _ = f15.sample_exact_hist_match(ref, ref_depths, cands, pts, K, sigma, 41, 4.0, 2000, 25, seed, True)
            delta = np.array([f15.delta_values_on_ref_grid(ref, ref_depths, s, d) for s, d in cands])
            mine = ch6.select_histogram_matched(delta, sigma, K=K, rng=np.random.default_rng(seed), mode="chapter_code")
            chap_idx = [next(i for i, c in enumerate(cands) if c is p) for p in chap]
            assert chap_idx == mine.indices.tolist()


# ── candidate pool on a space-time record ────────────────────────────


def synthetic_record(n_t=200, ny=7, nx=7, seed=0) -> ch6.SpaceTimeRecord:
    rng = np.random.default_rng(seed)
    depth = np.array([0.5, 3.0, 10.0, 25.0, 50.0, 80.0, 120.0, 200.0])
    lat = 45.0 + (np.arange(ny) - ny // 2) / 12.0
    lon = -8.0 + (np.arange(nx) - nx // 2) / 12.0
    base = 1495.0 + 0.016 * depth - 10.0 * np.exp(-depth / 40.0)
    season = 3.0 * np.sin(2 * np.pi * np.arange(n_t) / 60.0)[:, None, None, None] * np.exp(-depth / 60.0)
    c = (base + season + rng.normal(0, 0.6, (n_t, ny, nx, depth.size))).astype(np.float32)
    n_valid = np.full((ny, nx), depth.size, dtype=np.int16)
    n_valid[0, 0] = 0  # land
    n_valid[0, 1] = 4  # shallow
    c[:, 0, 0, :] = np.nan
    c[:, 0, 1, 4:] = np.nan
    times = np.datetime64("2023-01-01") + np.arange(n_t).astype("timedelta64[D]")
    half = 3.0 / 12.0
    return ch6.SpaceTimeRecord(times=times, lat=lat, lon=lon, depth=depth, c=c, n_valid=n_valid,
                               box=(45.0 - half, 45.0 + half, -8.0 - half, -8.0 + half), centre=(45.0, -8.0))


class TestCandidatePool:
    def test_pool_rules(self):
        rec = synthetic_record()
        iy, ix = rec.nearest_wet_cell(*rec.centre)
        assert (iy, ix) == (3, 3)
        t0, t_min, t_max = 100, 40, 160
        truth, zt = rec.column(t0, iy, ix)
        sigma, alpha = 0.8, 1.5
        cp = ch6.draw_candidate_pool(rec, t0, (iy, ix), truth, zt, sigma, np.random.default_rng(1),
                                     t_min=t_min, t_max=t_max, alpha=alpha, n_candidates=400, max_rounds=50,
                                     dt_max=600.0, dt_step=3.0, dx_max=30.0, dx_step=3.0)
        keys = [tuple(k) for k in cp.keys.tolist()]
        assert len(set(keys)) == len(keys)  # deduplicated
        assert (t0, iy, ix) not in keys  # the truth's own column is excluded
        assert all(rec.n_valid[k[1], k[2]] > 0 for k in keys)  # no land
        assert all(t_min <= k[0] <= t_max for k in keys)  # inside the truth's block
        assert np.all(np.isin(np.abs(cp.dt_days) % 3, [0]))
        assert np.all(np.std(cp.profiles - truth[None, :], axis=1) <= alpha * sigma + 1e-12)
        assert cp.profiles.shape == (cp.n_filtered, zt.size) and cp.n_raw >= cp.n_filtered
        # the profile of a candidate is its column interpolated onto the truth's levels
        k = keys[0]
        col, zc = rec.column(*k)
        assert np.allclose(cp.profiles[0], np.interp(zt, zc, col))
        # the block of 121 days holds 41 dt bins
        assert cp.n_valid_bins == 41 * 11
        assert cp.counters["land"] + cp.counters["duplicate"] + cp.counters["self"] + cp.counters["outside_box"] > 0

    def test_pool_is_deterministic(self):
        rec = synthetic_record(seed=3)
        truth, zt = rec.column(50, 3, 3)
        kw = dict(t_min=0, t_max=199, n_candidates=200, dx_max=30.0)
        a = ch6.draw_candidate_pool(rec, 50, (3, 3), truth, zt, 1.0, np.random.default_rng(4), **kw)
        b = ch6.draw_candidate_pool(rec, 50, (3, 3), truth, zt, 1.0, np.random.default_rng(4), **kw)
        assert np.array_equal(a.keys, b.keys) and np.array_equal(a.profiles, b.profiles)


# ── the chapter's validation (golden) ────────────────────────────────


@pytest.mark.slow
@pytest.mark.skipif(not T7_OK, reason="the chapter's CMEMS cache is not present (PAPERC_SSP_CACHE)")
def test_golden_chapter_validation():
    """Chapter 6, Figs. match_date1/2: random 6.15 (mean 2.34) -> selected 1.37 (-0.11) on 2024-02-17 and
    random 4.50 (1.08) -> selected 1.33 (-0.02) on 2024-03-15, K = 20, alpha = 1.5, as the fig16 suite.

    The chapter's own code builds the sigma grid, the candidate pool and the random baseline; the
    selection is ch6.select_histogram_matched(mode='chapter_code') and must equal the chapter's
    sample_exact_hist_match index for index. The text's own variant (no replacement, strict swaps)
    must land within 3 % of sigma_target on both pools.
    """
    S = chapter_module("fig16_resampling_figure_suite")
    f15 = chapter_module("fig15_base_random_reject_delta_c")
    f12 = chapter_module("fig12_t0_grid_uncertainty_cz")
    cache_mod = chapter_module("ssp_data_cache")
    seed = 42
    sig = S.compute_sigma_profiles(31.0, -44.0, 1.0, None)
    assert round(sig.sigma_target, 4) == 1.3375
    cache = cache_mod.SSPDataCache(lat_min=30.5, lat_max=31.5, lon_min=-44.5, lon_max=-43.5)
    cache.ensure_data_available()
    idxs = S.select_ref_time_idxs(cache.times, 600.0, n=2)
    dt_bins = np.arange(-600.0, 600.0 + 1e-6, 3.0)
    dx_bins = np.arange(0, 60.0 + 1e-6, 3.0)
    quoted = {"2024-02-17": (6.15, 2.34, 1.37, -0.11), "2024-03-15": (4.50, 1.08, 1.33, -0.02)}
    for i, ref in enumerate(idxs, start=1):
        date = str(cache.times[ref])[:10]
        dt_s, dx_s, sg = f12.compute_sigma_grid(cache, ref_time_idx=ref, center_lat=31.0, center_lon=-44.0, dt_bins=dt_bins,
                                                dx_bins=dx_bins, n_samples_per_bin=4, n_depth_points=50, seed=seed + i)
        grid = f12.median_grid_from_samples(dt_s, dx_s, sg, dt_bins, dx_bins)
        gi = np.column_stack(np.where(np.isfinite(grid)))
        pts = np.column_stack([dt_bins[gi[:, 1]], dx_bins[gi[:, 0]]])
        ref_ssp, ref_depths, cp, cpts = f15.build_candidate_pool(
            cache, ref_time_idx=ref, center_lat=31.0, center_lon=-44.0, candidate_points_all=pts, n_candidates=3000,
            seed=seed + 20 + i, sigma_target=sig.sigma_target, sigma_mult_filter=1.5)
        chap, _ = f15.sample_exact_hist_match(ref_ssp=ref_ssp, ref_depths=ref_depths, candidate_profiles=cp,
                                              candidate_points=cpts, n_profiles=20, sigma_target=sig.sigma_target,
                                              n_bins=41, hist_sigma_mult=4.0, n_iters=2000, n_restarts=25,
                                              seed=seed + 30 + i, allow_replacement=True)
        _, _, base, _ = f15.sample_base_random(cache, ref_time_idx=ref, center_lat=31.0, center_lon=-44.0,
                                               candidate_points_all=pts, n_profiles=20, seed=seed + 40 + i)
        delta = np.array([f15.delta_values_on_ref_grid(ref_ssp, ref_depths, s, d) for s, d in cp])
        mine = ch6.select_histogram_matched(delta, sig.sigma_target, K=20, rng=np.random.default_rng(seed + 30 + i),
                                            mode="chapter_code")
        chap_idx = [next(k for k, c in enumerate(cp) if c is p) for p in chap]
        assert chap_idx == mine.indices.tolist()
        rnd = np.concatenate([f15.delta_values_on_ref_grid(ref_ssp, ref_depths, s, d) for s, d in base])
        sel = delta[mine.indices].ravel()
        r_std, r_mean, s_std, s_mean = quoted[date]
        assert round(float(np.std(rnd)), 2) == r_std and round(float(np.mean(rnd)), 2) == r_mean
        assert round(float(np.std(sel)), 2) == s_std and round(float(np.mean(sel)), 2) == s_mean
        spec = ch6.select_histogram_matched(delta, sig.sigma_target, K=20, rng=np.random.default_rng(seed + 30 + i))
        assert np.unique(spec.indices).size == 20
        assert abs(delta[spec.indices].std() / sig.sigma_target - 1.0) <= 0.03
    cache.close()


# ── options (all off by default): A overflow bins, B no extension, C RMS pre-filter ──


class TestOptions:
    def test_overflow_target_has_the_tails_and_sums_to_K_times_D(self):
        sigma = 1.4
        edges = ch6.histogram_edges(sigma)
        n = ch6.target_counts_overflow(200 * 46, edges, sigma)
        assert n.size == edges.size + 1 and int(n.sum()) == 200 * 46 and (n >= 0).all()
        tail = 1.0 - ch6.gaussian_cdf(np.array([4 * sigma]), sigma)[0]
        assert n[0] <= np.ceil(tail * 200 * 46) and n[-1] <= np.ceil(tail * 200 * 46)
        h = ch6.candidate_histograms_overflow(np.array([[-9.0, -5.6, 0.0, 5.6, 5.7, np.nan]]), edges)
        assert h[0, 0] == 1 and h[0, -1] == 1 and h[0, 1:-1].sum() == 3

    def test_overflow_avoids_mismatches_beyond_four_sigma(self):
        rng = np.random.default_rng(0)
        sigma, D = 1.0, 40
        clean = rng.normal(0.0, 1.0, (200, D))
        spiky = rng.normal(0.0, 0.9, (200, D))
        spiky[:, :3] = rng.choice([-8.0, 8.0], (200, 3))  # three far outliers per profile, cheap without overflow
        delta = np.concatenate([spiky, clean])
        off = ch6.select_histogram_matched(delta, sigma, K=60, rng=1)
        on = ch6.select_histogram_matched(delta, sigma, K=60, rng=1, overflow=True)
        beyond = lambda r: int(np.sum(np.abs(delta[r.indices]) > 4 * sigma))  # noqa: E731
        assert on.overflow and not off.overflow and on.target.size == off.target.size + 2
        assert beyond(on) < beyond(off)
        assert abs(delta[on.indices].std() - sigma) < abs(delta[off.indices].std() - sigma)

    def test_defaults_are_the_chapter(self):
        delta = synthetic_delta(seed=8)
        a = ch6.select_histogram_matched(delta, 1.0, K=25, rng=4)
        b = ch6.select_histogram_matched(delta, 1.0, K=25, rng=4, overflow=False)
        assert np.array_equal(a.indices, b.indices) and a.target.size == 40
        rec = synthetic_record(seed=5)
        truth, zt = rec.column(80, 3, 3)
        kw = dict(t_min=0, t_max=199, n_candidates=150, dx_max=30.0)
        p1 = ch6.draw_candidate_pool(rec, 80, (3, 3), truth, zt, 1.0, np.random.default_rng(2), **kw)
        p2 = ch6.draw_candidate_pool(rec, 80, (3, 3), truth, zt, 1.0, np.random.default_rng(2), extend_below=True, prefilter="std", **kw)
        assert np.array_equal(p1.keys, p2.keys) and np.array_equal(p1.profiles, p2.profiles)

    def test_no_extension_leaves_levels_below_the_candidate_column_undefined(self):
        rec = synthetic_record(seed=1)
        truth, zt = rec.column(100, 3, 3)
        kw = dict(t_min=0, t_max=199, n_candidates=3000, max_rounds=20, dx_max=45.0, alpha=50.0)
        ext = ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, 1.0, np.random.default_rng(3), **kw)
        nox = ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, 1.0, np.random.default_rng(3), extend_below=False, **kw)
        shallow = [r for r, k in enumerate(nox.keys.tolist()) if (k[1], k[2]) == (0, 1)]
        assert shallow, "the shallow cell was not drawn"
        for r in shallow:
            col, zc = rec.column(*nox.keys[r])
            below = zt > zc[-1]
            assert np.isnan(nox.profiles[r][below]).all() and np.isfinite(nox.profiles[r][~below]).all()
            assert np.allclose(nox.profiles[r][~below], np.interp(zt[~below], zc, col))
        assert np.isfinite(ext.profiles).all()
        deep = [r for r, k in enumerate(nox.keys.tolist()) if (k[1], k[2]) != (0, 1)]
        assert np.isfinite(nox.profiles[deep]).all()

    def test_rms_prefilter_counts_the_offset(self):
        rec = synthetic_record(seed=2)
        rec.c[:, 5:, :, :] += np.float32(4.0)  # rows 5-6: a uniform 4 m/s offset, no change of shape
        truth, zt = rec.column(100, 3, 3)
        sigma, alpha = 1.0, 1.5
        kw = dict(t_min=40, t_max=160, n_candidates=600, dx_max=30.0, alpha=alpha)
        std = ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, sigma, np.random.default_rng(5), **kw)
        rms = ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, sigma, np.random.default_rng(5), prefilter="rms", **kw)
        d_rms = rms.profiles - truth[None, :]
        assert np.all(np.sqrt(np.mean(d_rms**2, axis=1)) <= alpha * sigma + 1e-12)
        assert any(k[1] >= 5 for k in std.keys.tolist())  # the shape-only filter keeps offset columns
        assert not any(k[1] >= 5 for k in rms.keys.tolist())
        with pytest.raises(ValueError):
            ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, sigma, np.random.default_rng(5), prefilter="mad", **kw)


# ── corrected construction (4 Nov 2026): standardised pre-filter and second-moment polish ──


class TestCorrectedConstruction:
    """Requirement: The corrected chapter 6 selection holds every level to the published error at its own depth"""

    def test_scale_applies_the_prefilter_to_the_standardised_mismatch(self):
        rec = synthetic_record(seed=2)
        truth, zt = rec.column(100, 3, 3)
        sc = np.linspace(0.5, 2.0, zt.size)
        alpha = 1.2
        kw = dict(t_min=40, t_max=160, n_candidates=600, dx_max=30.0, alpha=alpha, prefilter="rms")
        pool = ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, 99.0, np.random.default_rng(5), scale=sc, **kw)
        u = (pool.profiles - truth[None, :]) / sc[None, :]
        assert pool.n_filtered > 0
        assert np.all(np.sqrt(np.mean(u**2, axis=1)) <= alpha + 1e-12)  # threshold alpha, not alpha * sigma_target
        with pytest.raises(ValueError):
            ch6.draw_candidate_pool(rec, 100, (3, 3), truth, zt, 1.0, np.random.default_rng(5), scale=sc[:-1], **kw)

    def test_polish_brings_the_second_moment_to_sigma_squared_within_the_l1_limit(self):
        rng = np.random.default_rng(3)
        D = 20
        # depth-coherent mismatches: one value per profile repeated over depth, as on a mixed shelf column
        lumps = np.repeat(rng.normal(0.0, 0.8, (400, 1)), D, axis=1)
        plain = ch6.select_histogram_matched(lumps, 1.0, K=100, rng=7, overflow=True)
        pol = ch6.select_histogram_matched(lumps, 1.0, K=100, rng=7, overflow=True, polish_iters=50000, polish_tol=0.5)
        assert pol.l1_before_polish == plain.l1 and pol.polish_swaps > 0
        assert abs(pol.second_moment - 1.0) < abs(plain.second_moment - 1.0)
        assert pol.l1 <= 1.5 * plain.l1
        assert np.unique(pol.indices).size == 100
        assert np.isclose(pol.second_moment, np.mean(lumps[pol.indices] ** 2))

    def test_polish_is_off_by_default(self):
        delta = synthetic_delta(seed=8)
        a = ch6.select_histogram_matched(delta, 1.0, K=25, rng=4)
        assert a.l1_before_polish is None and a.polish_swaps == 0
