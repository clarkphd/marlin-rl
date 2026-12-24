"""Conformance tests for curriculum-training /
Requirement: Histogram matching keeps its reference and needs a candidate surplus."""

from __future__ import annotations

import logging

import numpy as np

from marlin.ocean.ssp_sampler import SSPMismatchSampler


def _candidates(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    depths = np.arange(0.0, 2000.0 + 5.0, 10.0)
    ref = 1500.0 + 0.016 * depths - 20.0 * np.exp(-depths / 300.0)
    amp = rng.normal(0.0, 3.0, (n, 1))
    cands = (
        ref[None, :]
        + amp * np.exp(-depths / 200.0)[None, :]
        + rng.normal(0.0, 0.3, (n, depths.size))
    )
    return depths, ref, cands


class TestHistogramMatchingReferenceAndSurplus:
    def test_matched_pool_median_is_the_matching_reference(self):
        depths, ref, cands = _candidates(400)
        sampler = SSPMismatchSampler()
        sampler.build_histogram_matched(
            ref, cands, depths, sigma_target=0.6, n_select=60, rng=np.random.default_rng(1)
        )
        assert np.array_equal(sampler.median_profile, ref)
        assert sampler.n_profiles == 60 < cands.shape[0]

    def test_matching_without_a_surplus_is_reported_as_a_no_op(self, caplog):
        depths, ref, cands = _candidates(40)
        sampler = SSPMismatchSampler()
        with caplog.at_level(logging.WARNING, logger="marlin.ocean.ssp_sampler"):
            sampler.build_histogram_matched(
                ref, cands, depths, sigma_target=0.6, n_select=60, rng=np.random.default_rng(1)
            )
        n_kept = int(np.sum(np.std(cands - ref[None, :], axis=1) <= 2.0 * 0.6))
        assert sampler.n_profiles == n_kept <= 40
        assert any("no-op" in r.getMessage() for r in caplog.records)
