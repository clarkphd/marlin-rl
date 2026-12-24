r"""Thesis chapter 6 sound-speed-profile uncertainty construction.

The selection-based resampling of the sound speed chapter of the thesis
(``chapters/chapter6.tex``, Methodology; code ``dev/sim_to_real/sampling_scripts``
of MARLIN2: ``fig14_workflow_ssp_rmsd.py``, ``fig15_base_random_reject_delta_c.py``,
``fig16_resampling_figure_suite.py``), for one truth column at a time:

1. **Target level.** The CMEMS GLO12 forecast RMSD of temperature and salinity by
   depth layer, applied as steps on the native levels, propagated through
   Mackenzie (1981) about the mean profile of the region,
   :math:`\sigma_c(z) = \tfrac12 |c(\bar T+\sigma_T, \bar S+\sigma_S, z) -
   c(\bar T-\sigma_T, \bar S-\sigma_S, z)|`, collapsed by a trapezoidal depth-RMS,
   :math:`\sigma_{\text{target}} = \sqrt{\int \sigma_c^2\,dz / (z_{\max}-z_{\min})}`
   (:func:`sigma_c_profile`, :func:`sigma_target_trapezoid`).
2. **Candidate pool.** Real columns from a space-time window about the truth
   :math:`(t_0, \mathbf x_0)`: :math:`\Delta t` bins of 3 d to :math:`\pm 600` d,
   :math:`\Delta x` bins of 3 km to 60 km on a random bearing, rejected outside the
   region box, the nearest model cell, interpolated onto the truth's native levels,
   pre-filtered by :math:`\operatorname{std}_z(c_k - c_{\text{true}}) \le \alpha
   \sigma_{\text{target}}`, filled to 3000 survivors in at most 50 rounds
   (:func:`draw_candidate_pool`).
3. **Selection.** Integer target counts :math:`\mathbf n^*` of
   :math:`\mathcal N(0, \sigma_{\text{target}}^2)` over 40 bins spanning
   :math:`\pm 4\sigma_{\text{target}}` summing to :math:`K D`; greedy
   :math:`k^* = \arg\min_k \|\mathbf n^{(\text{current})} + \mathbf h_k - \mathbf n^*\|_1`;
   random swap refinement; restarts keeping the lowest :math:`L_1`
   (:func:`select_histogram_matched`).

Where the chapter's text and its code differ, the text is followed where it is
explicit (selection *without* replacement, a swap accepted only if it *reduces* the
error, :math:`\sigma_c` two-sided, in-situ temperature in Mackenzie) and the code
where the text is silent (bins, integer counts by largest remainder, ties broken at
random, 2000 swap proposals, 25 restarts, the space-time offsets, the ``np.std``
pre-filter). ``mode="chapter_code"`` reproduces the chapter's figure runs
(selection with replacement, swaps accepted on :math:`\le`) draw for draw.

Three corrections are available as options, all off by default (the exact chapter
configuration): ``overflow`` (:func:`select_histogram_matched`) adds one open bin on
each side of the histogram, with the Gaussian tail mass as its target, so mismatches
beyond :math:`\pm 4\sigma` count in the L1 error instead of vanishing from it;
``extend_below=False`` (:func:`draw_candidate_pool`) leaves a candidate undefined (NaN)
on the truth's levels below the candidate's own deepest level instead of extending its
bottom value downwards, so those levels are excluded from that candidate's deviations;
``prefilter="rms"`` pre-filters on :math:`\sqrt{\langle (c_k - c_{\text{true}})^2
\rangle_z}` instead of ``np.std``, so a depth-mean offset counts as error.

Two further options make the target and the statistic consistent in depth (4 Nov 2026).
The chapter collapses :math:`\sigma_c(z)` into one depth-integrated
:math:`\sigma_{\text{target}}` but pools the mismatches over the native levels, which
are concentrated in the upper ocean. ``scale`` (:func:`draw_candidate_pool`) applies the
pre-filter to the standardised mismatch :math:`u = (c_k - c_{\text{true}})/\sigma_c(z)`
with the threshold :math:`\alpha` itself; the caller then selects on :math:`u` with
``sigma = 1``, so each level is held to the published error at its own depth.
``polish_iters`` (:func:`select_histogram_matched`) ends the selection with random swaps
that bring the set's mean square towards :math:`\sigma^2` while the histogram
:math:`L_1` error stays within ``1 + polish_tol`` of its minimum: the histogram match
alone does not fix the second moment when a candidate's mismatch is coherent in depth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import erf, sqrt
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# ── target level ─────────────────────────────────────────────────────

#: CMEMS GLO12 quality-assessment RMSD layers (m) and values (Drevillon et al. 2023),
#: as in the chapter's ``fig14_workflow_ssp_rmsd.build_tables``.
GLO12_RMSD_LAYERS: tuple[tuple[float, float], ...] = ((0, 5), (5, 100), (100, 300), (300, 800), (800, 2000), (2000, 5000))
GLO12_RMSD_T = {
    "hindcast": (0.51, 0.79, 0.72, 0.39, 0.18, 0.28),
    "forecast": (0.59, 0.94, 0.86, 0.48, 0.20, 0.28),
}
GLO12_RMSD_S = {
    "hindcast": (0.36, 0.21, 0.12, 0.064, 0.033, 0.009),
    "forecast": (0.39, 0.24, 0.15, 0.077, 0.037, 0.009),
}

#: Chapter defaults (fig16 suite / chapter text).
DT_MAX_DAYS = 600.0
DT_STEP_DAYS = 3.0
DX_MAX_KM = 60.0
DX_STEP_KM = 3.0
ALPHA = 1.5
N_CANDIDATES = 3000
MAX_ROUNDS = 50
N_BINS = 40
HALF_WIDTH_SIGMA = 4.0
SWAP_ITERS = 2000
RESTARTS = 25
#: Kilometres per degree of latitude and (times cos lat) of longitude, as the chapter code.
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.32


def mackenzie(T: NDArray, S: NDArray, z: NDArray) -> NDArray[np.float64]:
    """Mackenzie (1981) nine-term sound speed (m/s); ``T`` is used as given (in-situ expected)."""
    from marlin.ocean.sound_speed import mackenzie_ssp

    return mackenzie_ssp(T, S, z)


def rmsd_steps(depths: NDArray, values, layers=GLO12_RMSD_LAYERS) -> NDArray[np.float64]:
    """RMSD on the given levels as a step function of the layer table.

    Each level takes the value of the layer :math:`[z_0, z_1)` holding it; levels at or
    below the deepest layer bound take the deepest value (``fig14.rmsd_profile_from_layers``).
    """
    z = np.asarray(depths, dtype=np.float64)
    out = np.zeros_like(z)
    for (z0, z1), v in zip(layers, values):
        out[(z >= z0) & (z < z1)] = v
    out[z >= layers[-1][1]] = values[-1]
    return out


def sigma_c_profile(T: NDArray, S: NDArray, z: NDArray, sT: NDArray, sS: NDArray,
                    two_sided: bool = True) -> NDArray[np.float64]:
    r"""Sound-speed RMSD profile :math:`\sigma_c(z)`.

    ``two_sided`` (the chapter text): :math:`\tfrac12 |c(T+\sigma_T, S+\sigma_S) - c(T-\sigma_T, S-\sigma_S)|`.
    Otherwise (the chapter code): :math:`|c(T+\sigma_T, S+\sigma_S) - c(T, S)|`.
    """
    T = np.asarray(T, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    c_plus = mackenzie(T + sT, S + sS, z)
    if two_sided:
        return 0.5 * np.abs(c_plus - mackenzie(T - sT, S - sS, z))
    return np.abs(c_plus - mackenzie(T, S, z))


def sigma_target_trapezoid(z: NDArray, sigma_c: NDArray) -> float:
    r""":math:`\sqrt{\int \sigma_c^2 dz / (z_{\max} - z_{\min})}` over the finite levels (trapezoid rule)."""
    z = np.asarray(z, dtype=np.float64)
    s = np.asarray(sigma_c, dtype=np.float64)
    ok = np.isfinite(z) & np.isfinite(s)
    if ok.sum() < 2:
        return float("nan")
    zz, ss = z[ok], s[ok]
    span = zz[-1] - zz[0]
    if not span > 0:
        return float("nan")
    return float(np.sqrt(np.trapezoid(ss**2, zz) / span))


# ── histogram target ─────────────────────────────────────────────────


def gaussian_cdf(x: NDArray, sigma: float) -> NDArray[np.float64]:
    """Zero-mean normal CDF, evaluated with ``math.erf`` element by element (as the chapter code)."""
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.vectorize(erf)(x / (float(sigma) * sqrt(2.0))))


def histogram_edges(sigma: float, n_bins: int = N_BINS, half: float = HALF_WIDTH_SIGMA) -> NDArray[np.float64]:
    r"""``n_bins + 1`` equal edges over :math:`\pm \max(0.1, \text{half}\,\sigma)` (the chapter's 41 edges = 40 bins)."""
    max_abs = max(0.1, float(half * sigma))
    return np.linspace(-max_abs, max_abs, int(n_bins) + 1)


def target_counts(n_total: int, edges: NDArray, sigma: float) -> NDArray[np.int64]:
    r"""Integer bin counts :math:`\mathbf n^* \in \mathbb Z_{\ge 0}^M` summing to ``n_total``.

    The Gaussian mass of each bin (CDF differences, renormalised over the binned range),
    times ``n_total``, floored, the remainder handed out by largest fractional part
    (``fig15.target_hist_counts``, verbatim).
    """
    probs = gaussian_cdf(edges[1:], sigma) - gaussian_cdf(edges[:-1], sigma)
    probs = np.clip(probs, 0.0, None)
    probs = probs / max(1e-12, float(np.sum(probs)))
    raw = probs * n_total
    counts = np.floor(raw).astype(int)
    remainder = raw - counts
    diff = int(n_total - counts.sum())
    if diff > 0:
        idx = np.argsort(remainder)[::-1]
        counts[idx[:diff]] += 1
    elif diff < 0:
        idx = np.argsort(remainder)
        for j in idx:
            if diff == 0:
                break
            if counts[j] > 0:
                counts[j] -= 1
                diff += 1
    return counts


def candidate_histograms(delta: NDArray, edges: NDArray) -> NDArray[np.int64]:
    """Per-candidate bin counts ``h_k`` of the finite per-depth mismatches; values outside the edges are dropped."""
    delta = np.asarray(delta, dtype=np.float64)
    out = np.zeros((delta.shape[0], edges.size - 1), dtype=int)
    for k in range(delta.shape[0]):
        row = delta[k]
        out[k] = np.histogram(row[np.isfinite(row)], bins=edges)[0]
    return out


def target_counts_overflow(n_total: int, edges: NDArray, sigma: float) -> NDArray[np.int64]:
    r"""Integer counts over the ``M`` bins plus an open bin below and above (``M + 2``), summing to ``n_total``.

    The masses are the Gaussian CDF differences over the bins and the two tails
    :math:`\Phi(e_0)` and :math:`1 - \Phi(e_M)` (no renormalisation: they sum to one),
    rounded by largest remainder as :func:`target_counts`.
    """
    cdf = gaussian_cdf(edges, sigma)
    probs = np.concatenate([[cdf[0]], np.diff(cdf), [1.0 - cdf[-1]]])
    probs = np.clip(probs, 0.0, None)
    probs = probs / max(1e-12, float(np.sum(probs)))
    raw = probs * n_total
    counts = np.floor(raw).astype(int)
    remainder = raw - counts
    diff = int(n_total - counts.sum())
    if diff > 0:
        idx = np.argsort(remainder)[::-1]
        counts[idx[:diff]] += 1
    return counts


def candidate_histograms_overflow(delta: NDArray, edges: NDArray) -> NDArray[np.int64]:
    """As :func:`candidate_histograms` with the values below ``edges[0]`` and above ``edges[-1]`` in two extra bins."""
    delta = np.asarray(delta, dtype=np.float64)
    out = np.zeros((delta.shape[0], edges.size + 1), dtype=int)
    for k in range(delta.shape[0]):
        row = delta[k]
        row = row[np.isfinite(row)]
        out[k, 1:-1] = np.histogram(row, bins=edges)[0]
        out[k, 0] = int(np.sum(row < edges[0]))
        out[k, -1] = int(np.sum(row > edges[-1]))
    return out


# ── selection ────────────────────────────────────────────────────────


@dataclass
class HistogramSelection:
    """Result of :func:`select_histogram_matched`."""

    #: Indices into the candidate rows, length K (repeats possible with replacement).
    indices: NDArray[np.intp]
    #: L1 distance between the selected set's pooled histogram and the target.
    l1: int
    #: Target counts and the selected set's counts per bin.
    target: NDArray[np.int64]
    counts: NDArray[np.int64]
    edges: NDArray[np.float64]
    replacement: bool
    accept: str
    #: True when fewer than K candidates were offered without replacement, so the
    #: selection fell back to drawing with replacement.
    replacement_fallback: bool
    #: L1 after each restart, and the number of accepted swaps of the kept restart.
    l1_per_restart: list[int] = field(default_factory=list)
    swaps_accepted: int = 0
    #: True when the histogram had the two open overflow bins (``target`` and ``counts``
    #: then have M + 2 entries, the first and last being the tails).
    overflow: bool = False
    #: The second-moment polish: L1 before it (None if not run), accepted swaps, and the
    #: selected set's mean square of the finite mismatches after it.
    l1_before_polish: int | None = None
    polish_swaps: int = 0
    second_moment: float = float("nan")


def _l1(hist_sum: NDArray, target: NDArray) -> int:
    return int(np.sum(np.abs(hist_sum - target)))


def select_histogram_matched(
    delta: NDArray,
    sigma: float,
    K: int = 200,
    n_bins: int = N_BINS,
    half: float = HALF_WIDTH_SIGMA,
    replacement: bool = False,
    swap_iters: int = SWAP_ITERS,
    restarts: int = RESTARTS,
    accept: str = "strict",
    rng: np.random.Generator | int | None = None,
    mode: str | None = None,
    n_depths: int | None = None,
    trace: list | None = None,
    overflow: bool = False,
    polish_iters: int = 0,
    polish_tol: float = 0.5,
) -> HistogramSelection:
    r"""Select K candidates whose pooled mismatches match :math:`\mathcal N(0, \sigma^2)`.

    Parameters
    ----------
    delta
        ``(N, D)`` per-depth mismatches :math:`c_k(z_j) - c_{\text{true}}(z_j)` of the
        candidate pool on the truth's levels (non-finite entries are not binned).
    sigma
        :math:`\sigma_{\text{target}}` (m/s).
    K
        Number of profiles to select.
    n_bins, half
        ``n_bins`` equal bins over :math:`\pm\,\text{half}\,\sigma` (floor 0.1 m/s).
    replacement
        False (the text, a subset): a candidate is picked at most once and a swap
        brings in an unselected candidate. True (the chapter's figure runs).
    swap_iters, restarts
        Random swap proposals per restart (a proposal that repeats the slot's
        candidate, or brings in a selected one without replacement, is skipped but
        counted), and restarts; the restart with the lowest :math:`L_1` is kept.
    accept
        ``"strict"`` accepts a swap only if it reduces the :math:`L_1` error (the
        text); ``"le"`` also accepts sideways moves (the chapter code).
    rng
        Generator (or seed). Ties in the greedy step are broken with it.
    mode
        ``"chapter_code"`` forces ``replacement=True`` and ``accept="le"``: the
        chapter's ``fig15.sample_exact_hist_match(allow_replacement=True)``, draw for
        draw for the same generator.
    n_depths
        D in the target total :math:`K D` (default ``delta.shape[1]``).
    trace
        If a list, one entry per restart is appended: ``(L1 after the greedy pass,
        [L1 after each accepted swap])`` (diagnostics and tests).
    overflow
        Option (default off, the chapter): add an open bin below ``-half sigma`` and one
        above ``+half sigma`` whose targets are the Gaussian tail masses, so selected
        mismatches outside the binned range enter the L1 error.
    polish_iters, polish_tol
        Option (default off, the chapter): after the restarts, up to ``polish_iters``
        random swaps of the kept set, each accepted only if it brings the mean square of
        the set's finite mismatches closer to :math:`\sigma^2` and leaves the histogram
        :math:`L_1` error at most ``(1 + polish_tol)`` times the kept restart's; it stops
        once the mean square is within 0.1 % of :math:`\sigma^2`.

    Notes
    -----
    Without replacement and fewer than K candidates, the selection draws with
    replacement instead and sets ``replacement_fallback``.
    """
    if mode == "chapter_code":
        replacement, accept = True, "le"
    elif mode not in (None, "spec"):
        raise ValueError(f"mode must be None, 'spec' or 'chapter_code', got {mode!r}")
    if accept not in ("strict", "le"):
        raise ValueError(f"accept must be 'strict' or 'le', got {accept!r}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    if K < 1:
        raise ValueError("K must be >= 1")
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2 or delta.shape[0] == 0:
        raise ValueError("delta must be a non-empty (N, D) array")
    D = int(delta.shape[1] if n_depths is None else n_depths)

    fallback = False
    if not replacement and delta.shape[0] < K:
        replacement, fallback = True, True

    edges = histogram_edges(sigma, n_bins, half)
    if overflow:
        target = target_counts_overflow(K * D, edges, sigma)
        hists = candidate_histograms_overflow(delta, edges)
    else:
        target = target_counts(K * D, edges, sigma)
        hists = candidate_histograms(delta, edges)
    n_cand = hists.shape[0]
    strict = accept == "strict"

    best_sel: NDArray[np.intp] | None = None
    best_err = np.inf
    best_swaps = 0
    l1_runs: list[int] = []
    for _ in range(max(1, restarts)):
        selected: list[int] = []
        available = np.ones(n_cand, dtype=bool)
        current = np.zeros_like(target)
        for _ in range(K):
            dist = np.sum(np.abs((current[None, :] + hists) - target[None, :]), axis=1).astype(float)
            if not replacement:
                dist[~available] = np.inf
            best = np.where(dist == np.nanmin(dist))[0]
            if best.size == 0:
                break
            pick = int(rng.choice(best))
            current = current + hists[pick]
            selected.append(pick)
            if not replacement:
                available[pick] = False
        sel = np.array(selected, dtype=int)

        swaps = 0
        err_cur = _l1(current, target)
        accepted_l1: list[int] = []
        if trace is not None:
            trace.append((err_cur, accepted_l1))
        for _ in range(max(1, swap_iters)):
            if np.all(current == target):
                break
            if sel.size == 0:
                break
            i = int(rng.integers(0, sel.size))
            cand = int(rng.integers(0, n_cand))
            if cand == sel[i]:
                continue
            if (not replacement) and (not available[cand]):
                continue
            trial = current - hists[sel[i]] + hists[cand]
            err_trial = _l1(trial, target)
            if (err_trial < err_cur) if strict else (err_trial <= err_cur):
                if not replacement:
                    available[sel[i]] = True
                    available[cand] = False
                current = trial
                err_cur = err_trial
                sel[i] = cand
                swaps += 1
                accepted_l1.append(err_cur)

        err = _l1(current, target)
        l1_runs.append(err)
        if err < best_err:
            best_err = err
            best_sel = sel.copy()
            best_swaps = swaps
        if best_err == 0:
            break

    assert best_sel is not None
    ok = np.isfinite(delta)
    sq_sum = np.where(ok, delta, 0.0) ** 2
    sq_sum, n_fin = sq_sum.sum(axis=1), ok.sum(axis=1)
    l1_before, polish_swaps = None, 0
    if polish_iters > 0:
        l1_before = int(best_err)
        sel = best_sel.copy()
        current = hists[sel].sum(axis=0)
        in_set = np.zeros(n_cand, dtype=bool)
        in_set[sel] = True
        limit = best_err * (1.0 + float(polish_tol))
        m2_target = float(sigma) ** 2
        s2, n = float(sq_sum[sel].sum()), int(n_fin[sel].sum())
        dev = abs(s2 / max(n, 1) - m2_target)
        for _ in range(int(polish_iters)):
            if dev <= 1e-3 * m2_target:
                break
            i = int(rng.integers(0, sel.size))
            cand = int(rng.integers(0, n_cand))
            if cand == sel[i] or ((not replacement) and in_set[cand]):
                continue
            s2_t = s2 - sq_sum[sel[i]] + sq_sum[cand]
            n_t = n - n_fin[sel[i]] + n_fin[cand]
            dev_t = abs(s2_t / max(n_t, 1) - m2_target)
            if dev_t >= dev:
                continue
            trial = current - hists[sel[i]] + hists[cand]
            err_trial = _l1(trial, target)
            if err_trial > limit:
                continue
            if not replacement:
                in_set[sel[i]] = False
                in_set[cand] = True
            sel[i] = cand
            current, s2, n, dev = trial, s2_t, n_t, dev_t
            polish_swaps += 1
        best_sel, best_err = sel, _l1(current, target)
    counts = hists[best_sel].sum(axis=0)
    return HistogramSelection(
        indices=best_sel.astype(np.intp), l1=int(best_err), target=target, counts=counts, edges=edges,
        replacement=bool(replacement), accept=accept, replacement_fallback=fallback,
        l1_per_restart=l1_runs, swaps_accepted=int(best_swaps), overflow=bool(overflow),
        l1_before_polish=l1_before, polish_swaps=int(polish_swaps),
        second_moment=float(sq_sum[best_sel].sum() / max(int(n_fin[best_sel].sum()), 1)),
    )


def pooled_stats(delta_rows: NDArray) -> dict:
    """Pooled mean and (population) std of the finite mismatches of a set, plus per-profile std."""
    d = np.asarray(delta_rows, dtype=np.float64)
    flat = d[np.isfinite(d)]
    per = np.array([np.std(r[np.isfinite(r)]) for r in d]) if d.size else np.empty(0)
    return {
        "pooled_mean": float(np.mean(flat)) if flat.size else float("nan"),
        "pooled_std": float(np.std(flat)) if flat.size else float("nan"),
        "pooled_rms": float(np.sqrt(np.mean(flat**2))) if flat.size else float("nan"),
        "n_values": int(flat.size),
        "per_profile_std": per,
    }


# ── space-time record and candidate pool ─────────────────────────────


@dataclass
class SpaceTimeRecord:
    """Daily 00:00 sound speed over a region box (``build_ch6_spacetime.py`` output)."""

    times: NDArray  # datetime64[D]
    lat: NDArray[np.float64]
    lon: NDArray[np.float64]
    depth: NDArray[np.float64]
    c: NDArray[np.float32]  # (t, lat, lon, z), NaN below the seabed
    n_valid: NDArray[np.int16]  # (lat, lon)
    box: tuple[float, float, float, float]  # lat_min, lat_max, lon_min, lon_max
    centre: tuple[float, float]
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "SpaceTimeRecord":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
        return cls(
            times=np.asarray(d["times"]).astype("datetime64[D]"),
            lat=np.asarray(d["lat"], dtype=np.float64), lon=np.asarray(d["lon"], dtype=np.float64),
            depth=np.asarray(d["depth"], dtype=np.float64), c=np.asarray(d["c"]),
            n_valid=np.asarray(d["n_valid_levels"]), box=tuple(float(v) for v in d["box"]),
            centre=tuple(float(v) for v in d["centre"]), meta=meta,
        )

    def time_index(self, date) -> int | None:
        """Index of a date in the record, or None."""
        t = np.datetime64(date, "D")
        i = int(np.searchsorted(self.times, t))
        return i if i < self.times.size and self.times[i] == t else None

    def nearest_cell(self, lat: float, lon: float) -> tuple[int, int]:
        """Nearest model cell (nearest latitude row and longitude column, as xarray ``method='nearest'``)."""
        return int(np.argmin(np.abs(self.lat - lat))), int(np.argmin(np.abs(self.lon - lon)))

    def nearest_wet_cell(self, lat: float, lon: float, min_levels: int = 2) -> tuple[int, int]:
        """The nearest cell with at least ``min_levels`` valid levels (km distance, lon scaled by cos lat)."""
        iy, ix = self.nearest_cell(lat, lon)
        if self.n_valid[iy, ix] >= min_levels:
            return iy, ix
        LAT, LON = np.meshgrid(self.lat, self.lon, indexing="ij")
        d2 = ((LAT - lat) * KM_PER_DEG_LAT) ** 2 + ((LON - lon) * KM_PER_DEG_LON_EQ * np.cos(np.radians(lat))) ** 2
        d2[self.n_valid < min_levels] = np.inf
        k = int(np.argmin(d2))
        if not np.isfinite(d2.flat[k]):
            raise ValueError("no wet cell in the record")
        return int(k // self.lon.size), int(k % self.lon.size)

    def column(self, t: int, iy: int, ix: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(sound speed, depth) on the finite native levels of one column."""
        col = np.asarray(self.c[t, iy, ix], dtype=np.float64)
        ok = np.isfinite(col)
        return col[ok], self.depth[ok]


@dataclass
class CandidatePool:
    """Candidates of one truth after the pre-filter (``draw_candidate_pool``)."""

    keys: NDArray[np.int64]  # (N, 3): time index, lat index, lon index
    dt_days: NDArray[np.float64]
    dx_km: NDArray[np.float64]
    profiles: NDArray[np.float64]  # (N, D) on the truth's native levels
    n_raw: int  # distinct valid columns evaluated by the pre-filter
    n_filtered: int  # survivors (= N)
    rounds: int
    n_valid_bins: int
    counters: dict


def offset_bins(dt_max: float = DT_MAX_DAYS, dt_step: float = DT_STEP_DAYS,
                dx_max: float = DX_MAX_KM, dx_step: float = DX_STEP_KM) -> tuple[NDArray, NDArray]:
    """The chapter's (dt, dx) bin values: ``arange(-dt_max, dt_max + 1e-6, dt_step)``, ``arange(0, dx_max + 1e-6, dx_step)``."""
    return np.arange(-dt_max, dt_max + 1e-6, dt_step), np.arange(0.0, dx_max + 1e-6, dx_step)


def draw_candidate_pool(
    record: SpaceTimeRecord,
    t0: int,
    cell: tuple[int, int],
    truth_profile: NDArray,
    truth_depths: NDArray,
    sigma_target: float,
    rng: np.random.Generator,
    *,
    t_min: int,
    t_max: int,
    alpha: float = ALPHA,
    n_candidates: int = N_CANDIDATES,
    max_rounds: int = MAX_ROUNDS,
    dt_max: float = DT_MAX_DAYS,
    dt_step: float = DT_STEP_DAYS,
    dx_max: float = DX_MAX_KM,
    dx_step: float = DX_STEP_KM,
    extend_below: bool = True,
    prefilter: str = "std",
    scale: NDArray | None = None,
) -> CandidatePool:
    r"""The chapter's candidate pool for the truth at record time ``t0`` and cell ``cell``.

    The valid offset bins are every :math:`(\Delta t, \Delta x)` of :func:`offset_bins`
    whose date :math:`t_0 + \Delta t` lies in ``[t_min, t_max]`` (the truth's own block,
    record indices, inclusive). Each round draws
    :math:`\max(n_{\text{remaining}}, \min(200, n_{\text{candidates}}/2))` bins uniformly
    with replacement, a bearing uniform on :math:`[0, 2\pi)` for each, moves
    :math:`\Delta x` from the truth cell (110.574 km per degree of latitude,
    111.32 cos(lat) per degree of longitude), rejects positions outside the record's
    box, takes the nearest model cell, rejects land cells, the truth's own column and
    columns already drawn for this truth, interpolates the column onto the truth's
    native levels (``np.interp``, the chapter's edge extension below a shallower
    column) and keeps it if :math:`\operatorname{std}_z(c_k - c_{\text{true}}) \le
    \alpha\sigma_{\text{target}}`. Rounds continue until at least ``n_candidates``
    candidates survive or ``max_rounds`` rounds are spent (the last round's survivors
    are all kept, as the chapter code).

    Options (defaults = the chapter): ``extend_below=False`` sets the candidate to NaN
    on the truth's levels deeper than the candidate's own deepest level (no extension;
    those levels drop out of its deviations; a candidate overlapping fewer than two
    truth levels is rejected); ``prefilter="rms"`` keeps a candidate if
    :math:`\sqrt{\langle (c_k - c_{\text{true}})^2 \rangle_z} \le \alpha\sigma_{\text{target}}`
    (offset included) instead of the chapter's ``np.std`` (offset removed).
    ``scale`` (the published :math:`\sigma_c` on the truth's levels) applies the pre-filter
    statistic to :math:`(c_k - c_{\text{true}})/\sigma_c(z)` with the threshold ``alpha``
    itself instead of :math:`\alpha\sigma_{\text{target}}`; the stored profiles are unchanged.
    """
    if prefilter not in ("std", "rms"):
        raise ValueError(f"prefilter must be 'std' or 'rms', got {prefilter!r}")
    truth = np.asarray(truth_profile, dtype=np.float64)
    zt = np.asarray(truth_depths, dtype=np.float64)
    if scale is not None:
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != zt.shape or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("scale must be finite, positive and one value per truth level")
    iy0, ix0 = cell
    lat0, lon0 = float(record.lat[iy0]), float(record.lon[ix0])
    lat_min, lat_max, lon_min, lon_max = record.box
    lon_km = KM_PER_DEG_LON_EQ * np.cos(np.radians(lat0))

    dt_bins, dx_bins = offset_bins(dt_max, dt_step, dx_max, dx_step)
    # Daily record: the candidate date is t0's date plus dt, looked up by date so that a
    # missing record day removes its bin rather than shifting the others.
    dates0 = record.times[t0] + np.round(dt_bins).astype(int).astype("timedelta64[D]")
    idx = np.searchsorted(record.times, dates0)
    idx_c = np.clip(idx, 0, record.times.size - 1)
    present = (idx < record.times.size) & (record.times[idx_c] == dates0)
    t_index = np.where(present, idx_c, -1)
    ok_t = present & (t_index >= t_min) & (t_index <= t_max)
    dt_ok = dt_bins[ok_t]
    tix_ok = t_index[ok_t]
    n_valid_bins = int(dt_ok.size * dx_bins.size)
    if n_valid_bins == 0:
        raise ValueError("no valid (dt, dx) bin inside the block")

    thr = float(alpha) * (1.0 if scale is not None else float(sigma_target))
    seen: set[tuple[int, int, int]] = {(int(t0), int(iy0), int(ix0))}
    keys, dts, dxs, profs = [], [], [], []
    counters = {"draws": 0, "outside_box": 0, "land": 0, "self": 0, "duplicate": 0, "filtered_out": 0, "no_overlap": 0}
    n_raw = 0
    rounds = 0
    while len(profs) < n_candidates and rounds < max_rounds:
        remaining = n_candidates - len(profs)
        n_draw = max(remaining, min(200, n_candidates // 2))
        pick = rng.integers(0, n_valid_bins, size=n_draw)
        bearing = rng.uniform(0.0, 2.0 * np.pi, size=n_draw)
        i_dt, i_dx = pick // dx_bins.size, pick % dx_bins.size
        dx = dx_bins[i_dx]
        lat = lat0 + dx * np.sin(bearing) / KM_PER_DEG_LAT
        lon = lon0 + dx * np.cos(bearing) / lon_km
        counters["draws"] += int(n_draw)
        inside = (lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max)
        counters["outside_box"] += int((~inside).sum())
        for k in np.flatnonzero(inside):
            iy, ix = record.nearest_cell(float(lat[k]), float(lon[k]))
            t = int(tix_ok[i_dt[k]])
            if record.n_valid[iy, ix] < 1:
                counters["land"] += 1
                continue
            key = (t, iy, ix)
            if key == (int(t0), int(iy0), int(ix0)):
                counters["self"] += 1
                continue
            if key in seen:
                counters["duplicate"] += 1
                continue
            seen.add(key)
            col, zc = record.column(t, iy, ix)
            if col.size < 1:
                counters["land"] += 1
                continue
            prof = np.interp(zt, zc, col)
            diff = prof - truth if scale is None else (prof - truth) / scale
            if extend_below:
                d = diff
            else:
                prof[zt > zc[-1] + 1e-6] = np.nan
                if int(np.isfinite(prof).sum()) < 2:
                    counters["no_overlap"] += 1
                    continue
                d = diff[np.isfinite(prof)]
            n_raw += 1
            stat = np.std(d) if prefilter == "std" else np.sqrt(np.mean(d * d))
            if stat > thr:
                counters["filtered_out"] += 1
                continue
            keys.append(key)
            dts.append(float(dt_ok[i_dt[k]]))
            dxs.append(float(dx[k]))
            profs.append(prof)
        rounds += 1
    N = len(profs)
    return CandidatePool(
        keys=np.array(keys, dtype=np.int64).reshape(N, 3),
        dt_days=np.array(dts, dtype=np.float64), dx_km=np.array(dxs, dtype=np.float64),
        profiles=np.array(profs, dtype=np.float64).reshape(N, zt.size),
        n_raw=int(n_raw), n_filtered=int(N), rounds=int(rounds), n_valid_bins=n_valid_bins, counters=counters,
    )


# ── selected sets for the environment ────────────────────────────────


class Ch6SelectedSet:
    """Per-truth selected sets of one site and block (``build_ch6_selected.py`` output).

    Holds the truth columns (native levels and the simulator grid), the unique
    candidate columns on the truths' native levels and ``sel[n_truth, K]``. A
    candidate is put on the simulator grid on demand by ``np.interp`` from the
    native levels (edge extension below the native column, the rule of the
    Paper C pools), so the file and the environment hold the candidates once.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        d = np.load(self.path, allow_pickle=False)
        self.depth_native = np.asarray(d["depth_native"], dtype=np.float64)
        self.depth_sim = np.asarray(d["depth_sim"], dtype=np.float64)
        self.truth_native = np.asarray(d["truth_native"], dtype=np.float64)
        self.truth_sim = np.asarray(d["truth_sim"], dtype=np.float64)
        self.truth_dates = np.asarray(d["truth_dates"]).astype(str)
        self.cand_native = np.asarray(d["cand_native"], dtype=np.float32)
        self.cand_dates = np.asarray(d["cand_dates"]).astype(str)
        self.cand_latlon = np.asarray(d["cand_latlon"], dtype=np.float64)
        self.sel = np.asarray(d["sel"], dtype=np.int64)
        self.fallback = np.asarray(d["replacement_fallback"], dtype=bool)
        self.attrs = json.loads(str(d["attrs_json"]))
        self.sigma_target = float(self.attrs["sigma_target"])
        n_truth, K = self.sel.shape
        if self.truth_sim.shape != (n_truth, self.depth_sim.size) or self.truth_native.shape != (n_truth, self.depth_native.size):
            raise ValueError(f"{self.path}: truth arrays do not match sel {self.sel.shape}")
        if self.cand_native.shape[1] != self.depth_native.size or self.sel.min() < 0 or self.sel.max() >= self.cand_native.shape[0]:
            raise ValueError(f"{self.path}: candidate arrays do not match sel")

    @property
    def n_truth(self) -> int:
        return int(self.sel.shape[0])

    @property
    def K(self) -> int:
        return int(self.sel.shape[1])

    def candidate_native(self, j: int) -> NDArray[np.float64]:
        return self.cand_native[int(j)].astype(np.float64)

    def candidate_sim(self, j: int) -> NDArray[np.float64]:
        """Candidate ``j`` on the simulator grid (np.interp from its defined native levels).

        A candidate built without extension (``extend_below=False``) is NaN below its own
        deepest level; the simulator grid is then filled from its defined levels only, so
        the observed column ends at the candidate's own last value (the rule of the pools).
        """
        c = self.candidate_native(j)
        ok = np.isfinite(c)
        if ok.all():
            return np.interp(self.depth_sim, self.depth_native, c)
        return np.interp(self.depth_sim, self.depth_native[ok], c[ok])

    def lag_days(self, i: int, j: int) -> float:
        """Truth date minus candidate date (days); positive when the candidate is older."""
        return float((np.datetime64(self.truth_dates[int(i)]) - np.datetime64(self.cand_dates[int(j)])).astype("timedelta64[D]").astype(float))
