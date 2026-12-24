"""The statistics behind the reported numbers.

Success rates carry Wilson intervals; quantities aggregated over training
seeds use the interquartile mean (Agarwal et al., 2021) with a percentile
bootstrap over seeds. Every bootstrap is seeded, so repeated runs print the
same intervals.
"""

from __future__ import annotations

import math

import numpy as np

B_BOOT = 10_000  # bootstrap resamples for the scalar statistics of the comparison tables


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval (95 % by default) for ``k`` successes in ``n`` trials."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def iqm(a: np.ndarray) -> float:
    """Interquartile mean: the mean of the middle half of the sorted values."""
    s = np.sort(np.asarray(a, dtype=float))
    lo, hi = int(np.floor(0.25 * len(s))), int(np.ceil(0.75 * len(s)))
    return float(s[lo:hi].mean())


def bootstrap_ci(values: np.ndarray, stat, b: int = B_BOOT, seed: int = 0) -> tuple[float, float]:
    """Percentile-bootstrap 95 % interval of ``stat`` over ``values``."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(b)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def success_bootstrap(success: np.ndarray, b: int = B_BOOT, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval of a success fraction over test episodes.

    ``success`` is (n_episodes,) for a strategy run once per episode, or
    (n_policies, n_episodes) for policies trained from several seeds; the
    latter resamples policies and episodes together, so the interval covers
    both the finite test set and the spread between training runs. Every
    strategy's interval then measures the same thing: the uncertainty in its
    success on this task.
    """
    m = np.atleast_2d(np.asarray(success, dtype=float))
    k, n = m.shape
    rng = np.random.default_rng(seed)
    boots = np.empty(b)
    for i in range(b):
        rows = rng.integers(0, k, k)
        cols = rng.integers(0, n, n)
        boots[i] = m[np.ix_(rows, cols)].mean()
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def smooth(arr, window: int = 15) -> np.ndarray:
    """Moving average whose window shrinks at the ends.

    ``np.convolve(..., mode="same")`` pads with zeros, which drags both ends of
    a curve towards zero; here the edge samples average only the values that
    exist.
    """
    if len(arr) < window:
        return arr.copy().astype(float)
    arr = np.asarray(arr, dtype=float)
    out = np.empty_like(arr)
    half = window // 2
    n = len(arr)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = arr[lo:hi].mean()
    return out


def nan_iqm(a: np.ndarray) -> np.ndarray:
    """Interquartile mean over axis 0 using, at each column, only the rows that have data there."""
    out = np.full(a.shape[1], np.nan)
    for j in range(a.shape[1]):
        v = np.sort(a[:, j][~np.isnan(a[:, j])])
        n = len(v)
        if n == 0:
            continue
        lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
        out[j] = v[lo:hi].mean() if hi > lo else v.mean()
    return out


def nan_bootstrap_ci(
    a: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile-bootstrap 95 % band of :func:`nan_iqm`, resampling the rows (seeds)."""
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, a.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, a.shape[0], a.shape[0])
        boots[b] = nan_iqm(a[idx])
    return np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)
