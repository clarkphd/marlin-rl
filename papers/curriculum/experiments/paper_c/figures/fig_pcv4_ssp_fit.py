"""How the SSP estimate error is fitted to the published forecast uncertainty (thesis chapter 6) at the nine Paper C sites.

For each site's training pool (the 179 dated CMEMS GLO12 states of ``<site>_train_tb.npz``, 2022-06-03 to 2025-04-11)
every state is taken once as the truth, and the estimate-minus-truth deviation Delta c = c_est - c_true is pooled over
all (truth, estimate, level) triples of the wet column, the levels ``marlin.ocean.mismatch.varying_levels`` keeps (it
drops the ``np.interp`` edge padding below the valid CMEMS column). Each truth carries the same total weight; within a
truth the weight is the probability with which the estimate model draws each estimate, so the pooled statistics are
those of an episode stream with a uniformly drawn truth. Three estimate models, with the same truths:

* ``selected``: the chapter-6 selection exactly as ``MismatchOcean(observed_profile="selected")`` runs it. The ocean is
  built from ``sites.ocean_block(site, 1.0, observed="selected")`` and ``MismatchOcean._selected_set(i)`` is called for
  every truth i (pre-filter: pooled RMS over the varying levels <= alpha sigma_target, alpha = 2; then
  ``SSPMismatchSampler.greedy_histogram_selection`` picks K = 20 states, 40 bins over +-4 sigma_target). The episode
  draw is uniform over the selected set (``rng.integers(0, selected.size)``), so the K states are weighted equally:
  the exact expectation, no sampling.
* ``latency``: the ``lagged`` mode with the window of the reported training runs (lag 1-90 d, uniform, nearest record
  state; at the start of the record the nearest later state). The ocean's own ``_draw_conditioning_profile`` is called
  N_LAG_DRAWS times per truth with a seeded generator, and the estimate is weighted by its draw frequency.
* ``random``: any other state of the record, uniformly (the n - 1 other states, weighted equally; exact).

Also computed, not plotted: ``prefilter_only`` (uniform over the states that pass the pre-filter, no histogram match),
to separate what the pre-filter and the greedy match each contribute.

Outputs (style.OUT): pcv4_ssp_fit.pdf / .png and pcv4_ssp_fit_numbers.json. Run from the repository root with the
marlin3 venv python (not -I). Light numpy; no propagation, no environment stepping.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
from style import CLASS_COLORS, CLASS_LABEL, COLORS, INK, MUTED, OUT, TEXT_WIDTH_IN, apply_style, save, save_panels

from marlin.config.loader import load_config
from marlin.ocean import create_ocean
from marlin.ocean.mismatch import SELECTED_RMS_BAND, varying_levels

NAME = "pcv4_ssp_fit"
#: Base seed of the lagged (latency) draws; site k (0-8 in ROWS order) uses np.random.default_rng([SEED, k]).
SEED = 20261103
N_LAG_DRAWS = 2000
LAG_DAYS = (1.0, 90.0)
#: L1 grid: the selection's own grid, 40 bins of 0.2 sigma_target over +-4 sigma_target, plus one overflow bin.
L1_BINS, L1_HALF = 40, 4.0
#: Plotted x range, in units of sigma_target (per panel), and the plotted bin width in the same units.
X_HALF, PLOT_BIN = 4.0, 0.2
ROWS = [
    ("deep", [("atl3", "ATL3"), ("ne_pacific", "North-east Pacific"), ("indian_ocean", "Central Indian Ocean")]),
    ("shelf", [("celtic_sea", "Celtic Sea"), ("grand_banks", "Grand Banks"), ("nw_australia", "North-west Australia")]),
    ("shallow", [("north_sea", "Southern North Sea"), ("yellow_sea", "Yellow Sea"), ("persian_gulf", "Persian Gulf")]),
]
#: Tick labels of (d): the full site names, the four long ones over two lines (5 Nov 2026: no abbreviated names).
SHORT = {"atl3": "ATL3", "ne_pacific": "North-east\nPacific", "indian_ocean": "Central\nIndian Ocean", "celtic_sea": "Celtic Sea",
         "grand_banks": "Grand Banks", "nw_australia": "North-west\nAustralia", "north_sea": "Southern\nNorth Sea",
         "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}
MODELS = ("selected", "latency", "random", "prefilter_only")


def _ocean(site: str, observed: str):
    blk = sites.ocean_block(site, 1.0, observed=observed, lag_days_max=LAG_DAYS[1] if observed == "lagged" else None,
                            lag_days_min=LAG_DAYS[0])
    return create_ocean(load_config({}, overrides={"ocean": blk}).ocean)


def gaussian_mass(edges: np.ndarray, sigma: float) -> np.ndarray:
    cdf = np.array([0.5 * (1.0 + math.erf(e / (sigma * math.sqrt(2.0)))) for e in edges])
    return np.diff(cdf)


class Pooled:
    """Weighted pooled statistics of Delta c, accumulated one truth at a time (no pair stack in memory)."""

    def __init__(self, sigma: float, n_levels: int):
        self.sigma, self.D = sigma, n_levels
        self.m = np.zeros(5)  # sum of w, w x, w x^2, w x^3, w x^4 (w per value)
        self.l1_edges = np.linspace(-L1_HALF * sigma, L1_HALF * sigma, L1_BINS + 1)
        self.l1_hist = np.zeros(L1_BINS)
        self.plot_edges = np.arange(-X_HALF, X_HALF + 1e-9, PLOT_BIN) * sigma
        self.plot_hist = np.zeros(self.plot_edges.size - 1)
        self.pair_rms: list[np.ndarray] = []
        self.pair_std: list[np.ndarray] = []
        self.pair_w: list[np.ndarray] = []
        self.max_abs = 0.0

    def add(self, dev: np.ndarray, w_pair: np.ndarray) -> None:
        """dev: (m, D) deviations of m estimates from one truth; w_pair: (m,) their weights (summing to 1/n_truths)."""
        wv = np.repeat(w_pair / self.D, self.D)
        x = dev.ravel()
        self.m += [wv.sum(), (wv * x).sum(), (wv * x**2).sum(), (wv * x**3).sum(), (wv * x**4).sum()]
        self.l1_hist += np.histogram(x, bins=self.l1_edges, weights=wv)[0]
        self.plot_hist += np.histogram(x, bins=self.plot_edges, weights=wv)[0]
        self.pair_rms.append(np.sqrt((dev**2).mean(axis=1)))
        self.pair_std.append(dev.std(axis=1))
        self.pair_w.append(w_pair)
        self.max_abs = max(self.max_abs, float(np.abs(x).max()))

    @staticmethod
    def _wquantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
        o = np.argsort(v)
        c = np.cumsum(w[o]) / w.sum()
        return float(v[o][np.searchsorted(c, q)])

    def stats(self) -> dict:
        W, s1, s2, s3, s4 = self.m
        mu = s1 / W
        e2, e3, e4 = s2 / W, s3 / W, s4 / W
        var = e2 - mu**2
        m4 = e4 - 4 * mu * e3 + 6 * mu**2 * e2 - 3 * mu**4
        std = math.sqrt(var)
        p_in = self.l1_hist / W
        p_over = max(0.0, 1.0 - p_in.sum())
        g_in = gaussian_mass(self.l1_edges, self.sigma)
        g_over = 1.0 - g_in.sum()
        l1 = float(np.abs(p_in - g_in).sum() + abs(p_over - g_over))
        rms, sd, w = (np.concatenate(a) for a in (self.pair_rms, self.pair_std, self.pair_w))
        plot_in = float(self.plot_hist.sum() / W)
        return {
            "pooled_mean_m_s": float(mu), "pooled_std_m_s": std, "pooled_rms_m_s": math.sqrt(e2),
            "std_over_sigma_target": std / self.sigma, "rms_over_sigma_target": math.sqrt(e2) / self.sigma,
            "l1_to_target": l1, "mass_outside_4sigma": p_over, "target_mass_outside_4sigma": g_over,
            "excess_kurtosis": float(m4 / var**2 - 3.0),
            "median_per_profile_rms_m_s": self._wquantile(rms, w, 0.5),
            "per_profile_rms_p05_p95_m_s": [self._wquantile(rms, w, 0.05), self._wquantile(rms, w, 0.95)],
            "median_per_profile_std_m_s": self._wquantile(sd, w, 0.5),
            "fraction_outside_plotted_x": 1.0 - plot_in, "max_abs_dc_m_s": self.max_abs, "total_weight": float(W),
        }

    def density(self) -> np.ndarray:
        """Probability density (per m/s) on plot_edges, normalised by the whole pooled mass (clipped mass included)."""
        return self.plot_hist / self.m[0] / np.diff(self.plot_edges)


def compute_site(site: str, k: int) -> dict:
    sel_ocean = _ocean(site, "selected")
    lag_ocean = _ocean(site, "lagged")
    P = np.asarray(sel_ocean.sampler.profiles, dtype=np.float64)
    assert np.array_equal(P, np.asarray(lag_ocean.sampler.profiles))
    wet = np.asarray(sel_ocean._varying_levels, dtype=bool)
    assert np.array_equal(wet, varying_levels(P))
    sigma = float(sel_ocean._sigma_target)
    alpha, K = sel_ocean._selection_alpha, sel_ocean._selection_k
    z = np.asarray(sel_ocean.sampler.depths, dtype=float)
    dates = lag_ocean.sampler.dates
    n, D = P.shape[0], int(wet.sum())
    X = P[:, wet]
    acc = {m: Pooled(sigma, D) for m in MODELS}
    lag_ocean._rng = np.random.default_rng([SEED, k])
    sel_rms, n_cand, n_sel, fallbacks = [], [], [], 0
    ages, n_later, n_median = [], 0, 0
    for i in range(n):
        # selected: the code's per-truth set, each state equally likely
        sel, nc, fb, srms = sel_ocean._selected_set(i)
        sel_rms.append(srms), n_cand.append(nc), n_sel.append(sel.size)
        fallbacks += int(fb)
        acc["selected"].add(X[sel] - X[i], np.full(sel.size, 1.0 / (n * sel.size)))
        # pre-filter only: every state passing the code's RMS pre-filter, equally likely
        others = np.delete(np.arange(n), i)
        dev_o = X[others] - X[i]
        keep = np.sqrt((dev_o**2).mean(axis=1)) <= alpha * sigma
        if keep.sum() >= 1:
            acc["prefilter_only"].add(dev_o[keep], np.full(int(keep.sum()), 1.0 / (n * keep.sum())))
        # random: every other state, equally likely
        acc["random"].add(dev_o, np.full(n - 1, 1.0 / (n * (n - 1))))
        # latency: the lagged mode's own draw, N_LAG_DRAWS times
        cnt = np.zeros(n + 1)
        for _ in range(N_LAG_DRAWS):
            lag_ocean._draw_conditioning_profile(i, P[i])
            j = lag_ocean.last_draw["estimate_index"]
            cnt[n if j is None else j] += 1
            if j is None:
                n_median += 1
            else:
                a = float((dates[i] - dates[j]).astype("timedelta64[D]").astype(float))
                ages.append(a)
                n_later += int(a < 0)
        js = np.flatnonzero(cnt[:n])
        dev_l = X[js] - X[i]
        w_l = cnt[js] / N_LAG_DRAWS / n
        if cnt[n]:
            dev_l = np.vstack([dev_l, (np.asarray(lag_ocean.get_median_ssp())[wet] - X[i])[None, :]])
            w_l = np.append(w_l, cnt[n] / N_LAG_DRAWS / n)
        acc["latency"].add(dev_l, w_l)
    sel_rms = np.asarray(sel_rms)
    lo, hi = SELECTED_RMS_BAND
    out_band = (sel_rms < lo * sigma) | (sel_rms > hi * sigma)
    ages = np.asarray(ages)
    res = {
        "sigma_target_m_s": sigma,
        "n_truths": n,
        "wet_levels": D,
        "wet_column_m": [float(z[wet].min()), float(z[wet].max())],
        "level_spacing_m": float(np.diff(z[wet]).mean()),
        "models": {m: acc[m].stats() for m in MODELS},
        "selected_detail": {
            "alpha": alpha, "K": K,
            "selected_rms_p05_p50_p95_m_s": [float(np.percentile(sel_rms, q)) for q in (5, 50, 95)],
            "selected_rms_p05_p95_over_sigma": [float(np.percentile(sel_rms, q) / sigma) for q in (5, 95)],
            "n_truths_outside_band": int(out_band.sum()),
            "n_truths_above_band": int((sel_rms > hi * sigma).sum()),
            "n_truths_below_band": int((sel_rms < lo * sigma).sum()),
            "band_over_sigma": [lo, hi],
            "n_candidates_min_median_max": [int(np.min(n_cand)), float(np.median(n_cand)), int(np.max(n_cand))],
            "n_truths_with_fewer_than_K_candidates": int((np.asarray(n_cand) < K).sum()),
            "n_truths_with_fewer_than_2K_candidates": int((np.asarray(n_cand) < 2 * K).sum()),
            "n_fallback": fallbacks,
        },
        "latency_detail": {
            "lag_window_d": list(LAG_DAYS), "draws_per_truth": N_LAG_DRAWS, "rng": f"np.random.default_rng([{SEED}, {k}])",
            "realised_age_mean_d": float(np.abs(ages).mean()), "realised_age_median_d": float(np.median(np.abs(ages))),
            "fraction_later_state_fallback": n_later / (n * N_LAG_DRAWS), "fraction_median_fallback": n_median / (n * N_LAG_DRAWS),
        },
    }
    dens = {m: acc[m].density() for m in MODELS}
    return res, dens, acc["selected"].plot_edges


def compute(cache: Path | None) -> tuple[dict, dict]:
    if cache is not None and cache.exists():
        return pickle.loads(cache.read_bytes())
    logging.getLogger("marlin").setLevel(logging.ERROR)  # the per-truth band warnings are counted instead
    results, plot = {}, {}
    k = 0
    for regime, row in ROWS:
        for site, label in row:
            res, dens, edges = compute_site(site, k)
            res.update({"label": label, "regime": regime, "site_index_for_seed": k})
            results[site] = res
            plot[site] = {"density": dens, "edges": edges}
            s, l, r = (res["models"][m] for m in ("selected", "latency", "random"))
            print(f"{label:22s} sig {res['sigma_target_m_s']:.2f}  D {res['wet_levels']:3d}  "
                  f"sel std {s['pooled_std_m_s']:.2f} ({s['std_over_sigma_target']:.2f}) L1 {s['l1_to_target']:.2f} kurt {s['excess_kurtosis']:.1f}  | "
                  f"lat std {l['pooled_std_m_s']:.2f} ({l['std_over_sigma_target']:.2f}) L1 {l['l1_to_target']:.2f} kurt {l['excess_kurtosis']:.1f}  | "
                  f"rand std {r['pooled_std_m_s']:.2f} ({r['std_over_sigma_target']:.2f})  | out-band {res['selected_detail']['n_truths_outside_band']}")
            k += 1
    if cache is not None:
        cache.write_bytes(pickle.dumps((results, plot)))
    return results, plot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None, help="pickle of the computed results, reused when present")
    ap.add_argument("--linear", action="store_true", help="linear density axis (default: logarithmic, to show the tails)")
    args = ap.parse_args()
    results, plot = compute(args.cache)
    apply_style()
    draw(results, plot, not args.linear)
    write_numbers(results, not args.linear)


GAUSS_COLOR = MUTED
LAT_COLOR = INK
RAND_COLOR = "#9AA0A6"
FIG_H_IN = 5.45


#: Row and panel labels sit this far left of the first column's axes (pt), level with the first title line.
LABEL_DX_PT = 30.0


def row_label(ax, text: str):
    """Bold label left of the axes, level with the top of its (two-line) title (y in the title's bounding box).

    Returned so that the row's subfigure file includes it."""
    return ax.annotate(text, xy=(0.0, 1.0), xycoords=("axes fraction", ax.title), xytext=(-LABEL_DX_PT, 0.0), textcoords="offset points",
                       ha="left", va="top", fontsize=8, fontweight="bold", color=INK, annotation_clip=False)


def draw(results: dict, plot: dict, logy: bool) -> None:
    # Layout (5 Nov 2026 audit): the three sites of a regime share one density axis (the union of their ranges, so
    # nothing is cut), with numbers and label on the first column only; sigma_target and the selected pooled std are
    # the second title line, not text in the data area. The x axes stay per panel (each spans +-4 sigma_target of its
    # own site). The figure height is fixed: pcv4_ssp_fit_numbers.json records it.
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, FIG_H_IN), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, hspace=0.02, wspace=0.02)
    gs = fig.add_gridspec(4, 3, height_ratios=[1.0, 1.0, 1.0, 0.86])
    panels = []  # (key, artists) of each LaTeX subfigure, for save_panels
    for r, (regime, row) in enumerate(ROWS):
        col = CLASS_COLORS[regime]
        row_axes, lows, tops = [], [], []
        for c, (site, label) in enumerate(row):
            ax = fig.add_subplot(gs[r, c], sharey=row_axes[0] if row_axes else None)
            row_axes.append(ax)
            res, pl = results[site], plot[site]
            sig = res["sigma_target_m_s"]
            edges = pl["edges"]
            d_sel, d_lat = pl["density"]["selected"], pl["density"]["latency"]
            ax.stairs(d_sel, edges, fill=True, color=col, alpha=0.55, lw=0, zorder=1)
            xg = np.linspace(edges[0], edges[-1], 401)
            g = np.exp(-0.5 * (xg / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
            ax.plot(xg, g, color=GAUSS_COLOR, lw=1.1, zorder=3)
            ax.stairs(d_lat, edges, baseline=None, color=LAT_COLOR, lw=0.8, zorder=4)
            ax.set_xlim(edges[0], edges[-1])
            top = max(d_sel.max(), d_lat.max(), g.max())
            lows.append(g.max() * 10**-3.0)
            tops.append(top)
            if logy:
                ax.set_yscale("log")
            s = res["models"]["selected"]
            ax.set_title(f"{label}\n$\\sigma_{{\\mathrm{{target}}}}$ {sig:.2f}, selected {s['pooled_std_m_s']:.2f} m s$^{{-1}}$",
                         fontsize=8, pad=2, linespacing=1.3)
            ax.xaxis.set_major_locator(plt.MultipleLocator(2.0) if sig < 2.0 and regime == "deep"
                                       else plt.MaxNLocator(5, symmetric=True, integer=True))
            if c == 0:
                ax.set_ylabel("Density (s m$^{-1}$)")
            else:
                ax.tick_params(axis="y", labelleft=False)
            if r == 2 and c == 1:  # one label for the three bottom panels: the same quantity and unit
                ax.set_xlabel("$\\Delta c$ = estimate $-$ truth (m s$^{-1}$)")
        # one y range per row, the union of the three panels' own ranges (the old per-panel limits), so nothing is cut
        if logy:
            row_axes[0].set_ylim(min(lows), max(tops) * 6.0)
            row_axes[0].yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
            row_axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
        else:
            row_axes[0].set_ylim(0.0, max(tops) * 1.42)
        # the regime name only: each row is a LaTeX subfigure lettered (a)-(c) by subcaption (5 Nov 2026), no letter drawn
        panels.append(("abc"[r], [*row_axes, row_label(row_axes[0], CLASS_LABEL[regime])]))

    # (d) pooled std / sigma_target for the three estimate models, all nine sites
    ax = fig.add_subplot(gs[3, :])
    order = [(regime, site) for regime, row in ROWS for site, _ in row]
    x = np.arange(len(order))
    ax.axhspan(0.9, 1.1, color=GAUSS_COLOR, alpha=0.18, lw=0, zorder=0)
    ax.axhline(1.0, color=GAUSS_COLOR, lw=1.1, zorder=1)
    for xi, (regime, site) in zip(x, order):
        m = results[site]["models"]
        sd = results[site]["selected_detail"]
        lo, hi = sd["selected_rms_p05_p95_over_sigma"]
        ax.plot([xi - 0.12, xi - 0.12], [lo, hi], color=CLASS_COLORS[regime], lw=1.0, zorder=2)
        ax.plot(xi - 0.12, m["selected"]["std_over_sigma_target"], "o", color=CLASS_COLORS[regime], ms=5.0, mec=INK, mew=0.5, zorder=4)
        ax.plot(xi + 0.04, m["latency"]["std_over_sigma_target"], "s", mfc="white", mec=LAT_COLOR, mew=1.0, ms=4.6, zorder=4)
        ax.plot(xi + 0.18, m["random"]["std_over_sigma_target"], "^", color=RAND_COLOR, mec=RAND_COLOR, ms=4.6, zorder=3)
    for b in (2.5, 5.5):
        ax.axvline(b, color=MUTED, lw=0.6, ls=":", zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 13.0)
    ax.set_yticks([0.5, 1, 2, 4, 8])
    ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[s] for _, s in order])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Ratio to\n$\\sigma_{\\mathrm{target}}$")
    for k, (regime, _) in enumerate(ROWS):
        ax.text(3 * k + 1.0, 12.4, CLASS_LABEL[regime], ha="center", va="top", fontsize=8, color=CLASS_COLORS[regime], fontweight="bold")
    # raised clear of the top end of the rotated y label, which is longer than this short panel is tall; no letter, the
    # panel is subfigure (d) (5 Nov 2026)
    lab_d = ax.annotate("All sites", xy=(0.0, 1.0), xycoords="axes fraction", xytext=(-LABEL_DX_PT, 8.0), textcoords="offset points",
                        ha="left", va="bottom", fontsize=8, fontweight="bold", color=INK, annotation_clip=False)
    panels.append(("d", [ax, lab_d]))

    from matplotlib.legend_handler import HandlerTuple
    sel_h = tuple(Patch(facecolor=CLASS_COLORS[k], alpha=0.55, lw=0) for k in ("deep", "shelf", "shallow"))
    sel_m = Line2D([], [], marker="o", ls="", color=CLASS_COLORS["shelf"], mec=INK, mew=0.5, ms=5.0)
    lat_h = (Line2D([], [], color=LAT_COLOR, lw=0.8, drawstyle="steps-mid"),
             Line2D([], [], marker="s", ls="", mfc="white", mec=LAT_COLOR, mew=1.0, ms=4.6))
    rnd_h = Line2D([], [], marker="^", ls="", color=RAND_COLOR, ms=4.6)
    tgt_h = (Line2D([], [], color=GAUSS_COLOR, lw=1.1), Patch(facecolor=GAUSS_COLOR, alpha=0.18, lw=0))
    handles = [(*sel_h, sel_m), lat_h, rnd_h, tgt_h]
    labels = ["Selected ($K$ = 20, $\\alpha$ = 2); bar: per-truth set root mean square, 5–95 %",
              "Latency (estimate 1–90 d old, as trained)",
              "Random state of the record",
              "Target $\\mathcal{N}(0, \\sigma_{\\mathrm{target}}^2)$; ratio 1 $\\pm$ 10 %"]
    fig.legend(handles=handles, labels=labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False,
               columnspacing=1.6, handlelength=3.2, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    save(fig, NAME, exts=("pdf", "png"))
    # The legend serves all four and is a strip beneath them. The panels span the whole 7.14 in width, so the pad is 1
    # pt (the default 2 pt would print them wider than the text).
    save_panels(fig, panels + [("legend", list(fig.legends))], NAME, pad_pt=1.0)
    plt.close(fig)


def write_numbers(results: dict, logy: bool) -> None:
    sel_within = {s: abs(r["models"]["selected"]["std_over_sigma_target"] - 1.0) <= 0.10 for s, r in results.items()}
    doc = {
        "_what": ("Pooled estimate-minus-truth sound speed deviation Delta c = c_est - c_true at the nine Paper C sites, "
                  "training pool (<site>_train_tb.npz, 179 dated states 2022-06-03..2025-04-11), every state once as the "
                  "truth with equal weight, pooled over (truth, estimate, level) on the wet column = the levels "
                  "marlin.ocean.mismatch.varying_levels keeps (10 m simulation grid levels, np.interp edge padding "
                  "excluded). Estimate models: 'selected' = MismatchOcean(observed_profile='selected')._selected_set(i) "
                  "for each truth i (code path; pooled-RMS pre-filter alpha = 2, greedy L1 histogram selection of K = 20 "
                  "without replacement against N(0, sigma_target^2) on 40 bins over +-4 sigma_target, no swap "
                  "refinement), the K states weighted equally as the episode draw is uniform over them (exact "
                  "expectation); 'latency' = the 'lagged' mode (lag uniform in [1, 90] d, nearest record state, later "
                  "state at the record start), MismatchOcean._draw_conditioning_profile called draws_per_truth times "
                  "per truth with a seeded generator; 'random' = any other state, uniform (exact); 'prefilter_only' = "
                  "uniform over the states passing the pre-filter (no histogram match; diagnostic, not plotted)."),
        "_statistics": ("pooled mean/std/RMS and excess kurtosis (m4/m2^2 - 3) of the weighted pooled values; "
                        "l1_to_target = sum over 41 bins of |p_emp - p_N| with p_N the exact N(0, sigma_target^2) mass, "
                        "bins = the 40 bins of width 0.2 sigma_target over +-4 sigma_target (the selection's own grid) "
                        "plus one overflow bin |Delta c| > 4 sigma_target (range 0..2); median_per_profile_rms = "
                        "weighted median over (truth, estimate) pairs of sqrt(mean over wet levels of Delta c^2); "
                        "selected_rms = the per-truth pooled RMS of the selected set (MismatchOcean last_draw "
                        "'selected_rms'), warning band 0.75..1.25 sigma_target (mismatch.SELECTED_RMS_BAND)."),
        "_figure": {"file": f"{NAME}.pdf / .png", "width_in": TEXT_WIDTH_IN, "height_in": FIG_H_IN,
                    "x_axis": f"per panel +-{X_HALF:g} sigma_target in m/s; histogram bins {PLOT_BIN:g} sigma_target "
                              "(the selection grid); densities normalised over the whole pooled mass, so mass beyond the "
                              "axis is clipped, not renormalised (fraction_outside_plotted_x per model)",
                    "y_axis": "logarithmic density" if logy else "linear density"},
        "seed": {"base": SEED, "per_site": "np.random.default_rng([SEED, site_index_for_seed]) for the lagged draws",
                 "draws_per_truth": N_LAG_DRAWS,
                 "note": "selected and random are exact expectations (no RNG); the selection itself is deterministic"},
        "selected_std_within_10pct_of_sigma_target": sel_within,
        "sites": results,
    }
    path = OUT / f"{NAME}_numbers.json"
    path.write_text(json.dumps(doc, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
