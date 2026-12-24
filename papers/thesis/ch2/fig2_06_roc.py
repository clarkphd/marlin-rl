"""Figure 1.7 – ROC curves and detection statistics illustrations."""

from __future__ import annotations

# pyright: reportMissingImports=false

import argparse
from pathlib import Path

import common  # noqa: F401
from common import ts, save

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# colours of the original figure (config.COLOR_SCHEME), kept
COLOR_SCHEME = {"signal": "#1F77B4", "noise": "#D62728", "highlight": "#FF7F0E"}

SNR_DB = (-10.0, 0.0, 10.0, 20.0)
PFA = np.logspace(-4, 0, 400)


def roc_curve(snr_db: float) -> np.ndarray:
    snr_linear = 10 ** (snr_db / 10.0)
    return norm.sf(norm.isf(PFA) - np.sqrt(snr_linear))


def _plot_pdfs(ax):
    x = np.linspace(-6, 8, 400)
    noise = norm.pdf(x, loc=0, scale=1)
    signal = norm.pdf(x, loc=3, scale=1)
    ax.plot(x, noise, label="Noise", color=COLOR_SCHEME["noise"], linewidth=1.3)
    ax.plot(x, signal, label="Signal plus noise", color=COLOR_SCHEME["signal"],
            linewidth=1.3, linestyle=(0, (5, 1.5)))
    threshold = 2.0
    ax.axvline(threshold, color=ts.INK, linestyle="--", linewidth=0.9)
    ax.text(threshold + 0.3, 0.50, "Threshold", ha="left", va="center", fontsize=ts.TICK_PT)
    ax.set_xlabel("Test statistic")
    ax.set_ylabel("Probability density")
    ax.set_ylim(0, 0.55)
    ax.set_xlim(-6, 8)
    ax.grid(alpha=0.3, linewidth=0.4)
    ax.legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.2)


def _plot_threshold_effect(ax):
    thresholds = np.linspace(-2, 5, 200)
    pfa_curve = norm.sf(thresholds)
    pd_curve = norm.sf(thresholds - 2.5)
    ax.plot(pfa_curve, pd_curve, color=COLOR_SCHEME["signal"], linewidth=1.3)
    offsets = {-1.0: (4, 5, "right"), 0.5: (14, -13, "right"), 2.0: (6, -4, "left")}
    for thr in (-1.0, 0.5, 2.0):
        pfa = norm.sf(thr)
        pd = norm.sf(thr - 2.5)
        ax.scatter(pfa, pd, color=ts.INK, s=16, zorder=5, clip_on=False)
        dx, dy, ha = offsets[thr]
        label = f"${thr:.1f}$".replace("-", "{-}")
        ax.annotate(label, (pfa, pd), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=ts.TICK_PT)
    ax.set_xscale("log")
    ax.set_xlabel("Probability of false alarm")
    ax.set_ylabel("Probability of detection")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, linewidth=0.4)


def generate_figure():
    ts.apply()
    fig = plt.figure(figsize=(ts.TEXT_WIDTH_IN, 4.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], left=0.085, right=0.975,
                          bottom=0.095, top=0.975, hspace=0.36, wspace=0.27)
    ax_main = fig.add_subplot(gs[0, :])
    dashes = ["-", (0, (5, 1.5)), (0, (3, 1, 1, 1)), (0, (1, 1))]
    for snr_db, ls in zip(SNR_DB, dashes):
        pd_curve = roc_curve(snr_db)
        label = f"SNR = {snr_db:.0f} dB".replace("-", "\u2212")
        ax_main.plot(PFA, pd_curve, label=label, linewidth=1.4, linestyle=ls, clip_on=False)
    ax_main.set_xscale("log")
    ax_main.set_xlim(1e-4, 1)
    ax_main.set_ylim(0, 1)
    ax_main.set_xlabel("Probability of false alarm")
    ax_main.set_ylabel("Probability of detection")
    ax_main.grid(alpha=0.3, which="both", linewidth=0.4)
    # random decision: Pd = Pfa, evaluated on the same grid (a curve on the log axis)
    ax_main.plot(PFA, PFA, color="#555555", linestyle=":", linewidth=1.0,
                 label=r"$P_\mathrm{d} = P_\mathrm{fa}$")
    ax_main.legend(loc="upper left", bbox_to_anchor=(0.005, 0.95), frameon=False,
                   handlelength=2.6, borderaxespad=0.2)

    _plot_pdfs(fig.add_subplot(gs[1, 0]))
    _plot_threshold_effect(fig.add_subplot(gs[1, 1]))
    return save(fig, "figure_1_7_test.pdf")


if __name__ == "__main__":
    generate_figure()
