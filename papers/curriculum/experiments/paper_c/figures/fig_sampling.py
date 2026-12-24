"""Sampling the ocean: the ATL3 ensemble, the severity blend, pooled deviation, and what a profile exchange does to the field."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
from style import COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, panel_label, save, PAPER_C, depth_axis_km


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main() -> None:
    apply_style()
    tr = np.load(sites.SITES["atl3"]["pool_train"]); ev = np.load(sites.SITES["atl3"]["pool_eval"])
    z, med = tr["depths"], tr["median"]
    sig = json.loads((PAPER_C / "output" / "sigma_target.json").read_text())["atl3"]["paper_equation"]["forecast_insitu"]["valid_column"]
    cal = json.loads((PAPER_C / "output" / "pl_calibration_atl3_train_15hz.json").read_text())
    pairs = np.load(PAPER_C / "cache" / "pl_pairs_atl3_train_15hz.npz")
    fields = np.load(PAPER_C / "cache" / "pl_fields_atl3_train_15hz.npz")

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 0.62 * TEXT_WIDTH_IN))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], wspace=0.42, hspace=0.5)
    # (a) ensemble, upper 600 m
    ax = fig.add_subplot(gs[0, 0]); m = z <= 600
    for p in tr["profiles"]:
        ax.plot(p[m], z[m], color="0.75", lw=0.3, alpha=0.6)
    for p in ev["profiles"]:
        ax.plot(p[m], z[m], color=COLORS["primary"], lw=0.35, alpha=0.6)
    ax.plot(med[m], z[m], color=INK, lw=1.3)
    ax.set_ylim(600, 0); ax.set_xlabel("Sound speed (m s$^{-1}$)"); ax.set_ylabel("Depth (m)")
    ax.legend(handles=[Line2D([], [], color="0.6", lw=0.8, label="training block"), Line2D([], [], color=COLORS["primary"], lw=0.8, label="held-out block"),
                       Line2D([], [], color=INK, lw=1.3, label="training median $c_{\\mathrm{obs}}$")], fontsize=6, frameon=False, loc="lower right")
    panel_label(ax, "(a)  ATL3 ensemble, upper 600 m", x=-0.2)
    # (b) the blend on one held-out profile
    ax = fig.add_subplot(gs[0, 1])
    k = int(np.argsort(np.std(ev["profiles"] - med, axis=1))[len(ev["profiles"]) // 2])
    dev = ev["profiles"][k] - med
    for lam, col in ((0.33, "#F6C28B"), (0.66, "#F18F01"), (1.0, "#B85C00")):
        ax.plot(lam * dev[m], z[m], color=col, lw=1.2, label=f"$\\lambda$ = {lam:g}")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_ylim(600, 0); ax.set_xlabel("$c_{\\mathrm{true}} - c_{\\mathrm{obs}}$ (m s$^{-1}$)")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    panel_label(ax, "(b)  severity blend, one held-out profile", x=-0.2)
    # (c) pooled deviation at lambda = 1, uniform grid
    ax = fig.add_subplot(gs[0, 2])
    pooled = (tr["profiles"] - med).ravel()
    sens = float(np.std(pooled))
    ax.hist(pooled, bins=np.linspace(-8, 8, 81), color=COLORS["primary"], alpha=0.85, density=True)
    ax.axvline(sens, color=INK, lw=0.9); ax.axvline(-sens, color=INK, lw=0.9)
    ax.axvline(sig, color=COLORS["danger"], lw=0.9, ls="--"); ax.axvline(-sig, color=COLORS["danger"], lw=0.9, ls="--")
    ax.text(sens + 0.15, ax.get_ylim()[1] * 0.92, f"$\\sigma_{{\\mathrm{{ens}}}}$ = {sens:.2f}", fontsize=6, color=INK, ha="left", va="top")
    ax.text(sig + 0.15, ax.get_ylim()[1] * 0.70, f"$\\sigma_{{\\mathrm{{target}}}}$ = {sig:.2f}", fontsize=6, color=COLORS["danger"], ha="left", va="top")
    ax.set_xlim(-8, 8); ax.set_xlabel("Pooled deviation over the column (m s$^{-1}$)"); ax.set_ylabel("Density")
    panel_label(ax, "(c)  pooled mismatch at $\\lambda$ = 1", x=-0.2)
    # (d) field change for the median pair
    ax = fig.add_subplot(gs[1, 0:2])
    F, r, zz = fields["fields"], fields["ranges"] / 1000.0, fields["depths"]
    s200 = pairs["sigma_dc_200"]; order = np.argsort(s200); kmed = order[order.size // 2]
    i, j = int(pairs["i"][kmed]), int(pairs["j"][kmed])
    d = np.abs(F[i] - F[j]).T
    im = ax.pcolormesh(r, zz, d, cmap="Blues", vmin=0, vmax=20, shading="auto", rasterized=True)
    ax.set_ylim(zz[-1], 0); depth_axis_km(ax, "Depth (km)"); ax.set_xlabel("Range from the source (km)")
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.04); cb.set_label("$|\\Delta\\mathrm{PL}|$ (dB)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    ax.text(0.99, 0.04, f"median pair: $\\sigma_{{\\Delta c}}$ = {s200[kmed]:.1f} m/s (upper 200 m), field mean {pairs['mean_dpl'][kmed]:.1f} dB, "
            f"{100 * pairs['frac_cells_over_threshold'][kmed]:.0f} % of cells > 6 dB", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    panel_label(ax, "(d)  exchanging two full-severity profiles at 15 Hz, source at 500 m", x=-0.08)
    # (e) exceedance against sigma_dc
    ax = fig.add_subplot(gs[1, 2])
    x = s200; edges = np.arange(0, 11.0, 0.5)
    for key, lab, col, ls in (("frac_cells_over_threshold", "more than 10 % of cells by > 6 dB", COLORS["primary"], "-"),
                              ("mean_dpl", "field mean by > 6 dB", COLORS["danger"], "--")):
        y = pairs[key] > (0.10 if key.startswith("frac") else 6.0)
        mids, fr, lo, hi = [], [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            mm = (x >= a) & (x < b)
            if mm.sum() >= 20:
                l, h = wilson(int(y[mm].sum()), int(mm.sum())); mids.append(0.5 * (a + b)); fr.append(y[mm].mean()); lo.append(l); hi.append(h)
        ax.plot(mids, fr, color=col, lw=1.2, ls=ls, label=lab, marker="o", ms=2.5)
        ax.fill_between(mids, lo, hi, color=col, alpha=0.15, lw=0)
    s50 = cal["by_sigma_upper_200m_cellfrac_criterion"]["all_pairs"]["sigma50_m_s"]
    ci = cal["by_sigma_upper_200m_cellfrac_criterion"]["all_pairs"]["profile_bootstrap95"]
    ax.axvline(s50, color=INK, lw=0.8); ax.axvspan(ci[0], ci[1], color=INK, alpha=0.08, lw=0)
    ax.text(s50 + 0.15, 0.1, f"$\\sigma_{{\\mathrm{{PL}}}}$ = {s50:.1f}", fontsize=6, color=INK, ha="left")
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 1); ax.set_xlabel("$\\sigma_{\\Delta c}$ of the pair, upper 200 m (m s$^{-1}$)"); ax.set_ylabel("Fraction of pairs")
    ax.legend(fontsize=5.8, frameon=False, loc="upper left")
    panel_label(ax, "(e)  acoustic significance", x=-0.2)
    save(fig, "sampling_mismatch")
    plt.close(fig)


if __name__ == "__main__":
    main()
