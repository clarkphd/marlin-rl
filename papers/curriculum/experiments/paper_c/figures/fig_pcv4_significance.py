"""Where the profile changes the acoustic task: detection-flip fraction and detectable share against source level, nine sites.

Reads the real-seabed 15 Hz calibrations ``experiments/paper_c/output/pl_calibration_rd_<site>_15hz_rd.json`` (and the 30 Hz
ones for panel c), produced by ``experiments/paper_c/pl_calibration_rd.py`` with env-identical full-mode solves over 48
training days, six sources and twelve bearings per site. The flip fraction of a cell is the mean over unordered pairs of
training days of [detectable on day i xor detectable on day j], which for a cell detectable on a share p of the n days
is 2 p (1 - p) n / (n - 1); the detectable share is the mean of p. Both are averaged over the water-column cells within
the largest radius (70 km, the whole 44 km box) and plotted against the source level SL = PL* + 100 dB (the env's 90 dB
noise and 10 dB detection threshold). No solve is run here. Run from the repository root.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
from style import CLASS_COLORS, INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels

NAME = "pcv4_significance"
SITES = [
    ("atl3", "ATL3", "deep", "-"), ("ne_pacific", "North-east Pacific", "deep", "--"), ("indian_ocean", "Central Indian Ocean", "deep", ":"),
    ("celtic_sea", "Celtic Sea", "shelf", "-"), ("grand_banks", "Grand Banks", "shelf", "--"), ("nw_australia", "North-west Australia", "shelf", ":"),
    ("north_sea", "Southern North Sea", "shallow", "-"), ("yellow_sea", "Yellow Sea", "shallow", "--"), ("persian_gulf", "Persian Gulf", "shallow", ":"),
]
TRAINING_SITES = {"atl3", "ne_pacific", "celtic_sea", "nw_australia"}
SL_CAMPAIGN = 190.0
NOISE_PLUS_DT_DB = 100.0  # pl_limit = SL - NL - DT with NL = 90 dB and DT = 10 dB


def load(site: str, freq: str) -> dict:
    d = json.loads((PAPER_C / "output" / f"pl_calibration_rd_{site}_{freq}_rd.json").read_text())
    R = max(r["radius_m"] for r in d["field"])
    rows = sorted((r for r in d["field"] if r["radius_m"] == R), key=lambda r: r["pl_limit_db"])
    sl = np.array([r["pl_limit_db"] for r in rows]) + NOISE_PLUS_DT_DB
    flip = np.array([r["flip_fraction"] for r in rows])
    det = np.array([r["detectable_fraction"] for r in rows])
    assert abs(d["env_source_level_db"] - SL_CAMPAIGN) < 1e-9 and abs(d["env_pl_limit_db"] + NOISE_PLUS_DT_DB - SL_CAMPAIGN) < 1e-9
    at = {r["pl_limit_db"]: r for r in rows}[d["env_pl_limit_db"]]
    best = max(rows, key=lambda r: r["flip_fraction"])
    return {"sl": sl, "flip": flip, "det": det, "radius_m": R, "cells": rows[0]["cells"], "n_profiles": d["n_profiles"],
            "flip_190": at["flip_fraction"], "det_190": at["detectable_fraction"], "best_flip": best["flip_fraction"],
            "best_sl": best["pl_limit_db"] + NOISE_PLUS_DT_DB, "n_solves": d["n_solves"], "domain_km": d["domain_km"]}


def main() -> None:
    apply_style()
    data15 = {s: load(s, "15hz") for s, *_ in SITES}
    data30 = {s: load(s, "30hz") for s, *_ in SITES}
    for s, label, *_ in SITES:
        a, b = data15[s], data30[s]
        print(f"{label:24s} 15 Hz: flip@190 {100 * a['flip_190']:.1f} %  det@190 {100 * a['det_190']:.0f} %  best flip {100 * a['best_flip']:.1f} % at {a['best_sl']:.0f} dB"
              f" | 30 Hz: flip@190 {100 * b['flip_190']:.1f} %  det@190 {100 * b['det_190']:.0f} %  best {100 * b['best_flip']:.1f} % at {b['best_sl']:.0f} dB"
              f" | R {a['radius_m'] / 1e3:.0f} km, {a['cells']} cells")

    # Designed at the printed width (figure*, natural size): 8 pt text, 7 pt ticks. The campaign level is labelled in
    # (a) only (the dashed line means the same in every panel); the regime grouping and * are in the legend and caption.
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 3.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.06)
    # titles without panel letters: each panel is a LaTeX subfigure lettered (a)-(c) by subcaption (5 Nov 2026)
    panels = [(axes[0], data15, "flip", "Detection discordance, 15 Hz", "Detection discordance (% of field)"),
              (axes[1], data15, "det", "Detectable share, 15 Hz", "Detectable share of the field (%)"),
              (axes[2], data30, "flip", "Detection discordance, 30 Hz", "Detection discordance (% of field)")]
    for k, (ax, data, key, title, ylab) in enumerate(panels):
        for s, label, regime, ls in SITES:
            d = data[s]
            ax.plot(d["sl"], 100 * d[key], color=CLASS_COLORS[regime], ls=ls, lw=1.3, zorder=3)
            at = d["flip_190"] if key == "flip" else d["det_190"]
            ax.plot([SL_CAMPAIGN], [100 * at], marker="o", ms=4.2, color=CLASS_COLORS[regime], mec="white", mew=0.6, ls="none", zorder=5)
        ax.axvline(SL_CAMPAIGN, color=INK, lw=0.8, ls="--", zorder=2)
        if k == 0:
            ax.text(SL_CAMPAIGN - 1.5, 0.98, "campaign\n190 dB", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8, color=INK)
        ax.set_xlim(150, 220)
        ax.set_xlabel("Source level (dB re 1 $\\mu$Pa at 1 m)")
        ax.set_ylabel(ylab)
        sec = ax.secondary_xaxis("top", functions=(lambda x: x - NOISE_PLUS_DT_DB, lambda x: x + NOISE_PLUS_DT_DB))
        sec.set_xlabel("Propagation-loss limit PL$^*$ (dB)")
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)
    axes[0].set_ylim(0, 21)
    axes[2].set_ylim(0, 21)
    axes[1].set_ylim(0, 102)
    handles = []
    for regime in ("deep", "shelf", "shallow"):
        for s, label, reg, ls in SITES:
            if reg == regime:
                tag = "*" if s in TRAINING_SITES else ""
                handles.append(Line2D([], [], color=CLASS_COLORS[regime], ls=ls, lw=1.3, marker="o", ms=4.2, mec="white", mew=0.6, label=f"{label}{tag}"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8, frameon=False, columnspacing=2.2, handlelength=3.0)

    save(fig, NAME, exts=("pdf", "png"))
    # The site legend serves all three and is a strip beneath them.
    save_panels(fig, [(k, [a]) for k, a in zip("abc", axes)] + [("legend", list(fig.legends))], NAME)
    plt.close(fig)
    numbers = {s: {"label": label, "regime": regime, "f15": {k: v for k, v in data15[s].items() if not isinstance(v, np.ndarray)},
                   "f30": {k: v for k, v in data30[s].items() if not isinstance(v, np.ndarray)}} for s, label, regime, _ in SITES}
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(numbers, indent=1))
    write_caption(data15, data30)


def write_caption(d15: dict, d30: dict) -> None:
    def pct(x: float, nd: int = 1) -> str:
        return f"{100 * x:.{nd}f}"

    order = ["indian_ocean", "atl3", "ne_pacific", "grand_banks", "celtic_sea", "nw_australia", "yellow_sea", "north_sea", "persian_gulf"]
    labels = {s: lab for s, lab, *_ in SITES}
    flips = ", ".join(f"{labels[s]} {pct(d15[s]['flip_190'])}" + r"\,\%" for s in order)
    dets = ", ".join(f"{pct(d15[s]['det_190'], 0)}" for s in order)
    f30 = ", ".join(f"{labels[s]} {pct(d30[s]['flip_190'])}" + r"\,\%" for s in ["celtic_sea", "grand_banks", "nw_australia"])
    n = d15["atl3"]["n_profiles"]
    cap = rf"""\caption{{Where the profile changes the acoustic task over the real seabed.
    (a)~The detection-flip fraction at 15~Hz against source level, one line per site coloured by regime (blue deep, orange shelf, magenta shallow; line style distinguishes the sites of a regime, * marks the four training sites), with the campaign's 190~dB marked and each site's value there shown as a dot.
    (b)~The detectable share of the field at 15~Hz. (c)~The flip fraction at 30~Hz for comparison.
    Both quantities come from env-identical full-mode solves of {n} training days at six source positions and twelve bearings per site, counted over the water-column cells of the whole 44~km box (the 70~km radius of the calibration).
    The detectable share is the fraction of cells where the propagation loss is below the limit $\mathrm{{PL}}^* = \mathrm{{SL}} - 100$~dB (the environment's 90~dB noise and 10~dB threshold), averaged over the days.
    The flip fraction is the share of the field where detection differs between two random training days: for a cell detectable on a share $p$ of the $n$ days it is $2p(1-p)\,n/(n-1)$, the mean over unordered pairs of days of the exclusive-or of the two detections, so it is bounded by one half and is largest where detection is marginal.
    At 190~dB and 15~Hz the flip fractions are {flips}, and the detectable shares in the same order are {dets}\,\%.
    At 30~Hz the shelf flip fractions at 190~dB are {f30}.
    The flip is the whole-field upper bound of the profile's effect on the task: the policy also reads the signal along its path, and the realistic estimate-truth pairs of Fig.~\ref{{fig:pcv4_mismatch}} differ less than two random days.}}
  \label{{fig:pcv4_significance}}
"""
    path = OUT / f"{NAME}_caption.tex"
    path.write_text(cap)
    print("wrote", path)


if __name__ == "__main__":
    main()
