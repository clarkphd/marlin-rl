"""Success against the realised mismatch of the episode: one panel per robustness JSON (site, frequency, source level),
success per detection-flip bin for each pooled group with Wilson bars, and the distribution of the flip fraction.
Reads experiments/paper_c/output/robustness_*.json (written by robustness_curve.py).

Layout (5 Nov 2026): one column wide (COLUMN_WIDTH_IN x 2.6 in) per panel, included at natural size; text at the
style floors (8 pt, ticks 7 pt). The legend sits in the empty high-flip bins on the right (no bin from 20 % up holds
eight episodes), with its labels wrapped to fit there; a single panel carries no (a) label."""

from __future__ import annotations

import glob
import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np

from style import AXIS_COLORS, COLORS, COLUMN_WIDTH_IN, DIRECT_COLOR, INK, MUTED, TEXT_WIDTH_IN, apply_style, panel_label, save, PAPER_C

SITE_NAME = {"atl3": "ATL3", "celtic_sea": "Celtic Sea", "north_sea": "Southern North Sea"}

#: group key -> (colour, legend label); the ladder's S4 and S5 are shown as L4 and L5 (4 Nov 2026)
#: L4, L5 and R3 take the colours of Fig. S11 (robustness_age), so a policy has one colour in both figures (5 Nov 2026;
#: L4 and R3 were both #2E86AB before)
GROUP_STYLE = {"S4": (AXIS_COLORS["realism"], "L4, median observed"), "S5": (COLORS["primary"], "L5, day's profile observed, no mismatch in training"),
               "R3": (COLORS["danger"], "R3, trained with dated estimates"), "NOMM": (MUTED, "no-mismatch ablation, equal budget"),
               "M1": (AXIS_COLORS["site"], "M1, four sites"), "SHTRUE": (AXIS_COLORS["realism"], "shelf, day's profile observed"),
               "SHLAG": (COLORS["primary"], "shelf, dated estimates"), "SHLAM": (COLORS["warning"], "shelf, $\\lambda$ ramp about the median"),
               "SHM1": (AXIS_COLORS["site"], "M1 before the branches")}


def main() -> None:
    apply_style()
    files = sorted(glob.glob(str(PAPER_C / "output" / "robustness_*.json")))
    if not files:
        return
    n = len(files)
    fig, axes = plt.subplots(1, n, figsize=(min(TEXT_WIDTH_IN, COLUMN_WIDTH_IN * n), 2.6), squeeze=False, sharey=True, layout="constrained")
    for k, f in enumerate(files):
        d = json.load(open(f)); ax = axes[0, k]
        edges = d["flip_bins"]; centres = np.arange(len(edges) - 1)
        for g, gd in d["groups"].items():
            col, lab = GROUP_STYLE.get(g, (INK, g))
            xs, ys, lo, hi = [], [], [], []
            for i, b in enumerate(gd["by_flip"]):
                if b["n"] >= 8 and b["lo"] >= 0:
                    xs.append(i); ys.append(b["success"]); lo.append(max(0.0, b["success"] - b["wilson95"][0])); hi.append(max(0.0, b["wilson95"][1] - b["success"]))
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker="o", ms=3.5, lw=1.1, capsize=2, label=textwrap.fill(lab, 22), zorder=3)
        ax.set_xticks(centres); ax.set_xticklabels([f"{edges[i]*100:.0f}–{edges[i+1]*100:.0f}" if edges[i + 1] <= 1 else f">{edges[i]*100:.0f}" for i in centres], rotation=0)
        ax.set_xlabel("Field with flipped detection, truth against estimate (%)")
        ax.set_ylim(0, 1.02); ax.set_xlim(-0.5, len(centres) - 0.5)
        if k == 0:
            ax.set_ylabel("Success on the held-out block")
        ax.set_title(f"{SITE_NAME.get(d['site'], d['site'].replace('_', ' '))}, {d['freq_hz']:g} Hz, {d['source_level_db']:g} dB source")
        # the empty high-flip bins on the right hold the legend
        ax.legend(loc="center right", frameon=False, handlelength=1.4, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.6)
        if n > 1:
            panel_label(ax, f"({chr(97 + k)})", x=-0.12, y=1.02)
    save(fig, "robustness_curve")
    plt.close(fig)


if __name__ == "__main__":
    main()
