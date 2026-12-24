"""Degradation and recovery under aged estimates on the ATL3 held-out block.

Reads experiments/paper_c/output/heldout/s<seed>_<POL>_atl3_eval_{matched,lag7,lag30,lag90}.json for the policies
S4, S5, R3 and NOMM (the no-mismatch ablation), written by after_ladder.sh. Policies without results are drawn as a
hatched pending band so the figure shows its final form before the campaign lands.

Layout (5 Nov 2026): one column wide (COLUMN_WIDTH_IN x 2.6 in), included at natural size, text at the style floors
(8 pt, ticks 7 pt); the heading is a plain title naming the block (the caption opens with "Degradation and recovery
under aged estimates"), and the x label wraps onto two lines.
"""

from __future__ import annotations

import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np

from style import AXIS_COLORS, COLORS, COLUMN_WIDTH_IN, INK, MUTED, TEXT_WIDTH_IN, apply_style, panel_label, save, PAPER_C

OUT = PAPER_C / "output" / "heldout"
AGES = [("matched", 0.0, "matched"), ("lag7", 7.0, "7 d"), ("lag30", 30.0, "30 d"), ("lag90", 90.0, "90 d")]
DEV = {"matched": 0.0, "lag7": 0.68, "lag30": 1.12, "lag90": 1.5}  # m/s over the column at ATL3 (Section IV.C)
POLICIES = [  # (file tag, legend label): the ladder's S4 and S5 are shown as L4 and L5 (4 Nov 2026)
    ("S4", "L4: median observed, no variability", AXIS_COLORS["realism"], "-", "s"),
    ("S5", "L5: day's profile observed, no mismatch in training", COLORS["primary"], "-", "o"),
    ("R3", "R3: trained with estimates up to 90 d old", COLORS["danger"], "-", "D"),
    ("NOMM", "No-mismatch ablation at the ramp's budget", MUTED, "--", "^"),
]


def cell(seed, pol, age):
    p = OUT / f"s{seed}_{pol}_atl3_eval_{age}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r["success_rate"], r["wilson95"][0], r["wilson95"][1], r["n_episodes"]


def main(seeds=(42, 43, 44)) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.6), layout="constrained")
    x = np.arange(len(AGES))
    pending = []
    for k, (pol, label, col, ls, mk) in enumerate(POLICIES):
        ys, los, his, present = [], [], [], False
        for age, _, _ in AGES:
            cells = [c for c in (cell(s, pol, age) for s in seeds) if c]
            if cells:
                present = True
                ys.append(np.mean([c[0] for c in cells])); los.append(np.mean([c[1] for c in cells])); his.append(np.mean([c[2] for c in cells]))
            else:
                ys.append(np.nan); los.append(np.nan); his.append(np.nan)
        if not present:
            pending.append(label); continue
        off = (k - 1.5) * 0.06
        ax.errorbar(x + off, ys, yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)], color=col, ls=ls, marker=mk, ms=4,
                    lw=1.2, capsize=2, label=label, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f"{a[2]}\n({DEV[a[0]]:.2f} m/s)" if a[0] != "matched" else "matched\n(0 m/s)" for a in AGES])
    ax.set_xlabel("Age of the observed estimate\n(deviation over the column at that age)")
    ax.set_ylabel("Success on the held-out block"); ax.set_ylim(0, 1.0)
    if pending:
        msg = "pending the seed-42 evaluations:\n" + "\n".join(textwrap.fill(p_, 40) for p_ in pending)
        ax.text(0.5, 0.42, msg, transform=ax.transAxes, ha="center", va="center", color=COLORS["danger"], linespacing=1.3,
                bbox=dict(fc="white", ec=COLORS["danger"], alpha=0.95, pad=3))
    ax.legend(frameon=False, loc="lower left", handlelength=1.8, borderaxespad=0.3)
    ax.set_title("ATL3 held-out block")
    save(fig, "robustness_age")
    plt.close(fig)


if __name__ == "__main__":
    # The archived earlier-protocol ladder is seed 44 (supplementary: "run on seed 44 ... archived unchanged"), and the
    # published figure shows seed 44 alone; the seed-42 cells added on 17 Oct would otherwise be averaged in (5 Nov 2026).
    main(seeds=(44,))
