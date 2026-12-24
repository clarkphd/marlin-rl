#!/usr/bin/env python3
"""Fig. ``fig:persite``: Stage 1 trained at each of the nine sites on its own, three seeds each (9 Nov 2026).

Nine panels, each its own subfigure (style.save_panels), one row per acoustic regime (deep, shelf, shallow), under one
legend strip. Each line is one seed's periodic evaluations (100 episodes each, at the site it trains at) against the
steps taken in that site's Stage 1; where two evaluations share a step (the final evaluation at the end of a stage) the
line shows their mean. A star marks the evaluation at which the seed met the promotion rule. The eight sites other than
ATL3 are the per-site runs of hex/cur5_jobs.py (level ``s1x``, seeds 42 to 44, from each seed's Stage 0 policy); the
ATL3 panel is the main programme's Stage 1, the same three seeds. Runs still training are interim: the x-axis grows with
them, to the 100 million step cap at most.

Writes figures/generated/cur5_persite.{pdf,png}, the panels cur5_persite_{legend,<site>}.{pdf,png}, and the subfigure
block <paper>/figbody_cur5_persite.tex with each panel at its natural width.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import style  # noqa: E402
from style import CLASS_COLORS, CLASS_LABEL, INK, MUTED, TEXT_WIDTH_IN, apply_style, save  # noqa: E402
import cur5_live as L  # noqa: E402
from cur5_macros import SITE_NAME, SITE_ORDER, SITE_REGIME, SITE_STEM  # noqa: E402
from fig_cur5_training import STAR, collapse, nice_ceiling  # noqa: E402

PAPER = paths.PAPER
CAP_M = 100.0  # the per-site Stage 1 step cap (hex/cur5_jobs.py)


def site_runs(D, site):
    """[(steps, success, promoted)] for the site's three seeds."""
    out = []
    for s in L.PERSITE_SEEDS:
        if site == "atl3":
            c, promoted = D["curves"].get(("S1", s)), D["runs"][("S1", s)]["stop_reason"] == "gate"
        else:
            c, promoted = D["persite_curves"].get(("s1x", site, s)), D["persite"][("s1x", site, s)]["promoted_by"] == "threshold"
        if c:
            out.append((*collapse(c), promoted))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=PAPER)
    a = ap.parse_args()
    apply_style()
    D = L.load()
    data = {site: site_runs(D, site) for site in SITE_ORDER}
    xmax = nice_ceiling(1.02 * max(x[-1] for runs in data.values() for x, _, _ in runs), CAP_M)

    W = TEXT_WIDTH_IN
    AW, AH = 1.90, 0.98
    X0 = (0.50, 2.82, 5.14)
    GAP, BOTTOM, LEG_H = 0.36, 0.40, 0.26
    Y0 = [BOTTOM + (2 - r) * (AH + GAP) for r in range(3)]
    H = Y0[0] + AH + 0.10 + LEG_H
    fig = plt.figure(figsize=(W, H))

    panels = []
    for i, site in enumerate(SITE_ORDER):
        r, c = divmod(i, 3)
        ax = fig.add_axes([X0[c] / W, Y0[r] / H, AW / W, AH / H])
        col = CLASS_COLORS[SITE_REGIME[site]]
        ax.axhline(L.THRESHOLD_PCT, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
        for x, y, promoted in data[site]:
            ax.plot(x, y, color=col, lw=1.0, alpha=0.9, solid_capstyle="round", zorder=3)
            if promoted:
                ax.plot(x[-1], y[-1], marker="*", ms=7.0, mfc=STAR, mec=INK, mew=0.5, zorder=5, clip_on=False)
        # logarithmic steps: the threshold is reached in 3 to 9 million steps at four sites and not in 100 million at three
        ax.set_xscale("log")
        ax.set_xlim(0.8, xmax)
        ax.set_xticks([t for t in (1, 3, 10, 30, 100) if t <= xmax])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if c == 0:
            ax.set_ylabel("Captured (%)")
        if r == 2:
            ax.set_xlabel("Stage 1 steps (millions, logarithmic)")
        panels.append((site, [ax]))

    handles = [Line2D([], [], color=CLASS_COLORS[k], lw=1.2, label=f"{CLASS_LABEL[k]} site, one seed")
               for k in ("deep", "shelf", "shallow")]
    handles += [Line2D([], [], ls="none", marker="*", ms=7.0, mfc=STAR, mec=INK, mew=0.5, label="Promotion"),
                Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1, 2)), label="Promotion threshold")]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.02 / H), ncol=5, frameon=False,
                     handlelength=1.6, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.0)

    save(fig, "cur5_persite", exts=("pdf", "png"))
    sizes = style.save_panels(fig, [("legend", [leg])] + panels, "cur5_persite")

    body = ["% Generated by experiments/paper_c/figures/fig_cur5_persite.py; do not edit by hand.",
            "\\includegraphics{figures/generated/cur5_persite_legend.pdf}", "", "\\smallskip"]
    for r in range(3):
        for c in range(3):
            site = SITE_ORDER[3 * r + c]
            body += [f"\\begin{{subfigure}}[t]{{{sizes[site][0]:.2f}in}}\\centering",
                     f"  \\includegraphics{{figures/generated/cur5_persite_{site}.pdf}}",
                     f"  \\caption{{{SITE_NAME[site]}; detectable area \\cfAud{SITE_STEM[site]}Best\\,\\%.}}"
                     f"\\label{{fig:persite_{site}}}",
                     "\\end{subfigure}" + ("\\hfill" if c < 2 else "%")]
        if r < 2:
            body += ["", "\\smallskip"]
    (a.paper / "figbody_cur5_persite.tex").write_text("\n".join(body) + "\n")
    print("wrote", a.paper / "figbody_cur5_persite.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
