"""Held-out benchmark by site group as a picture of Table "benchmark" (Paper C, Fig. "benchmark", panels e to h; 25 Nov 2026).

The table moves to the appendix. The capture curves of fig_paper_bench.py (panels a to d) show the multi-site
policies, spiral, lawnmower and the correlated random walk against elapsed time, but not the expanding square, the
three sonar-guided rules, the 95 % intervals of the patterns or the median time multiple. This script draws every
cell of the table:

  one subfigure per site group (e to h, the groups of panels a to d), each two axes on the same method rows: left
  benchmark capture rate (%) at 120 h with its 95 % interval (t interval over seeds for the multi-site policies,
  Wilson interval over episodes otherwise), as in the table; right median oracle time percentage p = 100 t_c/t_d; an
  open marker with an arrow to the right where the median is censored at 120 h (a lower bound, the >= of the table).
  Rows: the eleven methods of the table, in its order and its four blocks (multi-site policies; search patterns
  without sonar input; sonar-guided rules; correlated random walk), separated by thin lines. Method names on the
  subfigures of the left column only; the four subfigures have equal heights so their rows line up.

Plotting only. Every value is read from the macros of numbers_paper_bench.tex (paper_bench.py), the same macros the
table prints, so the figure and the table cannot differ; paper_bench.py is never run from here.
Writes figures/generated/paper_bench_summary.{pdf,png}, the panels paper_bench_summary_{e,f,g,h}.{pdf,png} and
paper_bench_summary_panels.tex (subfigures e to h with sub-captions; \\input after paper_bench_panels.tex inside the
same figure*, so that subcaption letters them e to h).
Run: python experiments/paper_c/figures/fig_paper_bench_summary.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from style import INK, MUTED, OUT, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402
from cur5_common import ARM_STYLE, PATTERN_GREY, msize, path_label  # noqa: E402

NAME = "paper_bench_summary"
MACROS = OUT.parents[1] / "numbers_paper_bench.tex"
GROUPS = [("e", "Deep", "ATL3, NE Pacific and Indian Ocean"), ("f", "Gb", "Grand Banks"),
          ("g", "CelNwa", "Celtic Sea and North-west Australia"), ("h", "NsPgYs", "North Sea, Persian Gulf and Yellow Sea")]
from cur5_common import CRW_COLOR  # noqa: E402  (1 Dec 2026 colour audit: the walk of every figure; was #AA3377)
RULE_COLOR = "#4D4D4D"
# (macro stem, row label, colour, marker, block); the stages take the colour and marker of fig_paper_bench.py 6 Dec
# 2026: rows of the policies name the training path (cur5_common.path_label). Not drawn in the manuscript since 26 Nov
# 2026; the markers predate the rule that marker shape means the site group.
METHODS = [("Stwo", path_label("S2"), ARM_STYLE["S2"]["color"], ARM_STYLE["S2"]["marker"], 0),
           ("Sthree", path_label("S3"), ARM_STYLE["S3"]["color"], ARM_STYLE["S3"]["marker"], 0),
           ("Sfoura", path_label("S4a"), ARM_STYLE["S4a"]["color"], ARM_STYLE["S4a"]["marker"], 0),
           ("Sfourb", path_label("S4b"), ARM_STYLE["S4b"]["color"], "^", 0),
           ("Spiral", "Spiral", PATTERN_GREY, "o", 1),
           ("Lawn", "Lawnmower", PATTERN_GREY, "s", 1),
           ("Square", "Expanding square", PATTERN_GREY, "D", 1),
           ("LawnSquare", "Lawnmower-with-squares", RULE_COLOR, "o", 2),
           ("LawnGrad", "Lawnmower-to-gradient", RULE_COLOR, "s", 2),
           ("Grad", "Gradient climb", RULE_COLOR, "D", 2),
           ("Crw", "Correlated random walk", CRW_COLOR, "o", 3)]
SEED_NOTE = {"Stwo": "pbStwoSeedNote", "Sthree": "pbSthreeSeedNote", "Sfoura": "pbSfouraSeedNote", "Sfourb": "pbSfourbSeedNote"}
BLOCK_GAP = 0.45                           # extra row space between the blocks of the table


def read_macros() -> dict:
    out = {}
    for line in MACROS.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(pb\w+)\}\{(.*)\\xspace\}", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def cell(M: dict, grp: str, stem: str) -> dict:
    """The table cell of one method and group: capture, interval, median oracle time percentage and whether it is censored."""
    cap = float(M[f"pb{grp}{stem}Cap"])
    lo, hi = (float(v) for v in M[f"pb{grp}{stem}CapCI"].split("--"))
    med = M[f"pb{grp}{stem}MedCell"]
    num = re.search(r"\\text\{([0-9.]+)\}", med)
    assert num, (grp, stem, med)
    assert lo <= cap <= hi, (grp, stem, lo, cap, hi)
    return {"cap": cap, "lo": lo, "hi": hi, "m": float(num.group(1)), "censored": "geq" in med}


def seed_word(M: dict, stem: str) -> str:
    note = M[SEED_NOTE[stem]]
    n = re.match(r"(\d+) seeds?", note)
    assert n, note
    return n.group(1)


def main() -> int:
    M = read_macros()
    apply_style()
    full = max(int(seed_word(M, s)) for s in SEED_NOTE)
    labels = []
    for stem, lab, *_ in METHODS:
        if stem in SEED_NOTE and int(seed_word(M, stem)) < full:
            lab = f"{lab} ({seed_word(M, stem)} seeds)"
        labels.append(lab)
    # row positions with a gap between the blocks of the table
    y, ys, prev = 0.0, [], METHODS[0][4]
    for *_, blk in METHODS:
        if blk != prev:
            y += BLOCK_GAP
            prev = blk
        ys.append(y)
        y += 1.0
    ys = np.array(ys)
    n_rows = ys[-1] + 1.0
    breaks = [0.5 * (ys[i] + ys[i + 1]) for i in range(len(ys) - 1) if METHODS[i][4] != METHODS[i + 1][4]]
    C = {grp: [cell(M, grp, stem) for stem, *_ in METHODS] for _, grp, _ in GROUPS}
    m_hi = max(c["m"] for g in C.values() for c in g)

    # layout (in): two subfigures per row; the left ones carry the method names
    W = TEXT_WIDTH_IN
    lab_w, cap_w, gap_w, m_w, mid, right = 1.62, 1.22, 0.26, 1.05, 0.22, 0.04
    sub_l = lab_w + cap_w + gap_w + m_w                    # a subfigure with names
    sub_r = cap_w + gap_w + m_w                            # one without
    assert sub_l + mid + sub_r + right <= W, "the two subfigures of a row do not fit the text width"
    row_h, ax_h, xlab, top = 1.0, 0.118 * n_rows, 0.44, 0.05
    sub_h = top + ax_h + xlab
    H = 2 * sub_h
    fig = plt.figure(figsize=(W, H))
    panels = []
    for k, (key, grp, _) in enumerate(GROUPS):
        r, c = divmod(k, 2)
        x0 = 0.0 if c == 0 else sub_l + mid
        x_cap = x0 + (lab_w if c == 0 else 0.0)
        y0 = H - (r + 1) * sub_h + xlab
        ax = fig.add_axes([x_cap / W, y0 / H, cap_w / W, ax_h / H])
        bx = fig.add_axes([(x_cap + cap_w + gap_w) / W, y0 / H, m_w / W, ax_h / H], sharey=ax)
        for i, ((stem, _, col, mk, blk), v) in enumerate(zip(METHODS, C[grp])):
            yy = ys[i]
            ax.plot([v["lo"], v["hi"]], [yy, yy], color=col, lw=1.1, solid_capstyle="butt", zorder=3)
            ax.plot(v["cap"], yy, ls="none", marker=mk, ms=msize(mk, 0.85), mfc=col, mec="white", mew=0.4, zorder=4)
            if v["censored"]:
                bx.annotate("", xy=(v["m"] * 1.32, yy), xytext=(v["m"], yy), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
                bx.plot(v["m"], yy, ls="none", marker=mk, ms=msize(mk, 0.85), mfc="white", mec=col, mew=0.9, zorder=4)
            else:
                bx.plot(v["m"], yy, ls="none", marker=mk, ms=msize(mk, 0.85), mfc=col, mec="white", mew=0.4, zorder=4)
        for a in (ax, bx):
            for b in breaks:
                a.axhline(b, color="#C8C8C8", lw=0.5, zorder=0)
            a.grid(False)
            a.grid(axis="x", color="#E6E6E6", lw=0.5, zorder=0)
            a.set_axisbelow(True)
            for side in ("top", "right", "left"):
                a.spines[side].set_visible(False)
            a.tick_params(axis="y", length=0)
        ax.set_ylim(n_rows - 0.4, -0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels if c == 0 else [])
        bx.tick_params(axis="y", labelleft=False)
        ax.set_xlim(0, 103)                                # room for a marker at 100 %
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_xlabel("Success rate (%)", labelpad=2)
        bx.set_xscale("log")
        bx.set_xlim(100.0, max(3000.0, m_hi * 1.6))
        bx.set_xticks([100, 300, 1000, 3000])
        bx.set_xticklabels(["100", "300", "1000", "3000"])
        bx.minorticks_off()
        bx.set_xlabel("Median normalised\nsearch time (%)", labelpad=2, linespacing=1.0)
        cellbox = fig.add_artist(Rectangle((x0 / W, (H - (r + 1) * sub_h) / H), (sub_l if c == 0 else sub_r) / W, sub_h / H,
                                           transform=fig.transFigure, fill=False, ec="none", lw=0))
        panels.append((key, [ax, bx, cellbox]))
    save(fig, NAME, exts=("pdf", "png"))
    sizes = save_panels(fig, panels, NAME, pad_pt=1.0)
    lines = ["% generated by experiments/paper_c/figures/fig_paper_bench_summary.py; do not edit",
             "% Panels e to h of Fig. benchmark: every cell of Table benchmark (macros of numbers_paper_bench.tex)."]
    for i, (key, _, cap) in enumerate(GROUPS):
        end = "\\hfill" if i % 2 == 0 else ""
        lines.append(f"\\begin{{subfigure}}[t]{{{sizes[key][0]:.2f}in}}\\centering\\includegraphics{{figures/generated/{NAME}_{key}.pdf}}"
                     f"\\caption{{{cap}.}}\\label{{fig:benchmark_{key}}}\\end{{subfigure}}{end}")
        if i == 1:
            lines += ["", "\\smallskip"]
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex")
    for key, grp, cap in GROUPS:
        print(f"  {cap}: " + "; ".join(f"{s} {v['cap']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}] m {'>=' if v['censored'] else ''}{v['m']:.1f}"
                                      for (s, *_), v in zip(METHODS, C[grp])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
