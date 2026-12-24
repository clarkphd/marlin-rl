"""Training success against the fraction of the step budget (Paper C, Fig. "budget"; revision of 20 Nov 2026).

Revision of 25 Nov 2026: each stage takes two panels on the same axes, the curriculum alone (seed lines, five-seed
mean, threshold stars), then the curriculum mean against the ablations (S2-ablation; S3 from S2-ablation and
S3-ablation; the curriculum without Stage 0). Rows: Stage 2 (a, b), Stage 3 (c, d). Each legend is inside its panel;
the legend strip is no longer drawn. Every curve of the earlier version is drawn, in one of the four panels. The
description below is of the earlier two panels and holds for the curves.

Revision of 26 Nov 2026: (b) and (d) gain a second legend in the empty band above the promotion threshold, "One
seed" for the thin lines of the ablations and the name of the threshold line, and the sub-captions of (b) and (d)
say that the bold lines are means over seeds. No curve is changed.

(a) Nine-site range-independent stage: from the single-site policy (Stage 2) and from random initialisation (Stage 2d).
(b) Nine-site range-dependent stage: from Stage 2 (Stage 3), from Stage 2d, and from random initialisation (Stage 3d).

Thin lines: the grid evaluations of each seed (100 episodes each). Bold line: mean over the five seeds of the level of
paper_budget.py (last four evaluations at or before the step), drawn where all five seeds have reached the step. Dotted
horizontal line: the promotion threshold. Star: the evaluation at which the threshold was reached. The bottom axis is
the share of the step budget, the top axis the same steps in millions. One legend strip above both panels (its own
file, as in fig_cur5_benchmark.py): a colour is one starting point in both panels.

The curriculum without Stage 0 (Stage 2 from the Stage 1d policy, Stage 3 from that Stage 2; three seeds) is drawn as
one dark dash-dot line per panel: the mean of its three seeds, with a white outline and no seed lines, since it lies
on the blue curves. A neutral line with its own dash pattern is used in place of a fourth hue (the palette check
gives a colour-vision or contrast warning for every fourth hue tried).

Revision of 1 Dec 2026: the top axis (steps in millions) repeated the bottom axis and is no longer drawn; the
promotion threshold is named once per stage, in the legend of the curriculum panel (a, c), so the second legend of
(b) and (d) names the thin lines only. No curve is changed.

Revision of 6 Dec 2026: the bottom axis is the training steps of the stage in millions, each panel to the step
budget of its stage (read from output/paper_budget.json, arms.<arm>.budget), in place of the share of the step
budget used; the legends name the training path of each line (cur5_common.path_label: "Stages 0 -> 1 -> 2", "Stage 2
only"), not "curriculum" or "ablation"; the "Single seed" entry is gone (the caption says that the thin lines are
single seeds); the dotted promotion threshold is named in every panel, as in Fig. "compute" ("Promotion threshold,
79 %"). No curve is changed.

Reads output/paper_budget.json (run paper_budget.py first; plotting only, no analysis here). Writes
figures/generated/paper_budget.{pdf,png}, the panels paper_budget_{a,b}.{pdf,png}, the strip paper_budget_legend and
paper_budget_panels.tex (the legend strip and the subfigures with their sub-captions) in the manuscript folder.
Run: python experiments/paper_c/figures/fig_paper_budget.py
"""
from __future__ import annotations

import thesis_shim  # THESIS: output redirect, thesis widths and lettering; import first

import json
import sys
from pathlib import Path

sys.path.insert(0, str((thesis_shim.FIGS / "fig_paper_budget.py").resolve().parent))

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from style import INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "paper_budget"
DATA = PAPER_C / "output" / "paper_budget.json"
# One colour per starting point (validated with the dataviz palette check: lightness band, chroma, colour-vision
# separation and contrast all pass for this ordered triple). 1 Dec 2026: the curriculum is drawn in the colour of its
# stage (Stage 2 teal green in (a) and (b), Stage 3 blue in (c) and (d)), the ablations in the ablation vermilion and S3
# (from S2-ablation) in its dark rust: the one palette of cur5_common.py, as in Figs. "compute", "benchmark", "sitedep".
from cur5_common import ABLATION_COLOR as VERMILION, ARM_STYLE, path_label  # noqa: E402
GREEN = ARM_STYLE["S3f2d"]["color"]      # name kept from the earlier palette (was #009E73); now the ablation vermilion
# panel: stage, the curriculum arm, the ablation arms with their names, the curriculum without Stage 0
PANELS = {
    "a": {"stage": "Stage 2", "cur": "S2", "part": "curriculum"},
    # 6 Dec 2026: every line is named by its training path (path_label), the curriculum included
    "b": {"stage": "Stage 2", "cur": "S2", "part": "comparison", "arms": [("S2d", VERMILION, path_label("S2d"))], "no_stage0": "S2n",
          "legend_at": (0.30, 0.57)},   # THESIS: place of the one-column key (paper: (0.09, 0.63), two columns)
    "c": {"stage": "Stage 3", "cur": "S3", "part": "curriculum"},
    "d": {"stage": "Stage 3", "cur": "S3", "part": "comparison",
          "arms": [("S3f2d", GREEN, path_label("S3f2d")), ("S3d", ARM_STYLE["S3d"]["color"], path_label("S3d"))], "no_stage0": "S3n",
          "legend_at": (0.30, 0.64)},  # THESIS: place of the one-column key (paper: (0.0, 0.69), two columns)
}
# The curriculum without Stage 0: mean of its three seeds, a neutral dash-dot line (no fourth hue).
NZ_STYLE = dict(color=INK, lw=1.4, ls=(0, (4.0, 1.3, 1.0, 1.3)))
NZ_FX = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
# The bold mean line of a starting point also has its own dash pattern, so that no starting point is told by colour alone.
DASH = {ARM_STYLE["S2"]["color"]: "-", ARM_STYLE["S3"]["color"]: "-", VERMILION: (0, (1.0, 0.9))}
# 1 Dec 2026: S3 (from S2-ablation) now shares the ablation vermilion (its dark rust was the brown of the gravel-shelf
# group), so the mean of an ablation arm takes its dash pattern by arm, not by colour
ARM_DASH = {"S3f2d": (0, (3.2, 1.0)), "S2d": (0, (1.0, 0.9)), "S3d": (0, (1.0, 0.9))}
STAR = dict(ls="none", marker="*", ms=8.5, mec="white", mew=0.6, zorder=6)
THR = dict(color=INK, ls=(0, (1, 1.5)), lw=0.9)


MILLION = 1e6
#: 6 Dec 2026: tick spacing of the step axis (millions) by the step budget of the stage (millions)
STEP_TICK = {250: 50, 30: 5}
THR_LABEL = "Promotion threshold, {thr} %"   # the wording of Fig. "compute" (fig_paper_compute.legend_lines)


def tick_label(v: float) -> str:
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def seeds_of(A: dict, arm: str, budget: float):
    for s in A[arm]["seeds"].values():
        st, sr = np.array(s["grid_steps"], float), np.array(s["grid_success"], float)
        keep = st <= budget
        yield s, st, sr, keep


def draw(ax, R: dict, panel: dict) -> list:
    """One panel; returns the drawn points (steps in millions, success) for the legend check."""
    A = R["arms"]
    cur = panel["cur"]
    BLUE = ARM_STYLE[cur]["color"]      # the colour of the curriculum stage of this panel (the name is historical)
    budget = A[cur]["budget"]
    bm = budget / MILLION               # 6 Dec 2026: the axis is the steps of the stage in millions, to its step budget
    thr = R["threshold_captures"]
    thr_line = Line2D([], [], label=THR_LABEL.format(thr=thr), **THR)
    pts, legs = [], []
    ax.axhline(thr, zorder=3, **THR)
    mc = R["comparisons"]["mean_curves"][cur]
    xm = np.array(mc["steps"], float) / MILLION
    if panel["part"] == "curriculum":
        for s, st, sr, keep in seeds_of(A, cur, budget):
            ax.plot(st[keep] / MILLION, sr[keep], color=BLUE, lw=0.5, alpha=0.55, zorder=2)
            pts += list(zip(st[keep] / MILLION, sr[keep]))
            t = s["threshold_step"]
            if t is not None and t <= budget:
                ax.plot(t / MILLION, sr[list(st).index(t)], mfc=BLUE, **STAR)
        ax.plot(xm, mc["mean"], color=BLUE, lw=2.0, ls=DASH[BLUE], zorder=4, solid_capstyle="round")
        # 6 Dec 2026: no "Single seed" entry (the caption names the thin lines); the mean is named by its training path
        # THESIS: the entry of the mean breaks after the training path (the panel is narrower than in the paper); same words
        hs = [Line2D([], [], color=BLUE, lw=2.0, label=f"{path_label(cur)},\nfive-seed mean"),
              thr_line,
              Line2D([], [], mfc=BLUE, label="Promotion threshold reached", **STAR)]
        leg = ax.legend(handles=hs, loc="lower right", ncol=1, frameon=False, handlelength=2.2, columnspacing=1.0, handletextpad=0.5,
                        borderaxespad=0.3, labelspacing=0.3)
    else:
        ax.plot(xm, mc["mean"], color=BLUE, lw=2.0, ls=DASH[BLUE], zorder=4, solid_capstyle="round")
        pts += list(zip(xm, mc["mean"]))
        hs = [Line2D([], [], color=BLUE, lw=2.0, label=path_label(cur))]
        z = R.get("no_stage0", {}).get(panel["no_stage0"])
        if z and z["mean_curve"]["steps"]:
            xz = np.array(z["mean_curve"]["steps"], float) / MILLION
            ax.plot(xz, z["mean_curve"]["mean"], zorder=5, dash_capstyle="butt", path_effects=NZ_FX, **NZ_STYLE)
            pts += list(zip(xz, z["mean_curve"]["mean"]))
            hs.append(Line2D([], [], label=path_label(panel["no_stage0"]), **NZ_STYLE))
        for arm, col, name in panel["arms"]:
            assert A[arm]["budget"] == budget, (arm, "one step budget per panel")
            ma = R["comparisons"]["mean_curves"][arm]
            xm_a = np.array(ma["steps"], float) / MILLION
            ax.plot(xm_a, ma["mean"], color=col, lw=2.0, ls=ARM_DASH[arm], zorder=4, solid_capstyle="round")
            pts += list(zip(xm_a, ma["mean"]))
            hs.append(Line2D([], [], color=col, lw=2.0, ls=ARM_DASH[arm], label=name))
        # THESIS: the panel is narrower than in the paper, so the key is one column (paper: two), in the empty band between
        # the curriculum means and the means of the shorter paths. The same entries in the same order.
        leg = ax.legend(handles=hs, loc="upper left", bbox_to_anchor=panel["legend_at"], ncol=1, frameon=False, handlelength=2.2,
                        columnspacing=0.6, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.3)
        # the legend ends inside the axes
        ax.figure.canvas.draw()
        assert leg.get_window_extent().x1 <= ax.get_window_extent().x1, f"{panel['stage']}: the legend leaves the axes"
        ax.add_artist(leg)
        # 6 Dec 2026: the threshold is named in this panel too, as in Fig. "compute", in the empty band above it, where
        # the "Single seed" entry was (that entry is gone: the caption says that the thin lines are single seeds)
        legs.append(ax.legend(handles=[thr_line], loc="upper right", ncol=1, frameon=False, handlelength=2.2, handletextpad=0.5,
                              borderaxespad=0.3))
        ax.set_ylabel("Mean training success (%)")
    ax.set_xlim(0, bm)
    ax.set_ylim(0, 100)
    step = STEP_TICK.get(int(round(bm)), bm / 5)
    ax.set_xticks(np.arange(0, bm + 0.5 * step, step))
    ax.set_xticklabels([tick_label(v) for v in np.arange(0, bm + 0.5 * step, step)])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", color="#D9D9D9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Training steps (millions)")
    if panel["part"] == "curriculum":
        ax.set_ylabel("Training success (%)")
    # 1 Dec 2026: no top axis of steps in millions (it repeated the bottom axis; the step budgets are in Table "stages")
    # no drawn point inside a legend box
    ax.figure.canvas.draw()
    for lg in [leg] + legs:
        bb = lg.get_window_extent().transformed(ax.transData.inverted())
        hit = [(round(x, 1), y) for x, y in pts if bb.x0 <= x <= bb.x1 and min(bb.y0, bb.y1) <= y <= max(bb.y0, bb.y1)]
        assert not hit, f"{panel['stage']} {panel['part']}: drawn points under the legend {hit[:5]}"
        assert min(bb.y0, bb.y1) > thr or max(bb.y0, bb.y1) < thr, f"{panel['stage']} {panel['part']}: a legend lies on the threshold line"
    return pts


# 26 Nov 2026: sub-captions as short as possible; line styles and step budgets are in the caption and Table "stages"
CAPS = {"a": r"Stage~2, curriculum.",
        "b": r"Stage~2 (range-independent, nine sites).",      # 6 Dec 2026: the sub-captions of the paper
        "c": r"Stage~3, curriculum.",
        "d": r"Stage~3 (range-dependent, nine sites)."}


def panels_tex(sizes: dict) -> str:
    """The subfigures with their sub-captions (numbers through the macros of numbers_paper_budget.tex)."""
    out = ["% generated by experiments/paper_c/figures/fig_paper_budget.py; do not edit",
           "% rows: Stage 2 (curriculum; curriculum mean against the ablations), then Stage 3"]
    for row in (("a", "b"), ("c", "d")):
        for k in row:
            out += [rf"\begin{{subfigure}}[t]{{{sizes[k][0]:.2f}in}}\centering",
                    rf"  \includegraphics{{figures/generated/{NAME}_{k}.pdf}}",
                    rf"  \caption{{{CAPS[k]}}}\label{{fig:budget_{k}}}",
                    r"\end{subfigure}" + (r"\hfill" if k == row[0] else "")]
        out += ["", r"\smallskip" if row[0] == "a" else ""]
    return "\n".join(out) + "\n"


def main() -> int:
    apply_style()
    plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})  # 1 Dec 2026: all text at least 8 pt
    R = json.loads(DATA.read_text())
    # THESIS: taller axes and wider margins for the thesis lettering (paper: 0.10, 1.95, 0.43, 0.12; left 0.062, right 0.988,
    # wspace 0.2). The four panels have one size, so the row (b, d) of the chapter and the rows (a, b), (c, d) of the paper fit.
    top_in, ax_in, bot_in, gap_in = 0.10, 2.45, 0.45, 0.12
    W, H = TEXT_WIDTH_IN, 2 * (top_in + ax_in + bot_in) + gap_in
    fig = plt.figure(figsize=(W, H))
    axes = {}
    for r, row in enumerate((("a", "b"), ("c", "d"))):
        y0 = H - (r + 1) * (top_in + ax_in + bot_in) - r * gap_in + bot_in
        gs = fig.add_gridspec(1, 2, left=0.078, right=0.976, top=(y0 + ax_in) / H, bottom=y0 / H, wspace=0.30)
        for c, k in enumerate(row):
            axes[k] = fig.add_subplot(gs[0, c])
            draw(axes[k], R, PANELS[k])
    save(fig, NAME, exts=("pdf",))
    sizes = save_panels(fig, [(k, [axes[k]]) for k in "abcd"], NAME, exts=("pdf",))
    for row in (("a", "b"), ("c", "d"), ("b", "d")):   # THESIS: every row in use fits the text block
        assert sizes[row[0]][0] + sizes[row[1]][0] <= TEXT_WIDTH_IN - 0.02, (row, "the two panels of a row do not fit on one line")
    tex = OUT / f"{NAME}_panels.tex"
    tex.write_text(panels_tex(sizes))
    print("wrote", tex)
    thesis_shim.publish([f"{NAME}_{k}" for k in "bd"])   # THESIS: the paper (main_proposal.tex) and the chapter include b and d only
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
