"""Training curves at each site alone, and nine-site training by start site (Paper C, Fig. "sitecurves"; 21 Nov 2026).

Figure "sitecurves", panels a to i, one per site (ATL3, NE Pacific, Indian Ocean; Grand Banks, Celtic Sea, North-west
Australia; North Sea, Persian Gulf, Yellow Sea): training success (%, 100 evaluation episodes per point, in the
acoustic setting of each stage) against the recorded training time of the single-site chain on one logarithmic hour
axis shared by the nine panels. Per seed (three per site), from the chain with Stage 0 at the site depth:
  blue line        Stage 1 at the site (range-independent): running mean of the last RUN_EVALS evaluations of that seed
                   (the first points: the evaluations available). RUN_EVALS is the window of paper_budget.py (pgWinEvals);
  dark blue line   single-site Stage 3 (range-dependent), the same running mean;
  star             at the threshold line, at the training time of the evaluation at which the promotion threshold was
                   reached on that seed (Stage 1: the last evaluation of the stage, flag at_threshold; Stage 3: the
                   stored threshold_step), in the colour of the stage; the stars of the three seeds are set one above
                   the other (STAR_STEP) so that seeds promoted at one time can be counted. Until 26 Nov 2026 the star
                   stood at the single-evaluation value, above the end of a running-mean line and in two runs below
                   the threshold line. No star: the threshold was not reached;
  dotted line      the promotion threshold (79 captures of 100; the number is on the axis, not in the legend).
The running mean is a drawing aid: it is computed here, drawn, and written nowhere; no macro uses it.
No longer drawn (26 Nov 2026): the Stage 0 curves (spherical spreading; they do not depend on the acoustics of the site;
the hour axis still counts from the start of Stage 0, said in the caption), the single evaluations beneath the running
means, and the three-seed Stage 3 mean (three seed lines are the whole sample). All remain in the JSON. Since
25 Nov 2026 the Stage 1 runs after Stage 0 in the homogeneous 3900 m domain are not drawn either.
The legend is inside panel (a); there is no legend strip.

Figure "startsite" (Test B), one column, panels a (range-independent arm, cur5_s4bf1x) above b (range-dependent arm,
cur5_s3f1x): nine-site training success at the largest step common to all compared runs, one marker per seed. Rows:
the curriculum stage in the same environment (Stage 4B or Stage 3, started from ATL3 through Stage 2), then the eight
sites of the single-site Stage 1 the run started from (filled: that Stage 1 ended at promotion; open: at the step
budget), then training from random initialisation (S2-ablation or S3-ablation; crosses). Until 26 Nov 2026 the two
references were tinted and hatched bands from the lowest to the highest seed with a five-entry legend strip; they are
rows now, drawn as the sites are (their three seeds), so one thing is drawn throughout and the legend (two entries,
inside panel a) only tells the filled from the open marker. The mean tick of each site is no longer drawn (no number of
the text is a per-site mean; the group means of the text are macros).

Every drawn value comes from output/paper_sitecurves.json (paper_sitecurves.py; run that first). Nothing is extrapolated
and no training record is read here: paper_budget is imported for its window and threshold rule only.
Writes  figures/generated/paper_sitecurves.{pdf,png}, the panels paper_sitecurves_{a..i}.{pdf,png} and
        paper_sitecurves_panels.tex; paper_startsite.{pdf,png}, the panels paper_startsite_{a,b}.{pdf,png} and
        paper_startsite_panels.tex, in the manuscript folder.
Run     python experiments/paper_c/figures/fig_paper_sitecurves.py        (no arguments)
"""
from __future__ import annotations

import json
import statistics as S
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from style import COLUMN_WIDTH_IN, INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

import paper_budget as B  # noqa: E402   (the level rule and the threshold; importing runs nothing)
import paper_records as R  # noqa: E402

NAME = "paper_sitecurves"
NAME2 = "paper_startsite"                     # the start-site test, a figure of its own (22 Nov 2026)
IN_JSON = PAPER_C / "output" / "paper_sitecurves.json"
BLUE = "#0072B2"                              # range-independent stages of the curriculum in Fig. "budget" and Fig. "compute"
DARK = "#003A5C"                              # range-dependent single-site Stage 3 (the saturated, heavier treatment)
DOT = (0, (1, 1.5))
LETTERS = "abcdefghi"
RUN_EVALS = B.WINDOW                          # running mean: the evaluations per level of paper_budget.py (pgWinEvals)
SEED_LINE = dict(lw=0.9, alpha=0.9, solid_capstyle="round")
# 1 Dec 2026: Stage 1 and Stage 3 differ in line style as well as shade; the stars sit on the threshold line (they mark
# a time only); every panel carries hour-axis numbers; the legend says that a line is a running mean and a star a single
# evaluation, since promotion is judged on single evaluations.
STAGE1_LINE = dict(SEED_LINE, ls=(0, (3.0, 1.2)), dash_capstyle="butt")
STAGE3_LINE = dict(SEED_LINE, lw=1.1)
STAR = dict(ls="none", marker="*", ms=6.5, mec="white", mew=0.4)
STAR_STEP = 0.0                               # % between the stars of the three seeds: 0 since 1 Dec 2026, every star on the threshold line
GROUP_RULE = "#C8C8C8"


def running_mean(v: list, n: int = RUN_EVALS) -> list:
    """Mean of the last n consecutive evaluations at each evaluation; the first points use the evaluations available."""
    return [S.mean(v[max(0, i + 1 - n):i + 1]) for i in range(len(v))]


def draw_site(ax, D: dict, thr: int, xlim: tuple, left: bool, bottom: bool) -> dict:
    """One site: per seed, the running mean of Stage 1 and of Stage 3, and a star on the threshold line at the time
    the promotion threshold was reached. Returns the number of seeds at the threshold per stage (for the report)."""
    ax.axhline(thr, color=INK, ls=DOT, lw=0.9, zorder=3)
    reached = {"stage1": 0, "stage3": 0, "seeds": 0}
    runs = sorted(D["site_depth"], key=lambda r: r["seed"])
    assert len(runs) == 3, len(runs)
    for k, r in enumerate(runs):
        reached["seeds"] += 1
        # The star marks a time, not a success value: it sits at the threshold line, the first seed just above it, the
        # second on it and the third just below, so that seeds that reached the threshold at one time can be counted.
        y_star = thr + STAR_STEP * (1 - k)
        c1 = r["stage1_curve"]
        ax.plot(c1["hours"], running_mean(c1["success"]), color=BLUE, zorder=4, **STAGE1_LINE)
        if r["at_threshold"]:                       # Stage 1 ended at the evaluation at which promotion was reached
            ax.plot(c1["hours"][-1], y_star, mfc=BLUE, zorder=8, **STAR)
            reached["stage1"] += 1
        if "stage3" in r:
            c3 = r["stage3"]["curve"]
            ax.plot(c3["hours"], running_mean(c3["success"]), color=DARK, zorder=5, **STAGE3_LINE)
            st = r["stage3"]["threshold_step"]
            if st is not None:
                ax.plot(c3["hours"][c3["steps"].index(st)], y_star, mfc=DARK, zorder=8, **STAR)
                reached["stage3"] += 1
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if xlim[0] <= t <= xlim[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xticks([k * d for d in (1, 10, 100) for k in range(2, 10) if xlim[0] <= k * d <= xlim[1] and k * d not in ticks], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.grid(axis="x", color="#D9D9D9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    # 23 Nov 2026: shared axes; tick labels only on the left column (y) and the bottom row (x)
    ax.tick_params(axis="y", labelleft=left)
    ax.tick_params(axis="x", which="major", labelbottom=True)       # 1 Dec 2026: hour numbers on every panel
    if bottom:
        ax.set_xlabel("Cumulative training time (h)")
    if left:
        ax.set_ylabel("Training success (%)")
    return reached


def legend_handles() -> tuple[list, list]:
    """The legend of panel (a): what a line is, the threshold, and the star (one per seed, in the colour of its stage)."""
    star = {k: v for k, v in STAR.items()}
    hs = [Line2D([], [], color=BLUE, **STAGE1_LINE), Line2D([], [], color=DARK, **STAGE3_LINE),
          Line2D([], [], color=INK, ls=DOT, lw=0.9),
          (Line2D([], [], mfc=BLUE, **star), Line2D([], [], mfc=DARK, **star))]
    n = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}[RUN_EVALS]
    return hs, [f"Stage 1, one seed, mean of\n{n} evaluations", f"Stage 3, one seed, mean of\n{n} evaluations", "Promotion threshold",
                "Threshold reached in a\nsingle evaluation"]


LEG_ROWS = 3.4                                # rows of panel (a) above the first row, for its three-entry legend


def draw_start_sites(ax, E: dict, curriculum: str, random_init: str, sites: list, groups: dict, legend: bool, random_label: str) -> None:
    """Nine-site training success at the common step, one marker per seed. Rows from the top: the curriculum stage
    (from ATL3 through Stage 2), the eight start sites in their site groups, training from random initialisation."""
    rows = [("Curriculum", sorted(E["references"][curriculum]["level_by_seed"].items()), "ref")]
    for site in sites:
        rows.append((R.SITE_NAMES[site], [(sd, v) for sd, v in sorted(E["by_site"][site]["seeds"].items())], site))
    # 1 Dec 2026: the random-initialisation row names the run it is (S2-ablation with c_true observed in (a),
    # S3-ablation in (b)); the cross is in the legend of (a)
    rows.append((random_label, sorted(E["references"][random_init]["level_by_seed"].items()), "random"))
    group_of = {s: g for g, ss in groups.items() for s in ss}
    y, ys, rules, prev = 0.0, [], [], None
    for name, _, kind in rows:
        block = group_of.get(kind, kind)
        if prev is not None and block != prev:
            major = "ref" in (block, prev) or "random" in (block, prev)
            y += 0.45 if major else 0.0
            rules.append((y - (0.5 + 0.225 if major else 0.5), major))
        ys.append(y)
        y += 1.0
        prev = block
    for (name, seeds, kind), yy in zip(rows, ys):
        assert len(seeds) == 3, (name, len(seeds))
        for k, (seed, v) in enumerate(seeds):
            yk = yy + 0.2 * (k - 1)                 # the three seeds side by side in the row, so equal values stay visible
            if kind == "random":
                ax.plot(v, yk, ls="none", marker="x", ms=4.4, mew=1.1, color=INK, zorder=5)
            elif kind == "ref":
                ax.plot(v, yk, ls="none", marker="o", ms=4.2, mew=1.0, mec=INK, mfc=INK, zorder=5)
            else:
                ax.plot(v["level_at_common_step"], yk, ls="none", marker="o", ms=4.2, mew=1.0, mec=INK,
                        mfc=INK if v["start_at_promotion"] else "white", zorder=5)
    for yr, major in rules:
        ax.axhline(yr, color=INK if major else GROUP_RULE, lw=0.6 if major else 0.5, zorder=1)
    top = -0.75 - (LEG_ROWS if legend else 0.0)          # room inside the frame, above the first row, for the legend of panel (a)
    ax.set_ylim(ys[-1] + 0.75, top)
    ax.set_yticks(ys)
    ax.set_yticklabels([name for name, _, _ in rows])
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", color="#D9D9D9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Nine-site training success (%)")
    # what a site name means on this axis: the site of the Stage 1 the nine-site training started from
    site_ys = [yy for (_, _, kind), yy in zip(rows, ys) if kind not in ("ref", "random")]
    ax.annotate("Site of Stage 1", xy=(0.0, 0.5 * (site_ys[0] + site_ys[-1])), xycoords=("axes fraction", "data"),
                xytext=(-86, 0), textcoords="offset points", rotation=90, ha="center", va="center", fontsize=8, color=INK)
    if legend:
        hs = [Line2D([], [], ls="none", marker="o", ms=4.2, mew=1.0, mec=INK, mfc=INK, label="Stage 1 ended at promotion"),
              Line2D([], [], ls="none", marker="o", ms=4.2, mew=1.0, mec=INK, mfc="white", label="Stage 1 ended at the step budget"),
              Line2D([], [], ls="none", marker="x", ms=4.4, mew=1.1, color=INK, label="Random initialisation")]
        ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, frameon=False, handlelength=1.0, handletextpad=0.4,
                  borderaxespad=0.25, labelspacing=0.25)


def panels_tex(sizes: dict, J: dict) -> str:
    lines = ["% generated by experiments/paper_c/figures/fig_paper_sitecurves.py; do not edit"]
    for row in range(3):
        for col in range(3):
            k = 3 * row + col
            site = J["sites"][k]
            lines += [rf"\begin{{subfigure}}[t]{{{sizes[LETTERS[k]][0]:.3f}in}}\centering",
                      rf"  \includegraphics{{figures/generated/{NAME}_{LETTERS[k]}.pdf}}",
                      rf"  \caption{{{R.SITE_NAMES[site]}.}}\label{{fig:sitecurves_{LETTERS[k]}}}",
                      r"\end{subfigure}" + (r"\hfill" if col < 2 else "") + ("%" if row == 2 and col == 2 else "")]
        lines += ["", r"\smallskip"] if row < 2 else [""]
    # the "%" after the last subfigure: without it the end of this file and the end of the \input line give two spaces,
    # of which \par removes one, and the centred last row sits half a space to the left of the rows above
    return "\n".join(lines)


def startsite_tex(sizes: dict) -> str:
    """The start-site test as a figure of its own (22 Nov 2026: cited in Section VI-A, before the nine site panels):
    one subfigure per arm, stacked, each with its own sub-caption. 26 Nov 2026: the step at which success is read is
    named in the main caption (macros pscBRiCommonM and pscBRdCommonM), not typed into the sub-captions."""
    caps = {"a": r"Range-independent model, as in Stage~4B.",     # 1 Dec 2026: never the adjective as a noun
            "b": r"Range-dependent model, as in Stage~3."}
    lines = ["% generated by experiments/paper_c/figures/fig_paper_sitecurves.py; do not edit"]
    for k in "ab":
        lines += [rf"\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\centering",
                  rf"  \includegraphics{{figures/generated/{NAME2}_{k}.pdf}}",
                  rf"  \caption{{{caps[k]}}}\label{{fig:startsite_{k}}}",
                  r"\end{subfigure}" + ("%" if k == "b" else ""), ""] + ([r"\smallskip"] if k == "a" else [])
    return "\n".join(lines)                       # "%": as in panels_tex, so that (b) is centred exactly under (a)


def main() -> int:
    if not IN_JSON.exists():
        raise SystemExit(f"{IN_JSON} is absent: run paper_sitecurves.py first; nothing written")
    J = json.loads(IN_JSON.read_text())
    apply_style()
    thr = B.wilson_captures(0.7, 100)
    sites = J["sites"]
    drawn = [h for s in sites for r in J["single_site"][s]["site_depth"]
             for c in [r["stage1_curve"]] + ([r["stage3"]["curve"]] if "stage3" in r else []) for h in c["hours"]]
    xlim = (min(drawn) / 1.15, max(drawn) * 1.12)

    # ---- nine site panels; the legend inside panel (a)
    # --------------------------------------------------------------------- 25 Nov 2026: taller panels, one chain. 26
    # Nov 2026: no legend strip above.
    W, H, top_in = TEXT_WIDTH_IN, 5.60, 0.05
    fig = plt.figure(figsize=(W, H))
    # shared axes (23 Nov 2026): the inner panels carry no tick labels, so the gaps between panels are narrow
    gs = fig.add_gridspec(3, 3, left=0.090, right=0.990, top=1 - top_in / H, bottom=0.40 / H, wspace=0.05, hspace=0.17)
    axes, reached = [], {}
    for k, site in enumerate(sites):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        reached[site] = draw_site(ax, J["single_site"][site], thr, xlim, left=(k % 3 == 0), bottom=(k >= 6))   # hour-axis label on the bottom row only
        axes.append(ax)
    hs, labs = legend_handles()
    axes[0].legend(hs, labs, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="lower right", frameon=False,
                   handlelength=2.0, handletextpad=0.5, borderaxespad=0.5, labelspacing=0.3)
    save(fig, NAME, exts=("pdf", "png"))
    # Every panel is saved as its cell of the grid: the union of the tight boxes of its column (width) and of its row
    # (height), so the nine subfigures have equal widths per column and equal heights per row, and the axes line up
    # when LaTeX sets them side by side.
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r_ = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tb = [Bbox.union([ax.get_tightbbox(r_)] + [lab.get_window_extent(r_) for lab in (ax.xaxis.label, ax.yaxis.label) if lab.get_text()]).transformed(inv)
          for ax in axes]
    cols = [(min(tb[k].x0 for k in range(c, 9, 3)), max(tb[k].x1 for k in range(c, 9, 3))) for c in range(3)]
    rows = [(min(tb[k].y0 for k in range(3 * q, 3 * q + 3)), max(tb[k].y1 for k in range(3 * q, 3 * q + 3))) for q in range(3)]
    cells = [fig.add_artist(Rectangle((cols[k % 3][0], rows[k // 3][0]), cols[k % 3][1] - cols[k % 3][0], rows[k // 3][1] - rows[k // 3][0],
                                      transform=fig.transFigure, fill=False, ec="none", lw=0)) for k in range(9)]
    sizes = save_panels(fig, [(LETTERS[k], [axes[k], cells[k]]) for k in range(9)], NAME)
    for row in range(3):
        assert sum(sizes[LETTERS[3 * row + c]][0] for c in range(3)) <= TEXT_WIDTH_IN - 0.02, "a row of panels does not fit the text width"

    # ---- Test B: nine-site training by start site, a figure of its own in one column ----------------------------------------
    # 22 Nov 2026: one column (COLUMN_WIDTH_IN), the range-independent arm (a) above the range-dependent arm (b), each
    # with the row names and its own success axis. 26 Nov 2026: the references are rows, the legend is inside panel (a).
    other = [s for s in sites if s != "atl3"]
    groups = {g: [s for s in ss if s != "atl3"] for g, ss in J["groups"].items()}
    rd, ri = J["test_b"]["rd"], J["test_b"]["ri"]
    row_in, leg_rows = 0.158, LEG_ROWS
    n_rows = len(other) + 2 + 2 * 0.45 + 2 * 0.75 - 1.0
    W2, ax_b, ax_a, gap_h, bot_h, top_h = COLUMN_WIDTH_IN, row_in * n_rows, row_in * (n_rows + leg_rows), 0.52, 0.40, 0.04
    H2 = top_h + ax_a + gap_h + ax_b + bot_h
    fig2 = plt.figure(figsize=(W2, H2))
    left2, right2 = 1.40 / W2, 1 - 0.13 / W2
    ax_l = fig2.add_axes([left2, (bot_h + ax_b + gap_h) / H2, right2 - left2, ax_a / H2])
    ax_r = fig2.add_axes([left2, bot_h / H2, right2 - left2, ax_b / H2])
    draw_start_sites(ax_l, ri, "stage4b", "stage2d", other, groups, legend=True, random_label="Stage 2 only, $c_{\\mathrm{true}}$ observed")   # 6 Dec 2026: path label, not "ablation"
    draw_start_sites(ax_r, rd, "stage3", "stage3d", other, groups, legend=False, random_label="Stage 3 only")
    fig2.canvas.draw()
    save(fig2, NAME2, exts=("pdf", "png"))
    # both panels are saved over one horizontal extent (the union of their tight boxes), so the two axes line up when
    # LaTeX centres the stacked subfigures
    r2 = fig2.canvas.get_renderer()
    inv2 = fig2.transFigure.inverted()
    tb2 = [ax.get_tightbbox(r2).transformed(inv2) for ax in (ax_l, ax_r)]
    x0, x1 = min(b.x0 for b in tb2), max(b.x1 for b in tb2)
    cells2 = [fig2.add_artist(Rectangle((x0, b.y0), x1 - x0, b.y1 - b.y0, transform=fig2.transFigure, fill=False, ec="none", lw=0)) for b in tb2]
    sizes2 = save_panels(fig2, [("a", [ax_l, cells2[0]]), ("b", [ax_r, cells2[1]])], NAME2)
    assert all(v[0] <= COLUMN_WIDTH_IN + 0.01 for v in sizes2.values()), "a start-site panel is wider than one column"
    tex2 = OUT / f"{NAME2}_panels.tex"
    tex2.write_text(startsite_tex(sizes2))
    print("wrote", tex2)

    tex = OUT / f"{NAME}_panels.tex"
    tex.write_text(panels_tex(sizes, J))
    print("wrote", tex)
    print(f"  hour axis {xlim[0]:.3f} to {xlim[1]:.1f} h (first Stage 1 evaluation to last Stage 3 evaluation drawn); threshold {thr} %")
    for s in sites:
        q = reached[s]
        print(f"  {s:13s} promotion threshold reached: Stage 1 on {q['stage1']} of {q['seeds']} seeds, Stage 3 on {q['stage3']} of {q['seeds']}")
    print(f"  start-site test: success read at {ri['common_step'] / 1e6:.0f} M steps (range-independent, budget {ri['budget'] / 1e6:.0f} M) and "
          f"{rd['common_step'] / 1e6:.0f} M steps (range-dependent, budget {rd['budget'] / 1e6:.0f} M)")
    # the legend strips of the figures before 26 Nov 2026 are no longer written or included: remove the stale files
    for stale in (f"{NAME}_legend", f"{NAME2}_legend"):
        for ext in ("pdf", "png"):
            f = OUT / f"{stale}.{ext}"
            if f.exists():
                f.unlink()
                print("removed stale", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
