#!/usr/bin/env python3
"""Change of capture and search time with the observed sound speed, five Stage 3 seeds.

The figure draws the five-seed block of that table (Stage 3 policies of seeds 42 to 46, trained with the true sound
speed observed) as paired changes, one row per site group and one marker per observed sound speed:
  (a) change in benchmark capture rate (%, a difference of percentages), mean over the five seeds of the paired
      difference of each policy on the same episodes, with the 95 % t interval over the seeds;
  (b) change in search time (%), the same construction on time_ratio_pct of paper_mismatch.py: the geometric mean of
      the paired time ratio of an episode, an episode without capture counted at 120 h. It is not a change of the
      median, so the axis no longer says "median" (26 Nov 2026).
Reference: the true sound speed c_true observed, for the forecast-sized estimate, the largest-error field and the site
median profile; the forecast-sized estimate, for the sound speed observations set to zero (the reference of the table's
mark and of the Grand Banks number in the text).
Filled marker: statistically significant (the test of the table's asterisk: t test over seeds, Holm over the four
site groups; the interval over all nine sites). Open marker: not significant.

  - the legend strip below the panels is gone; one legend sits inside panel (b), in the empty lower right, and names
    the four observed sound speeds, the marker (the mean), its two fills and the bar (95 % confidence interval);
  - the time axis runs to the whole interval of the largest change (observations set to zero at the Grand Banks), so
    no interval is cut and the "+224" edge label with its arrow is gone;
  - "points" is "%" on the capture axis, and the sub-captions say "change".

Reads output/paper_mismatch.json (seeds.s3.<comparison>.<group>, written by paper_mismatch.py; never run from here)
and asserts that each filled marker is a cell with an asterisk in \\pmmFiveSeedRows of numbers_paper_mismatch.tex and
each open one is not, and that every mean and interval lies inside the axis.
Writes figures/generated/paper_pmm_inputs.{pdf,png}, the panels paper_pmm_inputs_{a,b} and paper_pmm_inputs_panels.tex.
Run: python experiments/paper_c/figures/fig_paper_pmm_inputs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from style import INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402
import boxgroups  # noqa: E402

NAME = "paper_pmm_inputs"
DATA = PAPER_C / "output" / "paper_mismatch.json"
MACROS = OUT.parents[1] / "numbers_paper_mismatch.tex"
GROUPS = boxgroups.GROUPS
GROUP_LABEL = {"deep": "ATL3,\nNE Pacific,\nIndian Ocean", "grand_banks": "Grand Banks", "gravel": "Celtic Sea,\nNorth-west\nAustralia",
               "shallow": "North Sea,\nPersian Gulf,\nYellow Sea", "all": "All nine sites"}
# comparison of paper_mismatch.py, table row macro, legend text, colour (Okabe-Ito), marker
CONDS = [("Nominal", "pmmRowNominal", "Generated field", "#0072B2", "o"),
         ("Far", "pmmRowFar", "Largest-error field", "#D55E00", "D"),
         ("Median", "pmmRowMedian", "Site median profile", "#009E73", "s"),
         ("Zero", "pmmRowZero", "Set to zero", "#000000", "v")]
# 27 Nov 2026: "remove set to zero from figure 14 as it's so far out from the rest of the results it makes the rest
# unintelligible". The zero condition stays in Table "pmm_inputs" and the text; ["Nominal", "Far", "Median", "Zero"]
# restores it.
DRAWN = ["Nominal", "Far", "Median"]
CONDS = [c for c in CONDS if c[0] in DRAWN]
LANE_Y = [-0.30, -0.10, 0.10, 0.30]
# 26 Nov 2026: fixed limits that hold every interval (asserted in main), so nothing is cut and no value is printed at an edge
YLIM = {"a": (-10.0, 12.0), "b": (-15.0, 45.0)}             # without the zero condition (27 Nov 2026); (b) leaves room for the legend
YTICKS = {"a": [-10, -5, 0, 5, 10], "b": [-10, 0, 10, 20, 30, 40]}
STAT_GREY = "#5A5A5A"          # the handles that explain fill and bar: no series has this colour


def starred() -> dict:
    """{(row macro, column index): has an asterisk} from the five-seed rows of the table (ten columns)."""
    body = MACROS.read_text().split("\\newcommand{\\pmmFiveSeedRows}{%", 1)[1].split("\n}", 1)[0]
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("\\pmmRow"):
            continue
        cells = [c.strip() for c in line.rstrip("\\").rstrip().rstrip("\\").split("&")]
        row = cells[0].lstrip("\\")
        assert len(cells) == 11, (row, len(cells))
        for j, c in enumerate(cells[1:]):
            out[(row, j)] = "^{*}" in c
    return out


def main() -> int:
    R = json.loads(DATA.read_text())
    S = R["seeds"]["s3"]
    assert R["five_seed"]["seeds"] == [42, 43, 44, 45, 46]
    n_pol = len(R["five_seed"]["seeds"])
    stars = starred()
    apply_style()
    # 26 Nov 2026: grouped box plots by site group (boxgroups.py), as panel (b) of Fig. "sitespec". One box per observed
    # sound speed in each site group; its values are the paired changes of the five Stage 3 policies, one per seed.
    # Asterisk above a box: the mean change is statistically significant (the asterisk of the table).
    W = TEXT_WIDTH_IN
    left, gap, right, top, bot, ax_h = 0.50, 0.55, 0.04, 0.08, 0.44, 2.30
    a_w = b_w = (W - left - gap - right) / 2
    H = top + ax_h + bot
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([left / W, bot / H, a_w / W, ax_h / H])
    ax_b = fig.add_axes([(left + a_w + gap) / W, bot / H, b_w / W, ax_h / H])
    offs, bw = boxgroups.lanes(len(CONDS))
    drawn = {}
    for gi, g in enumerate(GROUPS):
        for (cmp_, row, label, col, mk), dx in zip(CONDS, offs):
            d = S[cmp_][g]
            assert d["n_seeds"] == n_pol and sorted(d["seeds"]) == [str(x) for x in R["five_seed"]["seeds"]], (cmp_, g)
            for key, short, ax, j in (("a", "d_capture", ax_a, 2 * gi), ("b", "time_ratio_pct", ax_b, 2 * gi + 1)):
                v = [d["seeds"][sd][short] for sd in sorted(d["seeds"])]
                assert abs(sum(v) / len(v) - d[f"{short}_mean"]) < 1e-9, (cmp_, g, short)
                sig = bool(d[f"{short}_sig"])
                assert sig == stars[(row, j)], (cmp_, g, short, sig, stars[(row, j)])
                y0, y1 = YLIM[key]
                assert y0 < min(v) and max(v) < y1, f"{cmp_} {g} {short}: {min(v):.1f} to {max(v):.1f} leaves the axis {y0:g} to {y1:g}"
                st = boxgroups.draw_box(ax, v, gi + dx, bw, col)
                if sig:
                    ax.annotate("*", xy=(gi + dx, st["max"]), xytext=(0, 1.0), textcoords="offset points", ha="center", va="bottom",
                                fontsize=10, color=INK, zorder=6)
                drawn[f"{g}|{cmp_}|{short}"] = {**st, "significant": sig, "mean_lo": d[f"{short}_mean_lo"], "mean_hi": d[f"{short}_mean_hi"]}
    for ax, key in ((ax_a, "a"), (ax_b, "b")):
        boxgroups.group_axis(ax, GROUPS)
        ax.axhline(0.0, color=INK, lw=0.7, zorder=1)
        ax.set_ylim(*YLIM[key])
        ax.set_yticks(YTICKS[key])
    ax_a.set_ylabel("Change in benchmark success\nrate (percentage points)", labelpad=2)
    ax_b.set_ylabel("Change in search time (%)", labelpad=2)

    # one legend inside panel (b), upper right, above every box (asserted below)
    hs = [boxgroups.handle(c, lab) for _, _, lab, c, _ in CONDS]
    hs += [Line2D([], [], ls="none", marker="$*$", ms=6, color=INK, label="Mean change statistically\nsignificant")]
    leg = ax_b.legend(handles=hs, title="Observed sound speed", loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, frameon=True,
                      facecolor="white", edgecolor="none", framealpha=1.0, handlelength=1.3, handletextpad=0.5, labelspacing=0.28,
                      borderpad=0.25, borderaxespad=0.0)
    leg._legend_box.align = "left"      # the title starts at the handles, not centred over them
    leg.set_zorder(6)
    # redraw2 (20 Dec 2026): panel (a) stands alone as a subfigure, so it names the three box colours too, in the
    # empty upper left of the panel, above every box (asserted below)
    leg_a = ax_a.legend(handles=[boxgroups.handle(c, lab) for _, _, lab, c, _ in CONDS], loc="upper left",
                        bbox_to_anchor=(0.0, 1.0), ncol=1, frameon=True, facecolor="white", edgecolor="none",
                        framealpha=1.0, handlelength=1.3, handletextpad=0.4, columnspacing=0.9, borderpad=0.25,
                        borderaxespad=0.0)
    leg_a.set_zorder(6)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(ax_b.transData.inverted())
    bba = leg_a.get_window_extent().transformed(ax_a.transData.inverted())
    for k, v in drawn.items():          # the legend of panel (a) must stay clear of every box of panel (a)
        g, cmp_, short = k.split("|")
        if short != "d_capture":
            continue
        x = GROUPS.index(g) + offs[[c[0] for c in CONDS].index(cmp_)]
        assert not (bba.x0 < x + bw / 2 and x - bw / 2 < bba.x1 and v["max"] + 0.6 > bba.y0), f"the legend of (a) covers {k}"
    for k, v in drawn.items():          # the legend must stay clear of every box of panel (b)
        g, cmp_, short = k.split("|")
        if short != "time_ratio_pct":
            continue
        x = GROUPS.index(g) + offs[[c[0] for c in CONDS].index(cmp_)]
        assert not (x + bw / 2 > bb.x0 and v["max"] + 12.0 > bb.y0), f"the legend covers {k}: box to {v['max']:.0f} at x {x:.2f}"
    save(fig, NAME, exts=("pdf", "png"))
    sizes = save_panels(fig, [("a", [ax_a]), ("b", [ax_b])], NAME, pad_pt=3.0)
    assert sizes["a"][0] + sizes["b"][0] <= W, sizes
    caps = {"a": "Change in benchmark success rate.", "b": "Change in search time."}
    tex = ["% Generated by experiments/paper_c/figures/fig_paper_pmm_inputs.py; do not edit by hand."]
    for k, end in (("a", "\\hfill"), ("b", "")):
        tex += [f"\\begin{{subfigure}}[t]{{{sizes[k][0]:.2f}in}}\\centering",
                f"  \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}",
                f"  \\caption{{{caps[k]}}}\\label{{fig:pmm_inputs_{k}}}",
                f"\\end{{subfigure}}{end}"]
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({"source": str(DATA), "seeds": R["five_seed"]["seeds"], "drawn": drawn}, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex", {k: round(v[0], 2) for k, v in sizes.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
