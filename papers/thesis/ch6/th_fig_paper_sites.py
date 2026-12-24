"""Dependence of the benchmark result on the site (Paper C revision of 20 Nov 2026, Fig. "sitedep").

(a) Per site, the share of steps of the generalised policies (one policy for nine sites) in three ranges of
    signal-to-noise ratio: at or below the 10 dB detection threshold, a detection below the 30 dB limit of the policy
    input, and at or above that limit.
(b) Per site, the benchmark capture rate of each generalised policy, of the correlated random walk and of the spiral.
(c) Yellow Sea: signal-to-noise ratio against range from the source for paths that lie over sand and over clay
    (median and interquartile range per range bin; bins with under 50 steps are not drawn).
(d) North Sea, Persian Gulf and Yellow Sea: share of the domain within the 3 km capture radius of the track against
    elapsed time, in episodes without capture up to that time (mean over the three sites; band: range over the
    policies; a reference curve ends where fewer than five episodes per site remain).

Revision of 25 Nov 2026: (b) draws per site the mean over the multi-site policies with a bar from the 5th to the
95th percentile (numpy linear percentiles of the stored per-policy capture rates) in place of one marker per policy,
and no site names (the rows of (a), beside it); its legend is inside the axes.
(c) draws the median lines without markers. (d) draws the mean over the policies and the correlated random walk; the
range band over the policies (minimum to maximum) and the lawnmower curve are no longer drawn. The 30 dB limit is named
the observation limit (the policy inputs are observations). Nothing that the manuscript cites is removed.

(a) no legend block above the axes and no hatching: each of the three ranges is named once, in words, inside a bar
    segment of its colour (the site at which that range holds most steps). The ranges are named by the
    detection threshold and the observation limit, not by their values in dB (design values of Table "design").
(b) carries its own site names (it no longer reads "sites as in (a)"); the spiral is no longer drawn (capture of 98 to
    100 % at every site, in Table "benchmark" and Fig. "benchmark" by site group), leaving the multi-site policies
    against the correlated random walk.
(c) legend: the sediment along the path in words, under the title "Median and interquartile range" (the stored bins of
    output/paper_sites.json hold the quartiles only, so the 5th and 95th percentiles of (b) cannot be drawn here).
(d) the last hours, in which the battery depletion risk rises, are shaded and named in words in the panel; the axis
    names the capture radius in words. The hour and the radius are read from the design block of the JSON.

Revision of 1 Dec 2026: (a), (b) and (d) draw the multi-site policies of Stage 3, Stage 4A and Stage 4B separately,
read from output/paper_sites_bystage.json (paper_sites_bystage.py); Stage 2 is no longer drawn. (a) is three columns
of bars, one per stage; (b) gives per site one row per stage, each seed as a small dot and the mean over the seeds
as the stage marker;
(d) one curve per stage. Stage colours and markers are those of Fig. "benchmark" and Fig. "compute" (ARM_STYLE, with the
up-pointing triangle for Stage 4B); the random walk takes an open grey circle.

Revision of 7 Dec 2026: (d) no longer shades or names the final hours of rising battery depletion risk, as Fig.
"benchmark" no longer does.

Sites are rows in (a) and (b), in the four groups of the paper; each carries its site names. The three ranges of (a)
are a light grey, a mid blue and a dark blue, apart in a greyscale print. Plotting only: every number is read from
output/paper_sites.json, written by paper_sites.py. Writes figures/generated/paper_sites.{pdf,png}, the panels
paper_sites_{a,b,c,d}.{pdf,png} and paper_sites_panels.tex (the subfigures with their sub-captions).
"""
from __future__ import annotations

import thesis_shim  # THESIS: output redirect, thesis widths and lettering; import first

import json
import sys
from pathlib import Path

sys.path.insert(0, str((thesis_shim.FIGS / "fig_paper_sites.py").resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from style import INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402
from cur5_common import ARM_STYLE, CRW_COLOR, CRW_DASH  # noqa: E402

NAME = "paper_sites"
DATA = PAPER_C / "output" / "paper_sites.json"
BYSTAGE = PAPER_C / "output" / "paper_sites_bystage.json"
# stage of the curriculum: key in BYSTAGE, name, colour and marker (Fig. "benchmark": Stage 4B the up-pointing triangle)
# 6 Dec 2026: Stage 4A -> Stage 3B, Stage 4B -> Stage 2B; marker shapes now mean the site group (regime) across the
# paper (o, s, ^, D), so the stages here take shapes no group uses
STAGES = [("s2", "Stage 2", ARM_STYLE["S2"]["color"], "v"), ("s3", "Stage 3", ARM_STYLE["S3"]["color"], "X"), ("s4a", "Stage 3B", ARM_STYLE["S4a"]["color"], "P"),
          ("s4b", "Stage 2B", ARM_STYLE["S4b"]["color"], "h")]
OFFSET = {"s2": -0.30, "s3": -0.10, "s4a": 0.10, "s4b": 0.30}   # 1 Dec 2026: Stage 2 added           # row offset of each stage within a site in (b)
SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
LABEL = {"atl3": "ATL3", "ne_pacific": "NE Pacific", "indian_ocean": "Indian Ocean", "grand_banks": "Grand Banks",
         "celtic_sea": "Celtic Sea", "nw_australia": "North-west\nAustralia", "north_sea": "North Sea", "yellow_sea": "Yellow Sea",
         "persian_gulf": "Persian Gulf"}
ROW = dict(zip(SITES, [0.0, 1.0, 2.0, 3.45, 4.9, 5.9, 7.35, 8.35, 9.35]))     # a gap between the four groups of sites
STEP_H = 500.0 / 3600.0

C_NONE, C_DET, C_CLIP = "#D9D9D9", "#56B4E9", "#0B3C5D"      # below the threshold, detection, at the observation limit
C_WALK = CRW_COLOR   # 1 Dec 2026: the walk of every figure (cur5_common.py)
C_SAND, C_CLAY = "#B8860B", "#5B3A29"
# the three ranges of (a): key of the JSON, fill, name written inside a bar segment, colour of that text
RANGES = [("below_threshold_pct", C_NONE, "Below the detection threshold", INK),
          ("detection_below_clip_pct", C_DET, "Detection, below the observation limit", INK),
          ("at_clip_pct", C_CLIP, "At or above the observation limit", "white")]
# 1 Dec 2026: the class names stood inside the bars of three different sites and read as remarks on those sites; they
# now form a legend above (a). The third class is named as counted: at or above the 30 dB limit.


def panel_rows(ax) -> None:
    ax.set_ylim(max(ROW.values()) + 0.6, -0.6)
    ax.set_yticks([ROW[s] for s in SITES])
    ax.set_yticklabels([LABEL[s] for s in SITES])
    for y in (2.725, 4.175, 6.625):
        ax.axhline(y, color="#BBBBBB", lw=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main() -> int:
    apply_style()
    D = json.loads(DATA.read_text())
    S, G, C = D["sites"], D["groups"], D["contrasts"]

    B = json.loads(BYSTAGE.read_text())["arms"]
    W, H = TEXT_WIDTH_IN, 5.54   # THESIS: top row 0.20 in taller (was 5.34)
    #       # above the top row: the legend of (a) and the stage names of its columns
    fig = plt.figure(figsize=(W, H))
    # top row (in): site names, panel (a), a gap, site names, panel (b)
    names_in, gap_in, right_in = 0.70, 0.14, 0.11   # THESIS: names 0.70 in (North-west Australia on two lines)
    w_a = (W - 0.04 - 2 * names_in - gap_in - right_in) / 2.0
    top = fig.add_gridspec(1, 2, left=(0.04 + names_in) / W, right=1 - right_in / W, top=1 - 0.74 / H, bottom=1 - 3.00 / H,
                           wspace=(gap_in + names_in) / w_a, width_ratios=[1.0, 1.0])
    bot = fig.add_gridspec(1, 2, left=0.088, right=0.985, top=1 - 3.62 / H, bottom=0.40 / H, wspace=0.36)

    # ---------------------------------------------------------------- (a) signal-to-noise ratio at the vehicle
    sub_a = top[0, 0].subgridspec(1, len(STAGES), wspace=0.22)
    axs_a = [fig.add_subplot(sub_a[0, k]) for k in range(len(STAGES))]
    for k, (ax, (arm, name, _, _)) in enumerate(zip(axs_a, STAGES)):
        for s in SITES:
            e = B[arm]["sites"][s]
            left = 0.0
            for key, col, _, _ in RANGES:
                v = e[key]
                ax.barh(ROW[s], v, left=left, height=0.72, color=col, edgecolor="white", linewidth=0.4, zorder=2)
                left += v
            assert abs(left - 100.0) < 1e-6, (arm, s, left, "the three ranges do not sum to every step")
        panel_rows(ax)
        if k:
            ax.set_yticklabels([])
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 100]); ax.set_xticks([50], minor=True)
        for lab_, ha_ in zip(ax.get_xticklabels(), ("left", "right")):   # THESIS: the end labels turned inwards (narrow columns)
            lab_.set_ha(ha_)
        ax.set_title(name.replace(" ", "\n"), pad=3, linespacing=1.0)   # THESIS: two lines (narrow columns)
    axs_a[len(STAGES) // 2].set_xlabel("Share of steps (%)")
    ax_a = axs_a[0]
    fig.canvas.draw()
    t_top = max(a.title.get_window_extent().y1 for a in axs_a)
    y_leg = (t_top - ax_a.get_window_extent().y0) / ax_a.get_window_extent().height
    w_all = (axs_a[-1].get_window_extent().x1 - ax_a.get_window_extent().x0) / ax_a.get_window_extent().width
    leg_a = ax_a.legend(handles=[Patch(fc=col, ec="none", label=words) for _, col, words, _ in RANGES], ncol=1, loc="lower left",
                        bbox_to_anchor=(-names_in / (w_a / len(STAGES)), y_leg, w_all, 0.0), mode=None, frameon=False, handlelength=1.2,
                        handletextpad=0.4, columnspacing=0.9, borderpad=0.0, borderaxespad=0.15, labelspacing=0.25)
    fig.canvas.draw()
    la = leg_a.get_window_extent(fig.canvas.get_renderer())
    print("  (a) legend in", la.width / fig.dpi, "x", la.height / fig.dpi, "top", (fig.bbox.y1 - la.y1) / fig.dpi)
    assert la.y1 <= fig.bbox.y1 and la.y0 >= t_top - 1.0, ("the legend of (a) leaves the figure or covers a stage name", la)

    # ---------------------------------------------------------------- (b) benchmark capture rate
    ax_b = fig.add_subplot(top[0, 1])
    walk_kw = dict(ls="none", marker="o", ms=5.0, mfc="white", mec=C_WALK, mew=1.1)
    drawn = []                                                     # (capture rate, row) of every marker
    n_seed = {arm: len(B[arm]["seeds"]) for arm, _, _, _ in STAGES}
    for s in SITES:
        each_all = S[s]["policies"]["capture_pct"]["each"]
        for arm, name, col, mk in STAGES:
            e = B[arm]["sites"][s]
            y = ROW[s] + OFFSET[arm]
            assert all(any(abs(c - a) < 1e-9 for a in each_all) for c in e["capture_pct"]), (arm, s, "a seed not in paper_sites.json")
            ax_b.plot(e["capture_pct"], [y] * len(e["capture_pct"]), ls="none", marker="o", ms=2.2, mfc=col, mec="none", alpha=0.75, zorder=3)
            ax_b.plot([e["capture_mean_pct"]], [y], ls="none", marker=mk, ms=4.6 if mk != "D" else 4.0, mfc=col, mec="white", mew=0.5, zorder=4)
            drawn += [(c, y) for c in e["capture_pct"]] + [(e["capture_mean_pct"], y)]
        ax_b.plot(S[s]["methods"]["crw"]["capture_pct"], ROW[s], zorder=5, **walk_kw)
        drawn.append((S[s]["methods"]["crw"]["capture_pct"], ROW[s]))
    panel_rows(ax_b)
    ax_b.set_xlim(0, 101.5)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Benchmark success rate (%)")
    ax_b.xaxis.grid(True, color="#E6E6E6", lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)
    # the legend inside the axes, in the empty upper left (capture above 90 % at the deep-water sites and the Grand Banks)
    hb = [Line2D([], [], ls="none", marker=mk, ms=4.6 if mk != "D" else 4.0, mfc=col, mec="white", mew=0.5,
                 label=f"{name}, mean of seeds") for arm, name, col, mk in STAGES]
    hb.append(Line2D([], [], ls="none", marker="o", ms=2.2, mfc="#777777", mec="none", label="One seed"))
    hb.append(Line2D([], [], label="Correlated random walk", **walk_kw))
    # THESIS: the panel is narrower than in the paper and the key no longer fits in the empty upper left of the axes
    # (the random walk lies at about 60 % at the deep-water locations), so it stands above the axes in two columns,
    # level with the key of (a). The same entries.
    leg_b = ax_b.legend(handles=hb, loc="lower left", bbox_to_anchor=(-(names_in - 0.05) / w_a, 1.0), ncol=2, frameon=False, handlelength=1.0,
                        handletextpad=0.4, borderpad=0.0, borderaxespad=0.35, labelspacing=0.3, columnspacing=1.0)
    fig.canvas.draw()
    lb = leg_b.get_window_extent(fig.canvas.get_renderer())
    assert lb.x0 >= ax_a.get_window_extent().x1 and lb.x1 <= fig.bbox.x1 and lb.y1 <= fig.bbox.y1, ("the legend of (b) leaves its panel", lb)

    # ---------------------------------------------------------------- (c) Yellow Sea: sand against clay
    ax_c = fig.add_subplot(bot[0, 0])
    drawn_c, h_c, l_c = [], [], []
    for nm, col, lab in (("sand", C_SAND, "Path with sand sediment"), ("clay", C_CLAY, "Path with clay sediment")):
        rows = [b for b in C["yellow_sea"][nm]["by_range"] if b["steps"] >= 50 and b["km"][1] <= 30]
        x = np.array([0.5 * (b["km"][0] + b["km"][1]) for b in rows])
        q = np.array([b["snr_q25_q50_q75_db"] for b in rows])
        ax_c.fill_between(x, q[:, 0], q[:, 2], color=col, alpha=0.22, lw=0, zorder=2)
        ax_c.plot(x, q[:, 1], color=col, lw=1.6, zorder=3)
        drawn_c += [(xi, qi) for xi, row in zip(x, q) for qi in row]
        h_c.append((Patch(fc=col, alpha=0.22, lw=0), Line2D([], [], color=col, lw=1.6)))     # the band with its median line
        n = sum(b["steps"] for b in rows)
        r = round(n, -(len(str(n)) - 1))
        l_c.append(f"{lab}, ~{r // 1000:,}k steps" if r >= 1000 else f"{lab}, ~{r} steps")
    assert D["design"]["threshold_db"] == 10.0 and D["design"]["input_clip_db"] == 30.0, "the two lines of (c) are drawn at the design values"
    ax_c.axhline(D["design"]["threshold_db"], color=INK, ls=(0, (4, 2)), lw=0.8, zorder=1)
    ax_c.axhline(D["design"]["input_clip_db"], color=INK, ls=(0, (1, 1.5)), lw=0.9, zorder=1)
    ax_c.text(29.6, D["design"]["threshold_db"] + 1.5, "Detection threshold", ha="right", va="bottom", color=INK)
    ax_c.text(29.6, D["design"]["input_clip_db"] + 1.5, "Observation limit", ha="right", va="bottom", color=INK)
    ax_c.set_xlim(3, 30)
    ax_c.set_ylim(-125, 55)   # THESIS: -125 (was -100)         # room beneath the clay band for the legend
    ax_c.set_yticks([-80, -60, -40, -20, 0, 20, 40])
    ax_c.set_xticks([3, 10, 15, 20, 25, 30])
    ax_c.set_xlabel("Range from the source (km)")
    ax_c.set_ylabel("Signal-to-noise ratio (dB)")
    leg_c = ax_c.legend(h_c, l_c, title="Median and interquartile range", title_fontsize=8, alignment="left", loc="lower left", frameon=False,
                        handlelength=1.8, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.25)
    fig.canvas.draw()
    bc = leg_c.get_window_extent().transformed(ax_c.transData.inverted())
    assert not [pt for pt in drawn_c if bc.x0 <= pt[0] <= bc.x1 and min(bc.y0, bc.y1) <= pt[1] <= max(bc.y0, bc.y1)], "a quartile of (c) under its legend"
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)

    # ---------------------------------------------------------------- (d) area within the capture radius of the track
    ax_d = fig.add_subplot(bot[0, 1])
    g = G["shallow"]
    t = np.arange(len(B["s3"]["shallow_coverage_curve_pct"]["mean"])) * STEP_H
    limit_h = D["design"]["battery_h"]

    def arr(v):
        return np.array([np.nan if a is None else a for a in v], float)

    keep = t <= limit_h
    for arm, name, col, _ in STAGES:
        pm = arr(B[arm]["shallow_coverage_curve_pct"]["mean"])
        ax_d.plot(t[keep], pm[keep], color=col, lw=1.5, zorder=4, label=f"{name}, mean of seeds")
    ax_d.plot(t[keep], arr(g["methods"]["crw"]["coverage_curve_pct"])[keep], color=C_WALK, lw=1.4, ls=CRW_DASH, zorder=3,
              label="Correlated random walk")
    # 7 Dec 2026: the shading, line and words that marked the final hours of rising battery depletion risk are removed,
    # as in Fig. "benchmark".
    ax_d.set_xlim(0, limit_h)
    ax_d.set_ylim(0, 100)
    ax_d.set_xticks(np.arange(0, limit_h + 1, 24))
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Elapsed time (h)")
    ax_d.set_ylabel("Area within the success radius\nof the track (% of the domain)", linespacing=1.05)
    ax_d.legend(loc="upper left", frameon=False, handlelength=2.0, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.25)
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(False)

    save(fig, NAME, exts=("pdf",))
    sizes = save_panels(fig, [("a", axs_a), ("b", [ax_b, leg_b]), ("c", [ax_c]), ("d", [ax_d])], NAME, exts=("pdf",))

    caps = {"a": "\\acs{snr} at the platform.",       # 26 Nov 2026: sub-captions as short as possible
            "b": "Success rate by site.",
            "c": "Yellow Sea: \\acs{snr} against range.",
            "d": "Shallow seas: area covered without arrival."}
    tex = ["% generated by experiments/paper_c/figures/fig_paper_sites.py; do not edit"]
    # 7 Dec 2026: panel (b) is left out of the paper; its success rates by site are in Fig. "sitespec" and Table
    # "benchmark". The two SNR panels share the first row, and (d) is centred below them.
    for k, end in (("a", "\\hfill"), ("c", "\n\n  \\smallskip"), ("d", "")):
        tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                   f"    \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                   f"    \\caption{{{caps[k]}}}\\label{{fig:sitedep_{k}}}\n"
                   f"  \\end{{subfigure}}{end}")
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    thesis_shim.publish([f"{NAME}_{k}" for k in "acd"])   # THESIS: the panels the paper includes (b is drawn but left out since 7 Dec 2026)
    print("wrote", OUT / f"{NAME}_panels.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
