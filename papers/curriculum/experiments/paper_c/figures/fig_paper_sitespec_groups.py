#!/usr/bin/env python3
"""Domain-specific policies against multi-site policies: Fig. "sitespec" of Paper C, both panels on one line.

  (a) the cross-site matrix of fig_paper_sitespec.py (``draw_matrix``): domain-specific policies transfer only
      between the deep-water sites;
  (b) benchmark capture rate by site group with the site known, Stage 3 as the last stage: the domain-specific suites
      (filled) beside the multi-site policies of the same three training seeds (open), one marker per seed (markers
      that would overlap are set side by side), a tick at the mean of the three seeds; the grey band and line are the 95 % Wilson
      interval and the capture rate of the correlated random walk. The legend is inside the panel.
Dropped on 26 Nov 2026 (all still in Table "sitespec" of the appendix, which this script asserts against):
  - Stage 4A and Stage 4B as the last stage (four of the six series of the old panel b): ``FAMS_DRAWN`` restores them;
  - the old panel (c), median oracle time percentage (same finding as the capture rate; not cited in the text);
- the legend strip above the panels; the second reference row of the matrix. Later on 26 Nov 2026: panel (b) draws
one marker per kind of policy and site group, the mean over all trained seeds of that kind: the three seeds of the
domain-specific suites and all five seeds of the multi-site policies (family.three.group.<g>.nine_site), no longer
only the three paired seeds. The per-seed markers are gone. The paired gains of the text and the table are unchanged
(same seed, three seeds).

6 Dec 2026: panel (b) is dropped (PANEL_B = False). The figure is the matrix alone, saved as
paper_sitespec_groups.{pdf,png} at its own width, and paper_sitespec_groups_panels.tex is that one image (no
subfigure, no fig:sitespec_a or fig:sitespec_b). The table check below still runs. The files
paper_sitespec_groups_{a,b}.* of earlier runs are no longer written.

Seeds: all trained seeds of each kind of policy (domain-specific: family.<fam>.seeds; multi-site: family.<fam>.nine_site_seeds).

Reads output/paper_sitespec.json and asserts the capture means and differences against \\psxCaptureRows of
numbers_paper_sitespec.tex (the table); neither file is written and the analysis is never run from here.
Writes figures/generated/paper_sitespec_groups.{pdf,png}, the panels paper_sitespec_groups_{a,b}.{pdf,png},
paper_sitespec_groups_panels.tex (the two subfigures with their sub-captions, read by main.tex) and
paper_sitespec_groups_numbers.json (what is drawn).
Run: python experiments/paper_c/figures/fig_paper_sitespec_groups.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from style import INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402
from fig_paper_sitespec import COLOUR_BAR, draw_matrix, matrix_height  # noqa: E402
import boxgroups  # noqa: E402

NAME = "paper_sitespec_groups"
DATA = PAPER_C / "output" / "paper_sitespec.json"
MACROS = paths.PAPER / "numbers_paper_sitespec.tex"
GROUPS = ["deep", "grand_banks", "gravel", "shallow", "all"]
# the group names of the matrix (fig_paper_sitespec.GROUP_NAME), on two lines beneath the categorical axis
GROUP_LABEL = {"deep": "Deep\nwater", "grand_banks": "Grand\nBanks", "gravel": "Gravel\nshelves", "shallow": "Shallow\nseas",
               "all": "All nine\nsites"}
TABLE_ROW = {"deep": "ATL3, NE Pacific, Indian Ocean", "grand_banks": "Grand Banks", "gravel": "Celtic Sea, North-west Australia",
             "shallow": "North Sea, Persian Gulf, Yellow Sea", "all": "All nine sites"}   # a row name of numbers_paper_sitespec.tex (a key, not drawn)
FAMS = ["three", "foura", "fourb"]                         # the order of the column groups of the table (all asserted)
FAM_NAME = {"three": "Stage~3", "foura": "Stage~4A", "fourb": "Stage~4B"}
FAM_MARKER = {"three": "o", "foura": "D", "fourb": "s"}
FAMS_DRAWN = ["three"]                                     # 26 Nov 2026: Stage 3 only; ["three", "foura", "fourb"] draws all three last stages
# kind of policy by hue and by fill (so that a greyscale print keeps it): the blue of the matrix for the domain-specific
# policies, the orange of the multi-site policies in Fig. "sitedep"; grey for the random walk 1 Dec 2026: the multi-site
# policy takes the Stage 3 blue of every other figure (it was the vermilion that marks the ablations in Figs. "compute"
# and "budget"); the domain-specific suites take the ink of their hexagons in Fig. "computebench" (they were a dark blue
# next to the blue ramp of panel a); the walk its grey.
from cur5_common import ARM_STYLE, CRW_COLOR, SUITE_COLOR  # noqa: E402
C_OWN, C_MULTI, C_WALK, C_BAND = SUITE_COLOR, ARM_STYLE["S3"]["color"], CRW_COLOR, "#E3E3E3"
KINDS = [("nine_site", -0.16, C_MULTI, False), ("own", 0.16, C_OWN, True)]       # JSON key, lane offset (groups), colour, filled
BOX_W, BOX_WHIS = 0.26, (5, 95)                            # box width (group units); whiskers at the 5th and 95th percentiles
C_OWN_FILL = "#C6DBEF"                                     # the light blue of the matrix ramp: filled boxes for the domain-specific policies
SEED_DX, SEED_TOL = 0.085, 2.6                             # seeds of a lane closer than SEED_TOL % (a marker width) are set side by side
# 6 Dec 2026: the figure is the cross-site matrix alone, at its own width, one image without sub-caption (label
# fig:sitespec only). True draws panel (b), success by site group, beside it again (two subfigures, labels
# fig:sitespec_a and fig:sitespec_b).
PANEL_B = False


def swarm(v: list, tol: float, dx: float) -> np.ndarray:
    """Horizontal offsets of the markers of one lane: zero, except that markers which would overlap are set side by side."""
    order, xs, clusters = np.argsort(v), np.zeros(len(v)), []
    for i in order:
        if clusters and v[i] - v[clusters[-1][-1]] < tol:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    for c in clusters:
        for k, i in enumerate(c):
            xs[i] = (k - (len(c) - 1) / 2) * dx
    return xs


def table_rows() -> dict:
    """The capture rows of the table: {row label: [cells]} (LaTeX minus signs undone)."""
    txt = MACROS.read_text()
    body = txt.split("\\newcommand{\\psxCaptureRows}{%", 1)[1].split("\n}", 1)[0]
    rows = {}
    for line in body.splitlines():
        line = line.strip().rstrip("%").strip()
        if not line or line.startswith("\\addlinespace"):
            continue
        cells = [c.strip().replace("$-$", "-") for c in line.rstrip("\\").split("&")]
        rows[cells[0]] = cells[1:]
    return rows


def matrix_only(fig, ax, cax, W: float, H: float, seeds) -> int:
    """6 Dec 2026: save the cross-site matrix as the whole figure and write the panels file as one image (no subfigure)."""
    save(fig, NAME, exts=("pdf", "png"))
    r = fig.canvas.get_renderer()
    for a in (x for x in (ax, cax) if x is not None):        # nothing outside the page
        bb = a.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())
        assert bb.x0 >= -0.005 and bb.x1 <= W + 0.005 and bb.y0 >= -0.005 and bb.y1 <= H + 0.005, \
            f"the matrix ({bb.x0:.3f} to {bb.x1:.3f} in, {bb.y0:.3f} to {bb.y1:.3f} in) leaves the page {W:.3f} x {H:.3f} in"
    tex = ["% Generated by experiments/paper_c/figures/fig_paper_sitespec_groups.py; do not edit by hand.",
           "% 6 Dec 2026: the cross-site matrix alone (draw_matrix of fig_paper_sitespec.py); success by site group (old panel b) is no",
           "% longer drawn (PANEL_B = False). One image, no sub-caption: cite the figure as fig:sitespec.",
           f"\\includegraphics{{figures/generated/{NAME}.pdf}}"]
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({"seeds": seeds, "drawn": "cross-site matrix only (output/paper_sitespec.json: cross)",
                                                         "size_in": [round(W, 3), round(H, 3)]}, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex", f"(the matrix alone, {W:.2f} x {H:.2f} in)")
    return 0


def main() -> int:
    D = json.loads(DATA.read_text())
    F, crw = D["family"], D["reference"]["crw"]["group"]
    assert F["three"]["paired_seeds"] == F["foura"]["paired_seeds"] == F["fourb"]["paired_seeds"], "the families have different seeds"
    seeds = F["three"]["paired_seeds"]
    T = table_rows()
    for g in GROUPS:                                          # the figure draws the table's numbers
        cells = T[TABLE_ROW[g]]
        for fam, i0 in zip(FAMS, (0, 3, 6)):
            r = F[fam]["group"][g]
            own, cp, gain = r["own"]["capture"], r["counterpart"]["capture"], r["gain_own"]
            assert len(own) == len(cp) == len(seeds) == gain["n"], (g, fam)
            assert abs(float(cells[i0]) - np.mean(own)) <= 0.051 and abs(float(cells[i0 + 1]) - np.mean(cp)) <= 0.051, (g, fam, cells)
            cell = cells[i0 + 2].replace("\\begin{tabular}{@{}c@{}}", "").replace("\\end{tabular}", "").replace("\\\\\\relax", " ")
            m = re.match(r"([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]", cell)
            assert m and all(abs(float(a) - b) <= 0.051 for a, b in zip(m.groups(), (gain["mean"], gain["lo"], gain["hi"]))), (g, fam, cells[i0 + 2], gain)
        assert abs(float(cells[9]) - crw[g]["capture_pct"]) <= 0.051, (g, cells[9])

    apply_style()
    plt.rcParams.update({"xtick.labelsize": 8.0, "ytick.labelsize": 8.0})   # 1 Dec 2026: every text at least 8 pt in print
    # ---- layout (in): the matrix with its colour bar on the left, the capture rate by site group on the right; both
    #      axes share their top and bottom edges, and each panel is cropped to a box of the full figure height, so the
    #      two subfigures line up in the manuscript
    W = TEXT_WIDTH_IN
    cw, ch = 0.41, 0.25                                       # one cell of the matrix (1 Dec 2026: 0.41 in, was 0.375, so 8 pt site names do not touch)
    if not PANEL_B:
        cw = 0.50                                             # 6 Dec 2026: the matrix alone; wider cells keep "Celtic", "North-west" and "North" apart
    a_left, head, top, bot = 0.87, 0.42, 0.02, 0.47           # row labels; site group names above the matrix; margins
    mat_w, mat_h = len(D["sites"]) * cw, matrix_height(D, ch)
    a_right = a_left + mat_w + (0.08 + 0.09 + 0.27 if COLOUR_BAR else 0.04)   # after the colour bar with its limits and its label, if drawn
    if not PANEL_B:                                           # 6 Dec 2026: the matrix alone, at its own width
        W = a_right + 0.04
    b_x0 = a_right + 0.06
    b_lab, b_right = 0.40, 0.03                               # the axis label and tick labels of (b); right margin
    H = top + head + mat_h + bot
    fig = plt.figure(figsize=(W, H))
    ax, cax, cap_a = draw_matrix(fig, D, left=a_left, top=top + head, cw=cw, ch=ch)
    if not PANEL_B:
        return matrix_only(fig, ax, cax, W, H, seeds)
    bx = fig.add_axes([(b_x0 + b_lab) / W, bot / H, (W - b_right - b_x0 - b_lab) / W, mat_h / H])

    lanes = [(fam, kind, dx, col, filled) for fam in FAMS_DRAWN for kind, dx, col, filled in KINDS]
    if len(FAMS_DRAWN) > 1:                                   # several last stages: the lanes of a group side by side, one marker shape each
        step = 0.86 / len(lanes)
        lanes = [(fam, kind, (i - (len(lanes) - 1) / 2) * step, col, filled) for i, (fam, kind, _, col, filled) in enumerate(lanes)]
    half = 0.13 if len(FAMS_DRAWN) == 1 else 0.05             # half-length of the mean tick
    sdx = SEED_DX if len(FAMS_DRAWN) == 1 else 0.0
    drawn = {}
    for gi, g in enumerate(GROUPS):
        w = crw[g]
        bx.add_patch(Rectangle((gi - 0.43, w["capture_lo"]), 0.86, w["capture_hi"] - w["capture_lo"], fc=C_BAND, ec="none", zorder=1))
        bx.plot([gi - 0.43, gi + 0.43], [w["capture_pct"]] * 2, color=C_WALK, lw=1.0, zorder=2, solid_capstyle="butt")
        offs, bw = boxgroups.lanes(len(lanes))
        for (fam, kind, _, col, filled), dx in zip(lanes, offs):
            # grouped box plots, the style of Fig. "pmm_inputs" (boxgroups.py): one value per training seed, the capture
            # rate of that seed's suite or multi-site policy over the episodes of the group; all trained seeds of each
            # kind (domain-specific: three; multi-site: five)
            v = F[fam]["group"][g][kind]["capture"]
            v = list(v.values()) if isinstance(v, dict) else list(v)    # the multi-site entry is keyed by seed
            n_seeds = len(F[fam]["nine_site_seeds"] if kind == "nine_site" else F[fam]["seeds"])
            assert len(v) == n_seeds and abs(np.mean(v) - F[fam]["group"][g][kind]["capture_mean"]) < 1e-9, (g, fam, kind)
            drawn[f"{g}|{fam}|{kind}"] = {"capture": v, **boxgroups.draw_box(bx, v, gi + dx, bw, col)}
        for fam in FAMS_DRAWN:
            gn = F[fam]["group"][g]["gain_own"]
            drawn[f"{g}|{fam}|difference"] = {"mean": gn["mean"], "lo": gn["lo"], "hi": gn["hi"], "excludes_zero": gn["lo"] > 0 or gn["hi"] < 0}
    boxgroups.group_axis(bx, GROUPS)
    bx.set_ylim(0, 102)                                       # headroom: boxes that end at 100 % stay visible above the frame
    bx.set_yticks([0, 25, 50, 75, 100])
    bx.set_ylabel("Benchmark success rate (%)", labelpad=2)

    stage = (lambda fam: "") if len(FAMS_DRAWN) == 1 else (lambda fam: ", " + FAM_NAME[fam].replace("~", " "))
    hs = [boxgroups.handle(C_OWN, f"Site-specific policies{stage(fam)}") for fam in FAMS_DRAWN]
    hs += [boxgroups.handle(C_MULTI, f"Multi-site policy{stage(fam)}") for fam in FAMS_DRAWN]
    hs += [(Patch(fc=C_BAND, ec="none"), Line2D([], [], color=C_WALK, lw=1.0))]      # the band with its line, as drawn
    labels = [h.get_label() for h in hs[:-1]] + ["Correlated random walk,\n95 % interval"]
    # inside the panel, below the lowest value drawn (no capture rate lies under 35 %); white ground over the grid lines
    leg = bx.legend(hs, labels, handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)}, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1,
                    frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, handlelength=1.3, handletextpad=0.5, labelspacing=0.3,
                    borderpad=0.25, borderaxespad=0.15)
    leg.set_zorder(3)
    lowest = min([v["min"] for v in drawn.values() if "capture" in v] + [crw[g]["capture_lo"] for g in GROUPS])

    # a box of the full figure height behind each panel: equal page heights, so the axes line up in the manuscript
    box_a = fig.add_artist(Rectangle((0.0, 0.0), a_right / W, 1.0, transform=fig.transFigure, fill=False, ec="none", lw=0))
    box_b = fig.add_artist(Rectangle((b_x0 / W, 0.0), (W - b_x0) / W, 1.0, transform=fig.transFigure, fill=False, ec="none", lw=0))
    save(fig, NAME, exts=("pdf", "png"))
    r = fig.canvas.get_renderer()
    leg_top = bx.transData.inverted().transform(leg.get_window_extent(r))[1, 1]
    assert leg_top < lowest - 1.5, f"the legend (top at {leg_top:.1f} %) reaches the lowest value drawn ({lowest:.1f} %)"
    for a, x_lo, x_hi, nm in [t for t in ((ax, 0.0, a_right, "a"), (cax, 0.0, a_right, "a"), (bx, b_x0, W, "b")) if t[0] is not None]:   # nothing outside its box
        bb = a.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())
        assert bb.x0 >= x_lo - 0.005 and bb.x1 <= x_hi + 0.005, f"panel {nm}: {bb.x0:.3f} to {bb.x1:.3f} in outside {x_lo:.3f} to {x_hi:.3f} in"
        assert bb.y0 >= -0.005 and bb.y1 <= H + 0.005, f"panel {nm}: {bb.y0:.3f} to {bb.y1:.3f} in outside the figure height {H:.3f} in"
    sizes = save_panels(fig, [("a", [a for a in (ax, cax, box_a) if a is not None]), ("b", [bx, box_b])], NAME, pad_pt=0.0)
    assert sizes["a"][0] + sizes["b"][0] <= W - 0.05, sizes
    assert abs(sizes["a"][1] - sizes["b"][1]) < 0.005, sizes

    last = FAM_NAME[FAMS_DRAWN[0]] if len(FAMS_DRAWN) == 1 else "Stage~3, Stage~4A and Stage~4B"
    cap_b = "Success rate by regime."      # 26 Nov 2026: sub-captions as short as possible
    tex = ["% Generated by experiments/paper_c/figures/fig_paper_sitespec_groups.py; do not edit by hand.",
           "% (a) the cross-site matrix (draw_matrix of fig_paper_sitespec.py); (b) capture rate by site group. Equal page heights.",
           f"\\begin{{subfigure}}[t]{{{sizes['a'][0]:.2f}in}}\\centering",
           f"  \\includegraphics{{figures/generated/{NAME}_a.pdf}}",
           f"  \\caption{{{cap_a}}}\\label{{fig:sitespec_a}}",
           "\\end{subfigure}\\hfill",
           f"\\begin{{subfigure}}[t]{{{sizes['b'][0]:.2f}in}}\\centering",
           f"  \\includegraphics{{figures/generated/{NAME}_b.pdf}}",
           f"  \\caption{{{cap_b}}}\\label{{fig:sitespec_b}}",
           "\\end{subfigure}"]
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({"seeds": seeds, "last_stages_drawn": FAMS_DRAWN, "drawn": drawn,
                                                         "random_walk": {g: crw[g] for g in GROUPS}}, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex", f"(a {sizes['a'][0]:.2f} in, b {sizes['b'][0]:.2f} in; legend top {leg_top:.1f} %, lowest value {lowest:.1f} %)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
