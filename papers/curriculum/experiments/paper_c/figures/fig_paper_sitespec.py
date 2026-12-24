"""Cross-site test of the domain-specific policies: the matrix of Fig. "sitespec", panel (a) (Paper C).

The matrix: benchmark capture rate of each domain-specific Stage 3 policy (rows: site of training) at every site
(columns: site of the test), 100 episodes per cell, the value printed in every cell on one sequential hue with fixed
limits 0 to 100 %. Sites are ordered by site group; the group boundaries are drawn and the groups with more than one
site are named above the columns, so that the block of transfer between the deep-water sites is seen at once. The
cell at the site of training is outlined. One reference row below: the correlated random walk on the same episodes.
Changes of 26 Nov 2026:
  - the second reference row (the multi-site Stage 3 policy of the same seed) is no longer drawn: that comparison is
    panel (b), by site group and over three seeds (``MULTI_SITE_ROW = True`` restores the row);
  - cells 0.375 in wide (were 0.54 in) so that panel (b) stands beside the matrix; site group names above the columns;
    colour bar labelled at its limits 0 and 100 with its label between them;
- the old panel (b) of this script (four lanes, Stage 3 and Stage 4B), out of the manuscript since 24 Nov 2026, is
gone. Later on 26 Nov 2026: the multi-site Stage 3 policy is back as a reference row above the random walk, as the
mean over all its trained seeds (family.three.site.<site>.nine_site, five seeds), not the seed of the cross-site
test.

Reads output/paper_sitespec.json (written by paper_sitespec.py) and nothing else; the analysis is never run from here.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from style import INK, PAPER_C  # noqa: E402

DATA = PAPER_C / "output" / "paper_sitespec.json"
SITE_LABEL = {"atl3": "ATL3", "ne_pacific": "NE Pacific", "indian_ocean": "Indian Ocean", "grand_banks": "Grand Banks",
              "celtic_sea": "Celtic Sea", "nw_australia": "North-west Australia", "north_sea": "North Sea",
              "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}
TWO_LINES = {"North-west Australia": "North-west\nAustralia"}          # everywhere; the other names break at the first space below the columns
# the site groups as the text names them (Section "Test Sites": deep-water group, sand shelf, gravel shelves, shallow seas)
GROUP_NAME = {"deep": "Deep water", "grand_banks": "Sand\nshelf", "gravel": "Gravel shelves", "shallow": "Shallow seas"}
# 1 Dec 2026: every group is named above the matrix, the one-site group of the Grand Banks as "Sand shelf"
NAME_ONE_SITE_GROUPS = True
# 1 Dec 2026: every cell prints its value, so the colour bar is not drawn (True restores it)
COLOUR_BAR = False
# one sequential hue, light to dark (blue); the text in a cell is dark on light cells and white on dark cells
CMAP = LinearSegmentedColormap.from_list("capture_blue", ["#F4F8FC", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"])
WHITE_TEXT_FROM = 70.0     # the value at which white and dark text have equal contrast on this ramp
MULTI_SITE_ROW = True      # the multi-site Stage 3 policy as a reference row, mean over all its trained seeds
REF_GAP = 0.35             # gap between the matrix and the reference rows, in cells
NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def matrix_rows(D: dict) -> tuple[np.ndarray, list]:
    """The capture matrix (mean over the seeds of the cross-site test) and the reference rows beneath it."""
    sites, X = D["sites"], D["cross"]
    if not X["seeds"]:
        raise SystemExit("no complete cross-site test in the record")
    seeds = [str(s) for s in X["seeds"]]
    cap = np.array([[np.mean([X["matrix"][s]["cells"][tr][te]["capture_pct"] for s in seeds]) for te in sites] for tr in sites])
    ref = []
    if MULTI_SITE_ROW:
        multi = D["family"]["three"]["site"]
        assert all(len(multi[te]["nine_site"]["capture"]) == len(D["family"]["three"]["nine_site_seeds"]) for te in sites)
        ref.append(("Multi-site\npolicy", [multi[te]["nine_site"]["capture_mean"] for te in sites]))
    ref.append(("Correlated\nrandom walk", [X["random_walk_by_site"][te]["capture_pct"] for te in sites]))
    return cap, ref


def matrix_height(D: dict, ch: float) -> float:
    """Height in inches of the matrix with its reference rows, for the layout of the calling figure."""
    return (len(D["sites"]) + REF_GAP + len(matrix_rows(D)[1])) * ch


def draw_matrix(fig, D: dict, left: float, top: float, cw: float, ch: float):
    """Draw the matrix with its upper left cell corner ``left`` and ``top`` inches from the left and top of ``fig``.

    Returns the Axes of the matrix, the Axes of the colour bar and the sub-caption.
    """
    W, H = fig.get_size_inches()
    sites, groups, X = D["sites"], {g: s for g, s in D["groups"].items() if g != "all"}, D["cross"]
    cap, ref_rows = matrix_rows(D)
    n, nref, gap = len(sites), len(ref_rows), REF_GAP
    mat_w, mat_h = n * cw, (n + gap + nref) * ch
    ax = fig.add_axes([left / W, 1 - (top + mat_h) / H, mat_w / W, mat_h / H])
    ax.set_xlim(0, n)
    ax.set_ylim(n + gap + nref, 0)

    def draw(y: float, x: int, v: float) -> None:
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=CMAP(v / 100.0), edgecolor="white", lw=0.6))
        ax.text(x + 0.5, y + 0.52, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v >= WHITE_TEXT_FROM else INK)

    for i in range(n):
        for j in range(n):
            draw(i, j, cap[i, j])
    for r, (_, vals) in enumerate(ref_rows):
        for j, v in enumerate(vals):
            draw(n + gap + r, j, v)
    for i in range(n):                                                       # the cell at the site of training
        ax.add_patch(Rectangle((i + 0.05, i + 0.05), 0.90, 0.90, facecolor="none", edgecolor=INK, lw=1.0, zorder=3))
    k = 0
    for g, ss in groups.items():                                             # group boundaries and group names
        assert sites[k:k + len(ss)] and set(sites[k:k + len(ss)]) == set(ss), f"the sites are not ordered by group at {g}"
        if len(ss) > 1 or NAME_ONE_SITE_GROUPS:
            ax.plot([k + 0.12, k + len(ss) - 0.12], [-0.22, -0.22], color=INK, lw=0.7, clip_on=False, solid_capstyle="butt")
            ax.text(k + len(ss) / 2, -0.36, GROUP_NAME[g], ha="center", va="bottom", fontsize=8, color=INK, linespacing=0.95)
        k += len(ss)
        if k < n:
            ax.plot([k, k], [0, n], color=INK, lw=1.1, zorder=4, solid_capstyle="butt")
            ax.plot([k, k], [n + gap, n + gap + nref], color=INK, lw=1.1, zorder=4, solid_capstyle="butt")
            ax.plot([0, n], [k, k], color=INK, lw=1.1, zorder=4, solid_capstyle="butt")
    ax.grid(False)
    ax.add_patch(Rectangle((0, 0), n, n, facecolor="none", edgecolor=INK, lw=0.8, zorder=4))
    ax.add_patch(Rectangle((0, n + gap), n, nref, facecolor="none", edgecolor=INK, lw=0.8, zorder=4))
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels([TWO_LINES.get(SITE_LABEL[s], SITE_LABEL[s].replace(" ", "\n", 1)) for s in sites], linespacing=1.0)
    ax.set_yticks(list(np.arange(n) + 0.5) + [n + gap + r + 0.5 for r in range(nref)])
    ax.set_yticklabels([TWO_LINES.get(SITE_LABEL[s], SITE_LABEL[s]) for s in sites] + [lab for lab, _ in ref_rows], linespacing=0.95)
    ax.tick_params(length=0, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Test site", labelpad=3)
    ax.set_ylabel("Training site")
    # centred on the nine training sites, clear of the row labels; its right edge 0.15 in from the left edge (1 Dec 2026)
    ax.yaxis.set_label_coords(-(left - 0.15) / mat_w, 1 - 0.5 * n / (n + gap + nref))
    # the scale: a slim bar right of the nine training rows, fixed limits 0 to 100 % (not drawn since 1 Dec 2026)
    if not COLOUR_BAR:
        return ax, None, "Cross-site test."
    cax = fig.add_axes([(left + mat_w + 0.08) / W, 1 - (top + n * ch) / H, 0.09 / W, n * ch / H])
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 100])                            # the two limits; the label runs between them
    cb.set_label("Benchmark success rate (%)", labelpad=-7)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(length=2, pad=2)

    seeds = X["seeds"]
    kind = "domain-specific Stage~3 policy" if X.get("final") else "interim domain-specific Stage~3 policy"
    cap_a = "Cross-site test."                  # 26 Nov 2026: sub-captions as short as possible; the rest is in the caption
    return ax, cax, cap_a


def main() -> int:
    if "--refresh" in sys.argv:
        raise SystemExit("--refresh is no longer taken here: run paper_sitespec.py for the numbers, then this script for the figure")
    import fig_paper_sitespec_groups                 # the figure of the manuscript: this matrix beside the capture rate by site group
    return fig_paper_sitespec_groups.main()


if __name__ == "__main__":
    raise SystemExit(main())
