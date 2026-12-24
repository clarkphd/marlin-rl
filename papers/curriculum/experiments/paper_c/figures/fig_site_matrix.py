"""The nine-site transfer matrix: policies by sites, Range-dependent over the real seabed, estimates up to 90 d old.

Reads experiments/paper_c/output/heldout/s<seed>_<POL>_<site>_eval_rd_lag90.json for POL in DIRECT (the MARLIN direct
policy, 51-value observation), R3, M1, M2. Missing cells are hatched "pending".

Abbreviations spelled out: full site names (were "S. North Sea", "NW Australia", "NE Pacific", "C. Indian Ocean"),
"training" and "held out" for the T and H marks (the key "T trains, H held out" goes), and "51-value observation"
for "51-D obs.". Each site label is now four short lines (name over two lines, regime, role) so the full names fit
the column width at 7 pt; the footnote fits on one line without the key. Run from the repository root: python
experiments/paper_c/figures/fig_site_matrix.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from style import CLASS_COLORS, COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, PAPER_C

OUT = PAPER_C / "output" / "heldout"
#: (slug, name over two lines -- an empty first line when the name fits one -- regime, role)
SITES = [("north_sea", ("Southern", "North Sea"), "shallow", "held out"), ("yellow_sea", ("", "Yellow Sea"), "shallow", "held out"),
         ("persian_gulf", ("", "Persian Gulf"), "shallow", "held out"), ("celtic_sea", ("", "Celtic Sea"), "shelf", "training"),
         ("grand_banks", ("", "Grand Banks"), "shelf", "held out"), ("nw_australia", ("North-west", "Australia"), "shelf", "training"),
         ("atl3", ("", "ATL3"), "deep", "training"), ("ne_pacific", ("North-east", "Pacific"), "deep", "training"),
         ("indian_ocean", ("Central", "Indian Ocean"), "deep", "held out")]
ROWS = [("DIRECT", "MARLIN direct, ATL3\n(51-value observation)"), ("R3", "R3: ATL3 ladder,\naged estimates"), ("M1", "M1: four sites"),
        ("M2", "M2: + Range-dependent\nshelf")]  # row labels broken over two lines so the cells get the width
MARLIN_TABLE = {"north_sea": 0.05, "yellow_sea": 0.05, "persian_gulf": 0.03, "celtic_sea": 0.07, "grand_banks": 0.04, "nw_australia": 0.02,
                "atl3": 0.97, "ne_pacific": 0.97, "indian_ocean": 0.94}  # the MARLIN paper's Table VIII, all policies, for reference
#: The seed of the archived figure. Its cells were scored for seed 44 when it was made (17 Oct 2026) and its caption
#: says "seed 44"; the seed-42 cells that arrived later are not part of it (the old default, seeds 42-44, would now
#: average them in and change every cell).
SEEDS = (44,)


def text_colour(rgba, tie: float = 1.10) -> str:
    """Ink or white by WCAG contrast ratio on the cell colour (5 Nov 2026 audit; the old rule put white on every cell
    above 0.55, down to 2.1:1 on the mid blues). Near-ties (within ``tie``) go to ink: this colour map's darkest blue
    sits at the crossover (at 1.0 ink 3.87:1, white 4.11:1), and white there would single out the one 0.99 cell. Every
    cell is now ink, at 3.9:1 (the 0.99 cell) to 15:1."""
    def lum(c):
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c[:3]]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    bg, ink = lum(rgba), lum(to_rgb(INK))
    return INK if tie * (bg + 0.05) / (ink + 0.05) >= 1.05 / (bg + 0.05) else "white"


def cell(seed, pol, site):
    p = OUT / f"s{seed}_{pol}_{site}_eval_rd_lag90.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r["success_rate"], r["wilson95"][0], r["wilson95"][1], r["n_episodes"]


def main(seeds=SEEDS) -> None:
    """Designed at the printed width (figure*, natural size): 8 pt text, 7 pt tick labels.

    Layout (5 Nov 2026 audit): each cell prints its success in bold and its Wilson interval beneath, both at 8 pt (the
    print floor; the audit's 7.5 / 6.5 pt would be raised to it), in ink or white by contrast with the cell; the heatmap
    spans the text width (two-line row labels); the footnote under the site names is wrapped onto two lines.
    """
    apply_style()
    plt.rcParams["axes.grid"] = False
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03)
    cmap = LinearSegmentedColormap.from_list("succ", ["#f7fbff", COLORS["primary"]])
    n_r, n_c = len(ROWS), len(SITES)
    M = np.full((n_r, n_c), np.nan)
    for i, (pol, _) in enumerate(ROWS):
        for j, (slug, _, _, _) in enumerate(SITES):
            cells = [c for c in (cell(s, pol, slug) for s in seeds) if c]
            if cells:
                M[i, j] = np.mean([c[0] for c in cells])
    ax.imshow(np.where(np.isnan(M), 0.0, M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(n_r):
        for j in range(n_c):
            if np.isnan(M[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=True, fc="white", ec="0.8", hatch="///", lw=0.4))
                ax.text(j, i, "pending", ha="center", va="center", fontsize=8, color=MUTED)
            else:
                cells = [c for c in (cell(s, ROWS[i][0], SITES[j][0]) for s in seeds) if c]
                lo, hi = np.mean([c[1] for c in cells]), np.mean([c[2] for c in cells])
                col = text_colour(cmap(M[i, j]))
                ax.text(j, i - 0.17, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color=col)
                ax.text(j, i + 0.2, f"[{lo:.2f}, {hi:.2f}]", ha="center", va="center", fontsize=8, color=col)
    ax.set_xticks(range(n_c)); ax.set_xticklabels([f"{top}\n{name}\n{cls}\n{role}" for _, (top, name), cls, role in SITES], fontsize=7)
    for t, (_, _, cls, _) in zip(ax.get_xticklabels(), SITES):
        t.set_color(CLASS_COLORS[cls])
    ax.set_yticks(range(n_r)); ax.set_yticklabels([lab for _, lab in ROWS], fontsize=7)
    ax.tick_params(length=0, pad=3)
    for j in (3, 6):
        ax.axvline(j - 0.5, color=INK, lw=0.8)
    ax.set_xlabel("The MARLIN transfer test scored its ten direct policies at "
                  + ", ".join(f"{MARLIN_TABLE[s]:.2f}" for s, *_ in SITES) + " on these sites.", fontsize=8, color=MUTED, labelpad=4)
    ax.set_title("Success on each site's held-out block, Range-dependent over the real seabed, estimates up to 90 days old",
                 loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)
    save(fig, "site_matrix", exts=("pdf", "png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
