#!/usr/bin/env python3
"""Detection range on the shelf transects for each choice of sediment values (Paper C, Fig. "sedsens"; 24 Nov 2026).

The figure draws numbers of that table, one row per transect and one marker (colour and shape) per choice of
sediment values: the range at which the signal-to-noise ratio first falls to the detection threshold at the vehicle
start depth. An arrow across the transect end line: the ratio stays above the threshold to the end of the transect
("full" in the table).

Revision of 26 Nov 2026. Until then the figure drew all five choices of the table, each at two receiver depths
(filled and open markers), with nine legend entries in a strip above the axes. Now:
  - three choices are drawn: the APL-UW values used in training and the two low-frequency sets with which the benchmark
    was repeated (Kuperman shelf, Zhou sand values; Table "seabedbench"). The two single-parameter choices ("Zhou sand
    ratio", "Gravel ratio") and the ranges at the best receiver depth stay in Table "sedsens" and are not drawn;
  - the range axis is linear, so the shortening on the sand and gravel shelves is seen as a length (it was
    logarithmic); the ranges of the North Sea and Persian Gulf lie near zero for every choice, which is the finding;
  - the legend stands inside the axes, in the empty upper right, and names each choice with its frequency regime.
A choice that changes no sediment class on a transect is not drawn there (a dash in the table).

Reads output/paper_sediment_sensitivity.json (paper_sediment_sensitivity.py) and asserts every drawn value against the
table macros of numbers_paper_sediment.tex (\\psdSens<Site><Set>Cell, written by paper_sediment.py from the same
file). Writes figures/generated/paper_sedsens.{pdf,png} at the one-column width.
Run: python experiments/paper_c/figures/fig_paper_sedsens.py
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
from matplotlib.lines import Line2D  # noqa: E402

from style import COLUMN_WIDTH_IN, INK, OUT, PAPER_C, apply_style, save  # noqa: E402

NAME = "paper_sedsens"
SENS = PAPER_C / "output" / "paper_sediment_sensitivity.json"
# the manuscript folder, not OUT.parents[1]: OUT may be redirected to a scratch folder (PAPERC_FIG_OUT)
MACROS = paths.PAPER / "numbers_paper_sediment.tex"
# rows top to bottom in the site order of every other float: the Grand Banks, the gravel shelves, the shallow seas
# (paper_sediment.SENS_SITES tags)
SITES = [("grand_banks", "Grb", "Grand Banks"), ("celtic_sea", "Cel", "Celtic Sea"), ("nw_australia", "Nwa", "North-west Australia"),
         ("north_sea", "Nse", "North Sea"), ("persian_gulf", "Pgu", "Persian Gulf"), ("yellow_sea", "Yse", "Yellow Sea")]
# the choices drawn (paper_sediment.SENS_CASES tags): legend words, Okabe-Ito colour, marker. APL-UW, used in training, in black
CASES = [("handbook", "Run", "APL-UW (high frequency)", "#000000", "o"),
         ("shelf_table", "Table", "Kuperman shelf", "#0072B2", "s"),
         ("sand_field_both", "Field", "Zhou sand", "#E69F00", "D")]
# legend: a heading without a marker above the choices it names (key of the first choice under it)
HEADINGS = {"handbook": "Used in training", "shelf_table": "Low-frequency values"}
# in Table "sedsens" and not drawn (26 Nov 2026): the two single-parameter choices and the best receiver depth
NOT_DRAWN = ["sand_field_ratio", "gravel_table_ratio"]
# the table shows a dash for these although a run exists (the choice changes no sediment class there): none at present
HIDDEN: set = set()
X_MAX = 62.0                      # km; fixed, a little beyond the transect length (asserted)
ARROW_KM = 5.0                    # an arrow starts this far before the transect end


def num(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}"


def main() -> int:
    apply_style()
    sens = json.loads(SENS.read_text())
    S = sens["sites"]
    mac = dict(re.findall(r"\\newcommand\{\\(psdSens[A-Za-z]+)\}\{([^}]*?)\\xspace\}", MACROS.read_text()))
    length = max(v["transect_km"] for v in S.values())
    assert mac["psdSensTransectKm"] == num(length), (mac["psdSensTransectKm"], length)
    assert sens["threshold_db"] == 10, sens["threshold_db"]
    assert length < X_MAX, (length, X_MAX)

    W = COLUMN_WIDTH_IN
    left, right, bottom, top, row_h = 0.80, 0.10, 0.40, 0.19, 0.30
    H = bottom + len(SITES) * row_h + top
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, len(SITES) * row_h / H])
    n_c = len(CASES)
    slot = 0.24                                                  # vertical offset between choices within a row
    drawn = {}
    for i, (site, tag, title) in enumerate(SITES):
        cases = S[site]["cases"]
        for j, (case, ctag, label, col, mk) in enumerate(CASES):
            r = cases.get(case)
            in_table = f"psdSens{tag}{ctag}Cell" in mac and (site, case) not in HIDDEN
            if r is None or not in_table:
                continue
            y = i + (j - (n_c - 1) / 2) * slot
            a = r["start_depth"]["detection_ends_km"]
            assert mac[f"psdSens{tag}{ctag}Cell"] == ("full" if a is None else num(a)), (site, case, a)   # the drawn value equals the table cell
            if a is None:       # above the threshold to the end of the transect: an arrow across the end line, in the colour of the choice
                ax.annotate("", xy=(X_MAX - 0.2, y), xytext=(length - ARROW_KM, y), zorder=4, annotation_clip=False,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0))
            else:
                ax.plot([a], [y], marker=mk, ms=4.6 if mk == "o" else 4.2, mfc=col, mec="white", mew=0.4, ls="none", zorder=4, clip_on=False)
            drawn[(site, case)] = {"start_depth_km": a, "y": y}
        if i:
            ax.axhline(i - 0.5, color="0.85", lw=0.5, zorder=0)
    ax.axvline(length, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(length, -0.56, "Transect end", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_xlim(0.0, X_MAX)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylim(len(SITES) - 0.5, -0.5)
    ax.set_yticks(range(len(SITES)), [t.replace("North-west ", "North-west\n") for _, _, t in SITES])
    ax.tick_params(axis="y", length=0)
    for lab in ax.get_yticklabels():
        lab.set_linespacing(1.0)
    ax.set_xlabel("Detection range at the platform start depth (km)", labelpad=2)
    ax.grid(False)
    ax.xaxis.grid(True, color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    h, labels, heads = [], [], []
    for case, _, lab, c, mk in CASES:
        if case in HEADINGS:
            h.append(Line2D([], [], ls="none")); labels.append(HEADINGS[case]); heads.append(len(h) - 1)
        h.append(Line2D([], [], marker=mk, ms=4.6 if mk == "o" else 4.2, mfc=c, mec="white", mew=0.4, ls="none")); labels.append(lab)
    leg = ax.legend(h, labels, loc="lower right", bbox_to_anchor=(length / X_MAX - 0.02, 0.0),      # right edge just left of the transect end line, over the shallow seas; no marker lies in its rows (asserted)
                    frameon=False, fontsize=8, handlelength=1.0, handletextpad=0.4, labelspacing=0.3, borderpad=0.0, borderaxespad=0.25)
    for k in heads:
        leg.get_texts()[k].set_fontstyle("italic")
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(ax.transData.inverted())
    ylo, yhi = sorted((bb.y0, bb.y1))
    print(f"  legend: {bb.x0:.1f} to {bb.x1:.1f} km, rows {ylo:.2f} to {yhi:.2f}")
    under = [k for k, v in drawn.items() if ylo - 0.1 <= v["y"] <= yhi + 0.1 and (length if v["start_depth_km"] is None else v["start_depth_km"]) >= bb.x0 - 10.0]
    assert not under, ("a marker under or beside the legend", under)
    save(fig, NAME, exts=("pdf", "png"))
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({"source": str(SENS), "transect_km": length, "not_drawn": NOT_DRAWN + ["best_depth"],
                                                         "drawn": {f"{s}|{c}": v for (s, c), v in drawn.items()}}, indent=1) + "\n")
    print(f"drew {len(drawn)} values on {len(SITES)} transects; every value equals its table cell")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
