"""Measured 3-day forecast error of sound speed beside the published error and the selected fields (Paper C, forecast check).

One panel group, one panel per site with in situ profiles that sample the water of the site: ATL3, the North-east
Pacific, the Indian Ocean (profiling floats and one mooring within 300 km, to 2000 m) and the Yellow Sea (shelf
profiles). Each panel draws root-mean-square sound speed error against depth on the model levels:

  orange, markers   forecast minus observation at a lead of three days: the Class 4 verification files of the Mercator
                    1/12 degree global system (PSY4V3R1 2019 to 2023, GLO12V4 2024), forecast slot 3 (validity day minus
                    base day), drawn at the levels with at least 20 profiles;
  black, dashed     sigma_c(z), the published forecast error as used for the selection (stored with the sets);
  blue              the 200 generated fields of every held-out reference date against the water of that date.

The Grand Banks, Celtic Sea and North-west Australia sites are not drawn: the profiles within 300 km of those sites
lie in deeper water off the shelf (median deepest observation near 1900 m) and do not sample the shelf water of the
site. No profile lies within 300 km of the North Sea or Persian Gulf sites. All seven sites with profiles are in
output/paper_forecastcheck.json.

Depth axis: cube-root scale from the surface to 2000 m (the scale of the selection figure, fig:sampling; profiling
floats end near 2000 m).

  - the four panels share one depth axis and one error axis with fixed limits (0 to X_MAX), so the sites compare
    directly; the Yellow Sea lines end at its deepest level with water and the seabed is drawn as a line (midway to the
    first level without water). Until then the Yellow Sea had a linear depth axis of its own;
  - the depth axis is labelled "Depth (m)" once, on the first panel; the ticks show the scale;
  - the legend strip above the panels is gone: the legend stands inside the Yellow Sea panel, below the seabed, where
    no data lie. Its entries are words (no sigma_c(z)), name the fields "estimated sound speed fields" and say over what
    each root-mean-square is taken.

Revision of 6 Dec 2026 m: the legend entries are "Measured three-day forecast error", "Modelled three-day forecast
error" (sigma_c(z), was "Published...") and "Generated sound speed fields" (was "Estimated sound speed fields, over
fields and dates"); no "estimate" is drawn. The sets over which each root-mean-square is taken are stated in the
caption. Data and layout rules are unchanged.

Everything drawn is read from output/paper_forecastcheck.json, written by experiments/paper_c/paper_forecastcheck.py
(run that first). Nothing is filtered or smoothed here.

Writes figures/generated/paper_forecastcheck.{pdf,png}, the panels paper_forecastcheck_{a,b,c,d}.{pdf,png} and
paper_forecastcheck_panels.tex. No letters are drawn in the images. The former legend strip
paper_forecastcheck_legend is no longer written or included.
"""
from __future__ import annotations

import thesis_shim  # THESIS: output redirect, thesis widths and lettering; import first

import json
import sys
from pathlib import Path

sys.path.insert(0, str((thesis_shim.FIGS / "fig_paper_forecastcheck.py").resolve().parent))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from style import COLORS, INK, MIN_TEXT_PT, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "paper_forecastcheck"
PANELS = [("a", "atl3", "ATL3"), ("b", "ne_pacific", "North-east Pacific"), ("c", "indian_ocean", "Indian Ocean"), ("d", "yellow_sea", "Yellow Sea")]
# 1 Dec 2026: estimate and measured take their own pair from cur5_common.py (were the deep-water and sand-shelf group
# colours #2E86AB and #F18F01); the names BLUE and ORANGE are historical
from cur5_common import ESTIMATE_COLOR as BLUE, MEASURED_COLOR as ORANGE  # noqa: E402
DASH = (0, (5, 2.2))
Z_DEEP = 2000.0
MIN_PROFILES = 20
X_MAX = 8.0                      # fixed error axis of every panel (m/s); asserted against the largest value drawn
Z_TICKS = [0, 10, 100, 500, 1000, 2000]
# 1 Dec 2026: one term for every line, the root-mean-square error of the axis; no "one standard deviation", no
# "selected" (a process word the reader cannot place) 6 Dec 2026 m: shorter names. The dashed line is the "modelled"
# three-day forecast error (it comes from the published model errors), the fields are "generated", never "estimated"
# ("you're producing them, then you're not estimating them"); what each root-mean-square is taken over ("over observed
# profiles", "over fields and dates") moved to the caption
LEGEND = ["Measured three-day\nforecast error",
          "Modelled three-day\nforecast error",
          "Generated sound\nspeed fields"]


def arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], float)


def main() -> int:
    R = json.loads((PAPER_C / "output" / "paper_forecastcheck.json").read_text())
    if not R.get("class4"):
        print("no Class 4 data in output/paper_forecastcheck.json: no figure")
        return 1
    apply_style()
    W = min(TEXT_WIDTH_IN, 6.70)          # the four panels also fit side by side in the one-column draft class
    top, ax_h, xlab = 0.06, 3.00, 0.66   # THESIS: taller (was 2.30), three-line axis title
    H = top + ax_h + xlab
    fig = plt.figure(figsize=(W, H))
    x0, gap, right = 0.52, 0.16, 0.08     # one depth axis: tick labels and the label on the first panel only
    w = (W - x0 - right - 3 * gap) / 4
    axes = []
    numbers = {}
    seabed = None
    for i, (key, site, name) in enumerate(PANELS):
        ax = fig.add_axes([(x0 + i * (w + gap)) / W, xlab / H, w / W, ax_h / H])
        S, P, A = R["sites"][site], R["paper_fields"][site], R["class4"]["sites"][site]
        z, wet = np.array(S["depth_m"], float), np.array(S["wet"], bool)
        sigma, sel = np.array(S["sigma_c"], float), arr(P["rms_by_level"])
        real, n = arr(A["fc_obs"]["rms_by_level"]), np.array(A["fc_obs"]["n_by_level"])
        m = wet & (z <= Z_DEEP)
        mr = m & np.isfinite(real) & (n >= MIN_PROFILES)
        ax.plot(sel[m], z[m], color=BLUE, lw=1.5, zorder=4)
        ax.plot(sigma[m], z[m], color="white", lw=2.0, zorder=5)
        ax.plot(sigma[m], z[m], color=INK, lw=0.9, ls=DASH, zorder=6)
        ax.plot(real[mr], z[mr], color=ORANGE, lw=1.2, marker="o", ms=2.4, mfc=ORANGE, mec=ORANGE, zorder=7)
        hi = float(np.nanmax(np.concatenate([sel[m], sigma[m], real[mr]])))
        assert hi < X_MAX, (site, hi, "a drawn error exceeds the fixed error axis")
        ax.set_xlim(0.0, X_MAX)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
        ax.set_yscale("function", functions=(np.cbrt, lambda v: np.power(v, 3.0)))
        ax.set_ylim(Z_DEEP, 0.0)
        ax.set_yticks(Z_TICKS, [str(v) for v in Z_TICKS])
        ax.set_yticks([50, 200], minor=True)
        ax.tick_params(axis="y", which="minor", length=2.0, labelleft=False)
        if i == 0:
            ax.set_ylabel("Depth (m)", labelpad=2)
        else:
            ax.tick_params(axis="y", which="both", labelleft=False)
        ax.set_xlabel("Root-mean-square\nsound speed error\n($\\mathrm{m\\,s^{-1}}$)", labelpad=1, linespacing=1.0)
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if not wet[z <= Z_DEEP].all():
            # the seabed of the model column lies between its deepest level with water and the first level without
            assert seabed is None, "the legend stands below the seabed of one panel only"
            z_bed = 0.5 * (float(z[wet][-1]) + float(z[~wet][0]))
            ax.axhline(z_bed, color=INK, lw=0.8, zorder=3)
            # THESIS: the name hangs below the seabed line (the paper sets it above the line): in the narrower thesis panel the
            # 9 pt word above the line would touch the deepest markers of the measured error
            ax.annotate("Seabed", xy=(X_MAX, z_bed), xytext=(0, -2), textcoords="offset points", ha="right", va="top", color=INK)
            seabed = (ax, z_bed)
        else:
            # 26 Nov 2026: at the deep-water sites the model column has water below the axis, so the seabed is named at
            # the foot of the panel instead of drawn
            assert float(z[wet][-1]) > Z_DEEP, (site, "no water below the axis, yet no seabed drawn")
            ax.annotate("Seabed below\n2000 m", xy=(X_MAX, Z_DEEP), xytext=(-2, 3), textcoords="offset points", ha="right", va="bottom",
                        color=INK, linespacing=1.0, zorder=8)
        axes.append(ax)
        numbers[site] = {"profiles": A["profiles"], "levels_drawn": int(mr.sum()), "deepest_level_drawn_m": float(z[mr][-1]) if mr.any() else None,
                         "x_max": X_MAX, "largest_value_drawn": hi}
    # the legend inside the panel with a seabed above 2000 m (the Yellow Sea), below the seabed, where no data lie
    assert seabed is not None, "no panel with a seabed above 2000 m: no empty space for the legend"
    ax_l, z_bed = seabed
    handles = [Line2D([], [], color=ORANGE, lw=1.2, marker="o", ms=2.4), Line2D([], [], color=INK, lw=0.9, ls=DASH), Line2D([], [], color=BLUE, lw=1.5)]
    legend = ax_l.legend(handles, LEGEND, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, handlelength=1.2, handletextpad=0.4,
                         borderpad=0.0, borderaxespad=0.4, labelspacing=0.6)
    for t in legend.get_texts():
        t.set_linespacing(1.0)
    fig.canvas.draw()
    bb = legend.get_window_extent().transformed(ax_l.transData.inverted())
    ab = legend.get_window_extent().transformed(ax_l.transAxes.inverted())
    assert min(bb.y0, bb.y1) > z_bed * 1.25, ("the legend reaches the seabed line", bb.y0, bb.y1, z_bed)
    assert ab.x1 <= 1.0, ("the legend is wider than its panel", ab.x1)
    save(fig, NAME, exts=("pdf",))
    sizes = save_panels(fig, [(k, [ax]) for (k, _, _), ax in zip(PANELS, axes)], NAME, exts=("pdf",))
    tex = ["% generated by experiments/paper_c/figures/fig_paper_forecastcheck.py; do not edit"]
    for j, (k, site, name) in enumerate(PANELS):
        end = "\\hfill" if j < len(PANELS) - 1 else ""
        tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                   f"    \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                   f"    \\caption{{{name}.}}\\label{{fig:forecastcheck_{k}}}\n"
                   f"  \\end{{subfigure}}{end}")
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    thesis_shim.publish([f"{NAME}_{k}" for k in "abcd"])   # THESIS
    print("wrote", OUT / f"{NAME}_panels.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
