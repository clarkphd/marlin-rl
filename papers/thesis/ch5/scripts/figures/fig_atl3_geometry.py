"""Experiment-geometry schematic: the modelling choices in one diagram.

Two standalone full-width panels; letters/subcaptions live in LaTeX
(fig_geometry_panels.tex / chapters/fig_geometry_panels_thesis.tex), not here:

  geometry_side.png  Side view of one transect: 0-4000 m water column, source
                     star at 763 m on the sound-channel axis of the
                     climatological-mean profile, real along-path SSP profiles
                     sketched every 100 km (sampled every 20 km in the model),
                     the identical flat 4000 m seabed, and the fixed 500 km
                     slice length (visual-review B1 fix, 2026-07-01: the stale
                     450/454 m swapped-data values and 600 km axis replaced by
                     the corrected 763 m source and fixed 500 km; review fix
                     2026-07-02: value-free legend labels — the numbers live
                     in the caption/Methods).
  geometry_plan.png  Plan view: the ATL3 box, one accepted transect (fixed
                     500 km) from a uniform-random start along a uniform-random
                     heading, plus one rejected draw whose 500 km path leaves
                     the box before 500 km (rejection sampling).
                     Simplification (2026-07-05): the explanatory annotations
                     are gone — the caption carries the sampling rules; the red
                     slice carries only a "500 km" label, accepted/rejected are
                     named in a frameless two-entry legend, and the side view's
                     length arrow is drawn in the same red so both panels share
                     the 500 km length object.

Built from the cached mean SSP + monthly box profiles; no PE run.
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from _style import fs, COLORS, WONG, OUTPUT_ATLANTIC, save_panel, style_axes, pdf_to_png, paper_style

# LaTeX-matched typography. JASA single-column figure (17 Jul 2026): both
# panels display at 3.37 in, so they are DESIGNED to crop to that width
# (design = 3.37 + the tight-bbox margin measured on the 5.5 in build:
# measured margins) and the rc font sizes render true on the page.
paper_style("full")
W_SIDE, W_PLAN = 3.43, 3.74

SEA = "#EAF3F8"
LON0, LON1, LAT0, LAT1 = -20.0, 0.0, -3.0, 3.0


def main():
    d = np.load(OUTPUT_ATLANTIC / "monthly_ssp_box.npz", allow_pickle=True)
    z, c = d["z"].astype(float), d["c"].astype(float)
    fin = np.isfinite(c).all(axis=0)
    z, c = z[fin], c[:, fin]
    rng = np.random.default_rng(3)

    # ---- side view ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(W_SIDE, 3.15))   # 2.3 -> 3.15: room for the four-row legend below (5 Sep 2026)
    L = 500.0
    ax.add_patch(mpatches.Rectangle((0, 0), L, 4000, facecolor=SEA, edgecolor="none"))
    ax.add_patch(mpatches.Rectangle((0, 4000), L, 320, facecolor=COLORS["seabed"],
                                    edgecolor="black", lw=0.6, hatch="//"))
    ax.axhline(0, color="black", lw=0.9)
    ax.axhline(763, color="#1F4E8C", ls=":", lw=1.0)
    # along-path SSP sketches: a random month's profile every 100 km (sampled every 20 km in the model)
    mi = rng.integers(0, c.shape[0], size=6)
    for k, x0 in enumerate(np.arange(50, L, 100.0)):
        prof = c[mi[k]]
        xs = x0 + (prof - prof.min()) / (prof.max() - prof.min()) * 55.0 - 27.0
        ax.plot(xs, z, color=WONG["blue"], lw=1.1, alpha=0.85)
        ax.plot([x0 - 27, x0 + 28], [4000, 4000], color="none")
    ax.plot([0], [763], marker="*", ms=16, color="white", mec="black", mew=0.9, zorder=10,
            clip_on=False)
    # fixed-length arrow in the same red as the plan-view slice, so the two
    # panels visually share the one 500 km length object (2026-07-05)
    ax.annotate("", xy=(L, 3650), xytext=(0, 3650),
                arrowprops=dict(arrowstyle="<->", lw=1.2, color=WONG["vermilion"]))
    ax.text(L / 2, 3480, "500 km", fontsize=fs(10), ha="center",
            color=WONG["vermilion"])
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    # Value-free glyph key (review fix, 2026-07-02): the depths/values live in
    # the caption and Methods, not in the legend.
    handles = [
        Line2D([], [], marker="*", color="white", mec="black", mew=0.9, ms=13,
               ls="none", label="Source"),
        Line2D([], [], color="#1F4E8C", ls=":", lw=1.2,
               label="Sound-channel axis"),
        Line2D([], [], color=WONG["blue"], lw=1.3, label="Sampled profiles"),
        Patch(facecolor=COLORS["seabed"], edgecolor="black", hatch="//",
              label="Flat seabed"),
    ]
    # Legend BELOW the axes, two columns (E. Clark, 5 Sep 2026: at 13 pt the
    # in-axes box covered the whole plot).
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.27),
              ncol=1, frameon=False, handlelength=1.8, labelspacing=0.25,
              borderaxespad=0.0)   # one column: two columns at 13 pt were 4.7 in wide
    ax.set_xlim(0, L); ax.set_ylim(4320, -60)
    style_axes(ax, xlabel="Range (km)", ylabel="Depth (m)")
    out = OUTPUT_ATLANTIC / "geometry_side.pdf"
    save_panel(fig, out)
    pdf_to_png(out)

    # ---- plan view ----------------------------------------------------------
    # Sampling scheme: every slice is a FIXED
    # 500 km path from a uniform-random start along a uniform-random heading;
    # any draw whose 500 km path would leave the box before 500 km is REJECTED
    # and re-drawn, so every kept slice is exactly 500 km and lies inside the box.
    SLICE_KM = 500.0

    def _endpoint(lon0, lat0, az_deg, length_km=SLICE_KM):
        az = np.deg2rad(az_deg)
        cos_lat = np.cos(np.deg2rad(lat0))
        return (lon0 + length_km * np.sin(az) / (111.0 * cos_lat),
                lat0 + length_km * np.cos(az) / 111.0)

    fig, ax2 = plt.subplots(figsize=(W_PLAN, 2.05))
    ax2.add_patch(mpatches.Rectangle((LON0, LAT0), LON1 - LON0, LAT1 - LAT0,
                                     facecolor=SEA, edgecolor="black", lw=1.0, ls="--"))

    # Accepted example: fixed 500 km, start well inside, heading mostly E — the
    # whole path stays inside the box.
    x0, y0, azd = -13.5, -1.4, 72.0
    x1, y1 = _endpoint(x0, y0, azd)                      # ends at (-9.2, 0.0), inside
    ax2.plot([x0, x1], [y0, y1], color=WONG["vermilion"], lw=1.8, zorder=5)
    ax2.plot([x0], [y0], marker="*", ms=13, color="white", mec="black", mew=0.8, zorder=6)

    # Rejected example: fixed 500 km from a start near the north edge, heading N —
    # the path crosses the box boundary before 500 km, so this draw is discarded.
    xr0, yr0, azr = -6.0, 1.6, 20.0
    xr1, yr1 = _endpoint(xr0, yr0, azr)                  # ends at (-4.5, 5.8), outside
    ax2.plot([xr0, xr1], [yr0, yr1], color="#8A8A8A", lw=1.4, ls="--", zorder=4)
    ax2.plot([xr0], [yr0], marker="*", ms=11, color="white", mec="#8A8A8A", mew=0.8,
             zorder=5)
    # mark where the rejected path leaves the box (top edge, ~165 km along)
    t_top = (LAT1 - yr0) / (yr1 - yr0)
    xc = xr0 + t_top * (xr1 - xr0)
    ax2.plot([xc], [LAT1], marker="x", ms=7, color="#8A8A8A", mew=1.4, zorder=6)

    # minimal labelling (2026-07-05): only the length on the red slice — the
    # sampling rules live in the caption, accepted/rejected in the legend below
    ax2.text((x0 + x1) / 2 - 0.15, (y0 + y1) / 2 + 0.22, "500 km", fontsize=fs(9),
             color=WONG["vermilion"], ha="center", va="bottom",
             rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)),
             rotation_mode="anchor", transform_rotates_text=True, zorder=6)
    # One word each (not a mix of "slice" and "draw").
    handles2 = [
        Line2D([], [], color=WONG["vermilion"], lw=1.8, label="Accepted"),
        Line2D([], [], color="#8A8A8A", lw=1.4, ls="--", label="Rejected"),
    ]
    ax2.legend(handles=handles2, loc="lower center", ncol=2, frameon=False,
               fontsize=fs(9), handlelength=1.9, columnspacing=1.6, borderaxespad=0.1)
    # box coordinates read off the axes (and live in the caption/Methods)
    ax2.text(-14.5, 0.2 + LAT1, "ATL3 box", fontsize=fs(9), ha="center")
    ax2.set_xlim(LON0 - 1.6, LON1 + 1.6); ax2.set_ylim(LAT0 - 1.8, LAT1 + 2.3)
    style_axes(ax2, xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    out = OUTPUT_ATLANTIC / "geometry_plan.pdf"
    save_panel(fig, out)
    pdf_to_png(out)
    print("saved geometry_side / geometry_plan")


if __name__ == "__main__":
    main()
