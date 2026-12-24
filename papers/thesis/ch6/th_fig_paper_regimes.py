#!/usr/bin/env python
"""The four propagation regimes of the nine sites at 15 Hz (Paper C figure revision of 20 Nov 2026, Fig. "regimes"; it
replaces the nine site panels of fig:site_map and keeps a smaller map of all nine sites).

Revision of 6 Dec 2026. Two figures: Fig. sites (one column, label fig:sites, paper_regimes_map.{pdf,png}): the nine
sites on a world map, the four regimes told by marker shape and colour (cur5_common.REGIME_MARKER, REGIME_LABEL),
with the regime key under the map and no other key entry; the four sites of Fig. regimes are named in bold. It
replaces sub-figure (a), fig:regimes_a, which no longer exists. Fig. regimes (figure*, label fig:regimes,
paper_regimes_panels.tex): the four rows below, with a key of their own (paper_regimes_key) directly above the
propagation loss column, left-aligned with those axes: the colour bar (detection threshold marked on it), the
source, the detection threshold contour and the seabed sediments. Every key entry belongs to the propagation loss
panels; nothing of the key sits over the profile column. The eight sub-figure labels keep their names
(fig:regimes_b, _c, _e, _f, _h, _i, _k, _l); they now print (a) to (h). The numbers (paper_regimes_numbers.json,
numbers_paper_figregimes.tex) are unchanged. One row per group, for one site of the group (ATL3, Grand Banks, Celtic
Sea, North Sea), two panels: 1 the sound speed profile of the transect; 2 propagation loss against range and depth
with two contours: the detection limit (source level - noise level - detection threshold = 90 dB, read from the
field file; solid) and the input limit (source level - noise level - 30 dB upper limit of the signal-to-noise ratio
input = 70 dB; dotted). Revision of 23 Nov 2026: the dotted input-limit contour and its key entry are removed; its
numbers are still computed for the \\prg macros. Revision of 25 Nov 2026: the broken cut-off depth line and its key
entry are removed (no enhanced propagation is visible above it); the cut-off depths are still read for the \\prg
macros (DeeperCutPct). Revision of 21 Nov 2026 (referee): the third panel of each row (signal-to-noise ratio along
the transect at the start depth of the vehicle, a cut through panel 2) is no longer drawn; the input-limit contour
on panel 2 replaces it. The sub-figure labels of the panels that remain are unchanged (fig:regimes_b, _c, _e, _f,
_h, _i, _k, _l); the labels fig:regimes_d, _g, _j and _m no longer exist. The numbers of the cut at the start depth
(100 m, or a quarter of the water depth where that is shallower) are still computed, because the text of the
manuscript uses them (\\prg macros).

Plotting only. Everything drawn is read from
  output/cur5_site_acoustics_fields.npz   written by fig_cur5_site_acoustics.py --compute (10 Nov 2026): per site one
        parabolic-equation computation with the environment's own calls on a 1.5625 m by 25 m grid, 15 Hz, source at 5 %
        of the domain from the south-west corner at the source depth rule (500 m, or half the water depth), transect to
        the opposite corner (58.8 km) over the GEBCO seabed with the sediment classes along it; the water is the one
        domain-mean profile of 24 August 2025 (held-out block, index 22) at every range;
  output/paper_sites.json                 (paper_sites.py) the cut-off depth at 15 Hz per sediment class, as in Table I
        of the manuscript;
  sites.py, fig_sites.py                  site positions and names.
The North Sea stands for the fourth group: on its transect the ratio falls to the threshold 2.6 km from the source,
so the Persian Gulf is not needed.

Writes figures/generated/paper_regimes_map.{pdf,png} (Fig. sites), paper_regimes.{pdf,png} (the composite of Fig.
regimes), its panels paper_regimes_{b,c,e,f,h,i,k,l}.{pdf,png} and key paper_regimes_key.{pdf,png},
paper_regimes_panels.tex (the key, then subfigures with sub-captions), paper_regimes_numbers.json and, in the
manuscript folder, numbers_paper_figregimes.tex (prefix \\prg).
"""
from __future__ import annotations

import thesis_shim  # THESIS: output redirect, thesis widths and lettering; import first

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = (thesis_shim.FIGS / "fig_paper_regimes.py").resolve().parent
sys.path.insert(0, str(HERE))

NAME = "paper_regimes"
PAPER_C = HERE.parent
FIELDS = PAPER_C / "output" / "cur5_site_acoustics_fields.npz"
SITES_JSON = PAPER_C / "output" / "paper_sites.json"
MANUSCRIPT = thesis_shim.PAPER   # read only (numbers_paper_design.tex); the macro file of this script goes to the staging folder
MACROS = MANUSCRIPT / "numbers_paper_figregimes.tex"

ROWS = [("atl3", "ATL3", "Atl"), ("grand_banks", "Grand Banks", "Grb"), ("celtic_sea", "Celtic Sea", "Cel"), ("north_sea", "North Sea", "Nse")]
NINE = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
# the four site groups of the manuscript (paper_records.GROUPS): label, marker, colour
GROUP_OF = {"atl3": "deep", "ne_pacific": "deep", "indian_ocean": "deep", "grand_banks": "sand", "celtic_sea": "gravel",
            "nw_australia": "gravel", "north_sea": "shallow", "persian_gulf": "shallow", "yellow_sea": "shallow"}
# 1 Dec 2026: colours from cur5_common.GROUP_COLOR, the earth-tone family of the site groups (were #2E86AB, #F18F01,
# #2CA58D = the Stage 2 colour, #A23B72)
from cur5_common import GROUP_COLOR as _GC  # noqa: E402
GROUPS = {"deep": ("Deep water",   # "Deep water" as in the text and Table II
           "o", _GC["deep"]), "sand": ("Sand shelf", "s", _GC["sand"]),
          "gravel": ("Gravel shelf", thesis_shim.GROUP_MARKER["gravel"], _GC["gravel"]), "shallow": ("Shallow sea", "D", _GC["shallow"])}
# THESIS: the gravel shelf is a pentagon (the triangle is the platform start in the thesis)
# sediment classes on the four transects: sediment-to-water sound speed ratio, name, colour, hatching
SEDIMENTS = [(0.98, "Clay", "#E6DCC6", None), (1.1782, "Sand", "#E0A93B", "....."), (1.8, "Gravel", "#9A8572", "xxxx")]
SED_KEY = {"Clay": "clay", "Sand": "sand", "Gravel": "gravel"}
START_DEPTH_M, START_FRACTION = 100.0, 0.25      # vehicle start depth rule (platform.random_depth_m, PLATFORM_SHALLOW_FRACTION)
DETECT_DB, LIMIT_DB = 10.0, 30.0                 # detection threshold; upper limit of the signal-to-noise ratio input
DESIGN_MACROS = MANUSCRIPT / "numbers_paper_design.tex"   # \dvSnrLimitDb: the input limit as paper_design.py reads it from constants.py
# sub-figure labels per row (profile and seabed, propagation loss); d, g, j and m were the third panels, removed on 21 Nov 2026
ROW_LETTERS = [("b", "c"), ("e", "f"), ("h", "i"), ("k", "l")]
LIMIT_DOTS = (0, (1.0, 1.2))                     # dash pattern of the input-limit contour (in line widths)
#: Revision of 1 Dec 2026: the vehicle start depth, at which the ranges of Section II-B are read, is drawn on every
#: propagation loss panel; every sound speed axis spans the same SPAN_C, so that the depth change of sound speed reads on
#: one scale in all four rows.
START_KW = dict(color="white", lw=0.9, ls=(0, (3.0, 2.0)))
SPAN_C = 70.0                                    # m/s: the ATL3 profile (1480 to 1550), the widest of the four
#: Revision of 6 Dec 2026: the figure is split. Fig. sites (one column, MAP_NAME) is the map with the regime key only;
#: Fig. regimes (figure*) keeps the four rows and gets a key of its own above the propagation loss column (in):
MAP_NAME = f"{NAME}_map"
# THESIS: the propagation loss column is 3.75 in wide on the thesis page (4.94 in in the paper), and the colour bar label
# is 9 pt: the colour bar is narrower (1.50 in, was 2.05) and the gap to the legend entries smaller (0.22 in, was 0.30),
# so that the same key (same entries, same order) still spans the propagation loss column only.
KEY_H = 0.62                                     # height of the key strip
KEY_CB_Y, KEY_CB_W = 0.42, 1.50                  # colour bar: bottom above the strip foot, width
KEY_GAP = 0.22                                   # colour bar to the legend entries
KEY_TOP_PAD, KEY_LINE = 0.03, 0.165              # legend entries: top margin, line pitch
#: THESIS: Fig. sites is a figure of its own in the thesis as in the paper; drawn 4.20 in wide (the paper's column is
#: 3.49 in), the map 1.33 in high (was 1.10), with the thesis markers of the site groups (gravel shelf: pentagon)
MAP_W_IN, MAP_H_IN = 4.20, 1.33


def first_run_end(x: np.ndarray, mask: np.ndarray) -> float | None:
    """The x at which the mask first turns false after holding from the start; None if it never does."""
    off = np.flatnonzero(~mask)
    return None if not len(off) else float(x[off[0]])


def main() -> int:
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    import style
    from style import INK, MARKER_SOURCE_PLOT, PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, depth_axis_km, save, save_panels

    d = np.load(FIELDS)
    meta = json.loads(str(d["meta"]))
    S = json.loads(SITES_JSON.read_text())["sites"]
    stars = {meta["sites"][s]["pl_star_db"] for s, _, _ in ROWS}
    assert len(stars) == 1
    pl_star = stars.pop()
    level = meta["sites"]["atl3"]["source_level_db"] - meta["sites"]["atl3"]["noise_level_db"]
    assert abs(level - pl_star - DETECT_DB) < 1e-9 and meta["freq_hz"] == 15.0
    dates = {meta["sites"][s]["profile_date"] for s, _, _ in ROWS}
    assert len(dates) == 1
    # the input limit: the upper bound of the signal-to-noise ratio input (NORM_BOUNDS["snr"] of marlin/constants.py),
    # checked against the macro that paper_design.py writes from that file
    found = re.search(r"\\newcommand\{\\dvSnrLimitDb\}\{([0-9.]+)", DESIGN_MACROS.read_text())
    assert found and float(found.group(1)) == LIMIT_DB, "the 30 dB input limit of this script differs from \\dvSnrLimitDb"
    pl_limit = level - LIMIT_DB                    # propagation loss at which the ratio equals the input limit

    apply_style()
    plt.rcParams["axes.grid"] = False
    plt.rcParams["hatch.linewidth"] = 0.45
    W = TEXT_WIDTH_IN
    halo_w = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    contour_fx = [patheffects.withStroke(linewidth=1.4, foreground="black")]
    # The two contours differ in line style and in ink: detection limit solid white edged black, input limit dotted black.
    # The dotted contour needs no edge: it lies on one colour of the scale (the loss of the input limit) in every panel,
    # and at ATL3 it follows narrow lobes radiating from the source, which an edged line would cover.
    detect_kw = dict(color="white", lw=0.6, path_effects=contour_fx)
    limit_kw = dict(color="black", lw=0.9, ls=LIMIT_DOTS)

    # Fig. sites (6 Dec 2026): the map of the nine sites is its own one-column figure, with the regime key only
    save_site_map(halo_w)

    # Layout (in) of Fig. regimes. The page is tiled by cells that LaTeX sets without gaps: the key of the propagation
    # loss panels on top, then four rows of two cells. `cap` is the room LaTeX gives each row of sub-captions; it only
    # spaces the composite.
    ah, mt, mb, mb_last, cap = 0.80, 0.06, 0.17, 0.50, 0.22   # THESIS: axes 0.80 in high (was 0.66), mb_last 0.50 (was 0.47)
    # 25 Nov 2026: the seabed strip beside each profile is removed (the propagation loss panel shows the seabed); the
    # profile cell narrows and the propagation loss panel takes the width; the cut-off depth moves onto that panel.
    ml_a, prof_w, mr = 0.52, 0.92, 0.20   # the cell is wide enough for a one-line sub-caption   THESIS: was 0.50, 0.98, 0.20
    ml_b = 0.52                           # THESIS: 0.52 (was 0.50), room for the 9 pt depth label
    w_a = ml_a + prof_w + mr
    w_b = W - w_a
    pl_w = w_b - ml_b - 0.10
    key_h = KEY_H
    row_h = [mt + ah + (mb_last if k == len(ROWS) - 1 else mb) for k in range(len(ROWS))]
    H = key_h + sum(row_h) + len(ROWS) * cap
    top_y = H - key_h
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    def cell(x, y, w, h):
        """An invisible frame that fixes the saved size of a panel to its cell."""
        return fig.add_artist(Rectangle((x / W, y / H), w / W, h / H, transform=fig.transFigure, fill=False, ec="none", lw=0))

    # ── the key of the propagation loss panels, directly above them ─────────────────────────────────────────────── 6
    # Dec 2026: every entry of the key belongs to the propagation loss panels, so the key spans their column only,
    # left-aligned with their axes; the profile column needs no key (its frame colour is the regime of Fig. sites).
    # Left: the colour bar with the detection threshold marked on it; right: the source, the detection threshold contour
    # and the seabed sediments.
    x_pl = w_a + ml_b                                      # left edge of the propagation loss axes
    cb_w = KEY_CB_W
    cax = fig.add_axes(rect(x_pl, top_y + KEY_CB_Y, cb_w, 0.08))
    kw = dict(frameon=False, fontsize=8, handletextpad=0.45, labelspacing=0.28, borderaxespad=0.0, borderpad=0.0, alignment="left")
    kx = x_pl + cb_w + KEY_GAP
    ktop = top_y + key_h - KEY_TOP_PAD
    h_mark = [Line2D([], [], **MARKER_SOURCE_PLOT, label="Source")]
    leg_m = fig.legend(handles=h_mark, loc="upper left", bbox_to_anchor=(kx / W, ktop / H), handlelength=2.0, **kw)
    # 23 Nov 2026: the dotted 30 dB input-limit contour is no longer drawn; only the detection limit remains. 6 Dec
    # 2026: named as in the text (the detection limit, the propagation loss at which the signal-to-noise ratio equals
    # the detection threshold) and by its loss, which the white mark on the colour bar beside it shows
    h_snr = [Line2D([], [], label=f"Detection limit ({pl_star:.0f} dB)", **detect_kw)]
    leg_r = fig.legend(handles=h_snr, loc="upper left", bbox_to_anchor=(kx / W, (ktop - KEY_LINE) / H), handlelength=2.0, **kw)
    h_sed = [Patch(fc=col, ec="0.3", lw=0.4, hatch=hatch, label=lab_) for _, lab_, col, hatch in SEDIMENTS]
    sed_t = fig.text(kx / W, (ktop - 2 * KEY_LINE) / H, "Seabed:", ha="left", va="top", fontsize=8, color=INK)
    fig.canvas.draw()
    x_sed = kx + sed_t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.08
    leg_s = fig.legend(handles=h_sed, loc="upper left", bbox_to_anchor=(x_sed / W, (ktop - 2 * KEY_LINE) / H), ncol=3,
                       handlelength=1.3, handleheight=0.9, columnspacing=0.8, **kw)
    fig.canvas.draw()                                      # "Seabed:" on the line of the sediment names
    yc = leg_s.get_texts()[0].get_window_extent(fig.canvas.get_renderer())
    sed_t.set(y=0.5 * (yc.y0 + yc.y1) / fig.bbox.height, va="center")
    panels = []
    # ── the four sites ────────────────────────────────────────────────────────────────────────────────────────────
    nums, pcm = {}, None
    caps = {}
    y_top = top_y
    for k, (site, title, tag) in enumerate(ROWS):
        m = meta["sites"][site]
        last = k == len(ROWS) - 1
        cy = y_top - cap - row_h[k]
        y_top = cy
        y0 = cy + (mb_last if last else mb)
        _, _, gcol = GROUPS[GROUP_OF[site]]
        g = d[f"{site}__pl_grid"].astype(float)
        rg, zg = d[f"{site}__ranges_m"] / 1e3, d[f"{site}__depths_m"]
        rs, hs = d[f"{site}__section_r_m"] / 1e3, d[f"{site}__section_h_m"]
        ssr = d[f"{site}__section_ssr"]
        deep = float(hs.max()) > 1000.0
        zbot = float(hs.max()) * (1.04 if deep else 1.15)
        ratios = np.array([q[0] for q in SEDIMENTS])
        cls_i = np.abs(ssr[:, None] - ratios[None, :]).argmin(axis=1)
        assert np.abs(ssr - ratios[cls_i]).max() < 1e-3, f"{site}: a sediment class outside SEDIMENTS on the transect"
        sz = float(m["source_m"][2])
        xmax = float(rs[-1])

        def seabed(ax):
            for i, (_, _, col, hatch) in enumerate(SEDIMENTS):
                if (cls_i == i).any():
                    ax.fill_between(rs, hs, zbot, where=cls_i == i, step="mid", facecolor=col, edgecolor="0.3", hatch=hatch, lw=0, zorder=4)
            ax.plot(rs, hs, color="0.3", lw=0.5, zorder=4)
            ax.plot([0.0], [sz], **MARKER_SOURCE_PLOT, zorder=6, clip_on=False)
            ax.set_xlim(0, xmax)
            ax.set_ylim(zbot, 0)
            ax.set_xticks([0, 20, 40])

        def depth_axis(ax):
            if deep:
                depth_axis_km(ax, "Depth (km)")
                ax.set_yticks([0, 2000, 4000])
            else:
                ax.set_ylabel("Depth (m)")
                ax.set_yticks([0, 50, 100] if zbot > 100 else [0, 25, 50, 75] if zbot > 80 else [0, 25, 50])
            ax.yaxis.set_label_coords(-0.36 / ax.get_position().width / W, 0.5)

        # 1: sound speed profile (the seabed strip beside it was removed on 25 Nov 2026)
        x_a = 0.0
        axp = fig.add_axes(rect(x_a + ml_a, y0, prof_w, ah))
        zp, cp = d[f"{site}__profile_z_m"], d[f"{site}__profile_c_m_s"]
        w = zp <= float(hs.max())
        axp.plot(cp[w], zp[w], color=INK, lw=1.1)
        # the axis start on a multiple of 10 m/s that holds the profile, closest to centring it
        mid = 0.5 * (cp[w].min() + cp[w].max())
        fits = [lo_ for lo_ in range(int(cp[w].max() - SPAN_C) // 10 * 10, int(cp[w].min()) + 10, 10)
                if lo_ <= cp[w].min() and cp[w].max() <= lo_ + SPAN_C]
        lo = min(fits, key=lambda v: abs(v + 0.5 * SPAN_C - mid)) if fits else math.floor((mid - 0.5 * SPAN_C) / 5) * 5
        hi = lo + SPAN_C
        assert lo <= cp[w].min() and cp[w].max() <= hi, f"{site}: the profile exceeds the {SPAN_C:.0f} m/s axis"
        axp.set_xlim(lo, hi)
        axp.set_xticks([lo, hi])
        for lab_, ha in zip(axp.get_xticklabels(), ("left", "right")):
            lab_.set_horizontalalignment(ha)
        axp.set_ylim(zbot, 0)
        depth_axis(axp)
        for sp in axp.spines.values():       # the colour of the site group on the frame of the profile
            sp.set_edgecolor(gcol)
            sp.set_linewidth(1.2)
        # cut-off depth of the first mode at 15 Hz over each sediment class of the transect (Table I: paper_sites.json)
        cut = {e["class"]: e.get("cutoff_depth_m_at_15hz") for e in S[site]["sediment"]}
        hcut = np.array([cut.get(SED_KEY[SEDIMENTS[i][1]]) or np.nan for i in cls_i], float)
        # 2: propagation loss with the detection limit and the input limit
        x_b = w_a
        axl = fig.add_axes(rect(x_b + ml_b, y0, pl_w, ah))
        sr, sd = (2, 3) if deep else (1, 1)     # the deep field is thinned for the image (every second range, third depth)
        gi, ri, zi = g[::sr, ::sd], rg[::sr], zg[::sd]
        r_e = np.concatenate([[0.0], 0.5 * (ri[1:] + ri[:-1]), [ri[-1] + 0.5 * (ri[-1] - ri[-2])]])
        ze = np.concatenate([[0.0], 0.5 * (zi[1:] + zi[:-1]), [zi[-1] + 0.5 * (zi[1] - zi[0])]])
        pcm = axl.pcolormesh(r_e, ze, gi.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="flat", rasterized=True)
        cs = axl.contour(rg, zg, g.T, levels=[pl_star], colors=detect_kw["color"], linewidths=detect_kw["lw"], zorder=3)
        cs.set(path_effects=contour_fx)
        seabed(axl)
        # 25 Nov 2026: the cut-off depth line is no longer drawn; hcut is kept for the numbers
        axl.set_xticks([0, 10, 20, 30, 40, 50])
        depth_axis(axl)
        # the signal-to-noise ratio at the start depth of the vehicle: not drawn since 21 Nov 2026, computed for the macros
        h_r = np.interp(rg, rs, hs)
        z_v = np.minimum(START_DEPTH_M, START_FRACTION * h_r)
        j = np.clip(np.searchsorted(zg, z_v) - 1, 0, len(zg) - 2)
        a = (z_v - zg[j]) / (zg[j + 1] - zg[j])
        idx = np.arange(len(rg))
        snr = level - ((1 - a) * g[idx, j] + a * g[idx, j + 1])
        # the start depth line is not drawn since 5 Dec 2026; z_v and snr are kept for the numbers
        if last:
            axp.set_xlabel("Sound speed\n" + r"($\mathrm{m\,s^{-1}}$)", labelpad=1, linespacing=1.05)
            axl.set_xlabel("Range (km)", labelpad=1)
        for letter, arts, x_, w_, text in ((ROW_LETTERS[k][0], [axp], x_a, w_a, f"{title}: sound speed."),
                                           (ROW_LETTERS[k][1], [axl], x_b, w_b, f"{title}: propagation loss.")):
            panels.append((letter, arts + [cell(x_, cy, w_, row_h[k])]))
            caps[letter] = text
        # numbers of the row
        water = zg[None, :] < h_r[:, None]
        det, lim = snr > DETECT_DB, snr >= LIMIT_DB
        end_det = first_run_end(rg, det)
        back = None
        if end_det is not None and det[rg > end_det].any():
            runs = np.flatnonzero(det & (rg > end_det))
            # the first range beyond the gap from which the ratio stays above the threshold for 1 km or more
            for i0 in runs:
                i1 = np.searchsorted(rg, rg[i0] + 1.0)
                if i1 <= len(rg) and det[i0:i1].all():
                    back = float(rg[i0])
                    break
        nums[site] = {"tag": tag, "name": title, "group": GROUPS[GROUP_OF[site]][0], "profile_date": m["profile_date"], "source_depth_m": sz,
                      "transect_km": xmax, "seabed_m": [float(hs.min()), float(hs.max())],
                      "sediment_share_of_transect": {SEDIMENTS[i][1]: float((cls_i == i).mean()) for i in sorted(set(cls_i.tolist()))},
                      "cutoff_depth_m": {k_: v for k_, v in cut.items() if v},
                      "transect_deeper_than_cutoff_pct": 100.0 * float(np.nanmean(hs > hcut)) if np.isfinite(hcut).any() else None,
                      "receiver_depth_m": [float(z_v.min()), float(z_v.max())],
                      "limit_ends_km": float(rg[np.flatnonzero(lim)[-1]]),      # the largest range at or above 30 dB
                      "detection_ends_km": end_det, "detection_returns_km": back,
                      "transect_at_or_above_30db_pct": 100.0 * float(lim.mean()),
                      "transect_10_to_30db_pct": 100.0 * float((det & ~lim).mean()),
                      "transect_without_detection_pct": 100.0 * float((~det).mean()),
                      "water_section_detectable_pct": 100.0 * float((g[water] < pl_star).mean()),
                      # the input-limit contour over all depths: share of the water section inside it, and its largest range
                      "water_section_at_or_above_30db_pct": 100.0 * float((g[water] <= pl_limit).mean()),
                      "limit_contour_max_km": float(rg[np.flatnonzero(((g <= pl_limit) & water).any(axis=1))[-1]])}
    cb = fig.colorbar(pcm, cax=cax, extend="both", orientation="horizontal")
    cb.set_ticks([40, 60, 80, 100, 120])
    cb.ax.tick_params(labelsize=8)   # THESIS: 8 pt (was 7)
    cb.ax.axvline(pl_star, **detect_kw)
    cb.set_label("Propagation loss (dB re 1 m)", fontsize=9, labelpad=2)   # THESIS: 9 pt (was 8)
    panels.insert(0, ("key", [leg_m, leg_r, leg_s, sed_t, cax, cell(0, top_y, W, key_h)]))
    save(fig, NAME, exts=("pdf",))
    sizes = save_panels(fig, panels, NAME, exts=("pdf",), pad_pt=0.0)      # the cells tile the page: no padding
    # THESIS: the files the paper includes for Fig. sites (the map) and Fig. regimes (the key and the eight panels)
    thesis_shim.publish([MAP_NAME] + [f"{NAME}_{k}" for k in ("key", "b", "c", "e", "f", "h", "i", "k", "l")])
    plt.close(fig)

    date = dates.pop()
    (style.OUT / f"{NAME}_numbers.json").write_text(json.dumps({"detection_limit_db": pl_star, "input_limit_db": pl_limit, "frequency_hz": meta["freq_hz"], "profile_date": date,
                                                                "grid_m": [meta["field_dz_coeff"] * 100.0, meta["field_dr_coeff"] * 100.0],
                                                                "sites": nums}, indent=1) + "\n")
    tex = ["% generated by experiments/paper_c/figures/fig_paper_regimes.py; do not edit",
           "% Fig. regimes (figure*): the key of the propagation-loss panels above them, then one row per regime.",
           f"% The map of the nine sites is the one-column Fig. sites: \\includegraphics{{figures/generated/{MAP_NAME}.pdf}}",
           f"  \\includegraphics{{figures/generated/{NAME}_key.pdf}}% key of the propagation-loss panels ({sizes['key'][0]:.3f} in)"]
    for r in range(len(ROWS)):
        tex.append("")
        for c, k_ in enumerate(ROW_LETTERS[r]):
            tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k_][0]:.3f}in}}\\centering\n    \\includegraphics{{figures/generated/{NAME}_{k_}.pdf}}\n"
                       f"    \\caption{{{caps[k_]}}}\\label{{fig:regimes_{k_}}}\n  \\end{{subfigure}}" + ("%" if c < 1 else ""))
    (style.OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    write_macros(nums, date, pl_limit)
    for site, v in nums.items():
        print(f"  {site}: source {v['source_depth_m']:.0f} m, receiver {v['receiver_depth_m'][0]:.0f}-{v['receiver_depth_m'][1]:.0f} m; 30 dB ends "
              f"{v['limit_ends_km']}, detection ends {v['detection_ends_km']}, returns {v['detection_returns_km']} km; transect >= 30 dB "
              f"{v['transect_at_or_above_30db_pct']:.1f} %, 10 to 30 dB {v['transect_10_to_30db_pct']:.1f} %, none {v['transect_without_detection_pct']:.1f} %; "
              f"deeper than cut-off {v['transect_deeper_than_cutoff_pct']}")
    print("wrote", style.OUT / f"{NAME}_panels.tex", "and", MACROS)
    # the statements that sections_new/fig_regimes.tex makes in words, tested on the numbers drawn
    g, c, n, a = nums["grand_banks"], nums["celtic_sea"], nums["north_sea"], nums["atl3"]
    checks = [("Grand Banks: the transect is deeper than the cut-off depth at every range", g["transect_deeper_than_cutoff_pct"] == 100.0),
              ("Celtic Sea: sand, then gravel, and deeper than both cut-off depths", list(c["sediment_share_of_transect"]) == ["Sand", "Gravel"]
               and c["transect_deeper_than_cutoff_pct"] == 100.0),
              ("Celtic Sea: the ratio stays above the threshold to the end of the transect", c["detection_ends_km"] is None),
              ("North Sea: detection ends inside the 3 km capture radius and does not return", n["detection_ends_km"] < 3.0 and n["detection_returns_km"] is None),
              ("ATL3: detection ends, and returns farther out", a["detection_ends_km"] is not None and a["detection_returns_km"] is not None),
              ("every site: the ratio is 30 dB or more next to the source", all(v["limit_ends_km"] > 0 for v in nums.values())),
              ("ATL3: the dotted contour extends beyond its range at the vehicle start depth", a["limit_contour_max_km"] > a["limit_ends_km"])]
    print("Statements made in words by sections_new/fig_regimes.tex:")
    for name, ok in checks:
        print(f"  [{'ok' if ok else 'FAILS'}] {name}")
    return 0


def save_site_map(halo_w) -> None:
    """Fig. sites (6 Dec 2026): the nine sites on a world map in the four regimes (marker shape and colour of GROUPS =
    cur5_common.REGIME_MARKER, REGIME_LABEL), the regime key under the map and nothing else; the four sites of Fig.
    regimes are named in bold. One column wide, at natural size. Writes MAP_NAME.{pdf,png}."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import fig_sites
    from cur5_common import REGIME_LABEL, REGIME_MARKER
    from style import INK, save

    # THESIS: the labels are the paper's (REGIME_LABEL); the markers are the paper's (REGIME_MARKER) except where the
    # thesis convention differs (thesis_shim.GROUP_MARKER: the gravel shelf is a pentagon)
    assert {g: (lab, mk) for g, (lab, mk, _) in GROUPS.items()} == \
        {g: (REGIME_LABEL[g], thesis_shim.GROUP_MARKER[g]) for g in REGIME_MARKER}, \
        "GROUPS differs from cur5_common.REGIME_LABEL / the thesis markers"
    assert [g for g in REGIME_MARKER if REGIME_MARKER[g] != thesis_shim.GROUP_MARKER[g]] == ["gravel"]
    W = MAP_W_IN                                   # THESIS: 4.20 in (the paper: COLUMN_WIDTH_IN)
    map_h, pad_t, gap, key_h, pad_b = MAP_H_IN, 0.02, 0.07, 0.15, 0.03   # THESIS: map 1.33 in high (was 1.10)
    H = pad_t + map_h + gap + key_h + pad_b
    fig = plt.figure(figsize=(W, H))
    y_map = H - pad_t - map_h
    axm = fig.add_axes([0, y_map / H, 1, map_h / H], projection=ccrs.Robinson(central_longitude=10))
    axm.set_extent([-169.9, 189.9, -50, 66], crs=ccrs.PlateCarree())  # 18 Dec: New Zealand in view
    (mx0, mx1), (my0, my1) = axm.get_xlim(), axm.get_ylim()
    map_w = map_h * (mx1 - mx0) / (my1 - my0)
    assert map_w <= W - 0.06, f"the map ({map_w:.2f} in) is wider than the figure"
    axm.set_position([(W - map_w) / 2 / W, y_map / H, map_w / W, map_h / H])
    axm.add_feature(cfeature.OCEAN, facecolor="#eef3f6", zorder=0)
    axm.add_feature(cfeature.LAND, facecolor=fig_sites.LAND, edgecolor="none", zorder=1)
    axm.coastlines(lw=0.3, color="0.45", zorder=2)
    # name: offset (pt), horizontal and vertical alignment, leader
    lab = {"atl3": ((0, -5), "center", "top", False), "ne_pacific": ((0, -5), "center", "top", False),
           "indian_ocean": ((-2, 5), "center", "bottom", False), "celtic_sea": ((-10, -17), "right", "center", True),
           "grand_banks": ((-5, 1), "right", "center", False), "nw_australia": ((-6, -4), "right", "center", False),
           "north_sea": ((7, 2), "left", "center", False), "yellow_sea": ((-2, 5), "center", "bottom", False),
           "persian_gulf": ((5, -7), "left", "center", False)}
    drawn = {s for s, _, _ in ROWS}
    for slug in NINE:
        lat, lon = fig_sites.centre(slug)
        _, mk, col = GROUPS[GROUP_OF[slug]]
        axm.plot(lon, lat, marker=mk, ms={"D": 4.0, "p": 5.4}.get(mk, 4.6),   # THESIS: the pentagon drawn larger, to read at the size of the others
                 mfc=col, mec="white", mew=0.5, ls="none", transform=ccrs.PlateCarree(), zorder=4)
        off, ha, va, leader = lab[slug]
        arrow = dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=0.0, shrinkB=3.0,
                     relpos=({"left": 0.0, "center": 0.5, "right": 1.0}[ha], 0.5)) if leader else None
        name = fig_sites.NAMES[slug].replace(" ", "\n", 1) if slug == "nw_australia" else fig_sites.NAMES[slug]
        axm.annotate(name, xy=(lon, lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(axm), xytext=off, textcoords="offset points",
                     ha=ha, va=va, fontsize=8, color=INK, fontweight="bold" if slug in drawn else "normal", path_effects=halo_w,
                     zorder=5, arrowprops=arrow, linespacing=1.0)
    # the regime key, one row under the map
    h_grp = [Line2D([], [], marker=mk, ls="none", mfc=col, mec="white", mew=0.5, ms={"D": 4.6, "p": 6.2}.get(mk, 5.4), label=lab_)
             for lab_, mk, col in GROUPS.values()]   # THESIS: marker sizes with the pentagon
    fig.legend(handles=h_grp, loc="lower center", bbox_to_anchor=(0.5, pad_b / H), ncol=len(h_grp), frameon=False, fontsize=8,
               handlelength=0.9, handletextpad=0.35, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    save(fig, MAP_NAME, exts=("pdf",))   # THESIS: PDF only; published with the panels of Fig. regimes in main()
    plt.close(fig)


def write_macros(nums: dict, date: str, pl_limit: float) -> None:
    """numbers_paper_figregimes.tex: numbers of the caption and the introducing sentences that no other macro file holds."""
    def num(v: float, nd: int = 0) -> str:
        s = f"{v:.{nd}f}"
        return f"{v:.1f}" if nd == 0 and ((s == "0" and v > 0) or (s == "100" and v < 100)) else s

    M = [("Date", date, "date of the sound speed profiles of the figure"),
         ("TransectKm", num(max(v["transect_km"] for v in nums.values()), 1), "length of the transect (km)"),
         ("LimitLossDb", num(pl_limit), "propagation loss at which the ratio equals the 30 dB input limit (dB): the dotted contour")]
    for site, v in nums.items():
        t = v["tag"]
        M.append((f"{t}SourceDepth", num(v["source_depth_m"]), f"{site}: source depth on the transect (m)"))
        if v["limit_ends_km"] is not None:
            M.append((f"{t}LimitKm", num(v["limit_ends_km"], 1), "largest range at which the ratio at the vehicle start depth is 30 dB or more (km)"))
        M.append((f"{t}LimitMaxKm", num(v["limit_contour_max_km"], 1), "largest range of the dotted contour at any depth: ratio 30 dB or more (km)"))
        if v["detection_ends_km"] is not None:
            M.append((f"{t}DetKm", num(v["detection_ends_km"], 1), "range at which the ratio first falls to the 10 dB threshold (km)"))
        if v["detection_returns_km"] is not None:
            M.append((f"{t}ReturnKm", num(v["detection_returns_km"], 1), "range beyond which the ratio is again above the threshold for 1 km or more (km)"))
        M.append((f"{t}LimitPct", num(v["transect_at_or_above_30db_pct"]), "share of the transect at or above 30 dB (%)"))
        M.append((f"{t}BandPct", num(v["transect_10_to_30db_pct"]), "share of the transect between 10 and 30 dB (%)"))
        M.append((f"{t}NoDetPct", num(v["transect_without_detection_pct"]), "share of the transect at or below 10 dB (%)"))
        if v["transect_deeper_than_cutoff_pct"] is not None:
            M.append((f"{t}DeeperCutPct", num(v["transect_deeper_than_cutoff_pct"]), "share of the transect deeper than the cut-off depth (%)"))
    names = [n for n, _, _ in M]
    assert len(names) == len(set(names))
    lines = ["% Generated by experiments/paper_c/figures/fig_paper_regimes.py; do not edit by hand.",
             "% The four transects of Fig. regimes: signal-to-noise ratio at the vehicle start depth along each (computed, no longer drawn).",
             "% Names: \\prg<Site><Measure>; Site: Atl, Grb, Cel, Nse."]
    lines += [f"\\newcommand{{\\prg{n}}}{{{v}\\xspace}}  % {c}" for n, v, c in M]
    import os
    import style
    target = style.OUT / MACROS.name if os.environ.get("PAPERC_FIG_OUT") else MACROS   # a scratch run leaves the manuscript alone
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(target)


if __name__ == "__main__":
    raise SystemExit(main())
