#!/usr/bin/env python3
"""The five-stage curriculum and the benchmark search patterns in one figure (Paper C, main text, fig:programme).

  main row      Stage 0 (spherical spreading), Stage 1 (a single site, e.g. ATL3), Stage 2 (multiple sites,
                range-independent), Stage 3 (charted seabed, range-dependent) and Stage 4A (range-dependent;
                model-measurement mismatch: the observed sound speed is an estimate), joined by plain arrows;
  lower row     Stage 4B (range-independent; the same mismatch), the width of Stage 4A and directly below it, in the
                same format, fed from Stage 2 past Stage 3; at the lower left, a compact strip of the three search
                patterns the trained policies are benchmarked against (lawnmower, spiral, expanding square on contact).

Names: "Stage 4 range-dependent" and "Stage 4 range-independent" became Stage 4A and Stage 4B. Each header strip
gives the stage name in bold and, on its second line in regular weight, the propagation setting (range-independent
or range-dependent), so the box colours need no key; Stage 0 names spherical spreading in its title.

Removed on 25 Nov 2026 and described in the text instead: the stars on the arrows, the key, the benchmark bars, the
ablation rows, the domain-specific row and its site classifier, the held-out benchmark box and the sound speed
sensitivity test box. Box colours still give the propagation model (spherical spreading, range-independent,
range-dependent), and every box names its setting in words.

Revision of 26 Nov 2026: "keep the format the same" for the two Stage 4 boxes: Stage 4B names its two profile lines
as Stage 4A does (c_true, c_obs). The Stage 2 pictogram uses the four site groups of the site figure
(fig_paper_regimes.GROUPS: marker and colour) in place of the three site classes, so the Celtic Sea profiles are in
the gravel-shelf green of that figure and no longer in the orange of the sand shelf.

Everything drawn is data. Stage pictograms: fig_pcv4_programme.load_icon_data (ATL3 profiles and sections). Search
patterns: the tracks of one ATL3 benchmark episode (output/benchmark_cur5, the episode all three patterns capture
whose shortest track is longest). The diagram contains no result.

Revision of 6 Dec 2026: "Stage 4B" left of "Stage 4A" read out of order. The two boxes of the lower row are renamed
through cur5_common.STAGE_NAME: Stage 4B (range-independent, under Stage 2) becomes Stage 2B and Stage 4A
(range-dependent, under Stage 3) becomes Stage 3B, so the lower row reads Stage 2 then 2B, Stage 3 then 3B. The
internal arm keys (S4a, S4b) are unchanged; everything else is as approved on 6 Dec.

Writes figures/generated/cur5_design.{pdf,png}.
  python fig_cur5_design.py [--out-dir DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import INK, TEXT_WIDTH_IN, apply_style, save  # noqa: E402
import fig_pcv4_programme as P  # noqa: E402
from fig_pcv4_programme import (B_PAD, FS, G, HEAD, I_GAP, ICON_H, ICON_Y, LINE, M, PAD, SET_COLOR, T_TOP,  # noqa: E402
                                arrow)

# 1 Dec 2026: the estimate in the Stage 4 pictograms takes ESTIMATE_COLOR (was the old deep-water group blue); the site
# groups of the Stage 2 pictogram take GROUP_COLOR through fig_paper_regimes.GROUPS
from cur5_common import ESTIMATE_COLOR, STAGE_NAME  # noqa: E402
# redraw3 (20 Dec 2026): full-width four-column grid, as in the committed Fig. 1 (f2517a3) and the thesis wrapper
N_COL = 4
G = 0.40   # redraw3: column gap of the committed figure (f2517a3), measured from its PDF
BW = (TEXT_WIDTH_IN - 2 * M - (N_COL - 1) * G) / N_COL   # the grid fills the text width
P.BW = BW
P.ICON_W = BW - 2 * PAD
TEST = "#8C2D19"                 # the tint of the benchmark strip: no policy is trained there
#: Box colours ordered by acoustic fidelity (reviewer, 11 Nov 2026): lighter to darker, so the three also differ in
#: greyscale (CIE L* about 67, 49 and 17).
FIDELITY = {"sph": "#94A6B8",    # Stage 0, spherical spreading: light slate
            "ri": "#3A78B0",     # Stages 1, 2 and 2B, range-independent: steel blue
            "rd": "#2A1F6E"}     # Stages 3 and 3B, range-dependent: deep indigo
HEAD_ALPHA = {"sph": 0.30, "ri": 0.30, "rd": 0.34}  # header tints, light enough for the ink text on all three
SEABED, SEABED_EDGE, SEABED_EDGE_LW = "#33291F", "#F4EFE6", 0.6  # opaque dark seabed under a thin light outline
SET_COLOR.update(FIDELITY)
P.SEABED = SEABED
_section = P.section


def section(ax, *args, **kwargs):
    """fig_pcv4_programme.section with the seabed outline (its first line) redrawn for print contrast."""
    _section(ax, *args, **kwargs)
    ax.lines[0].set(color=SEABED_EDGE, lw=SEABED_EDGE_LW, zorder=4)


P.section = section

def icon_s2(fig, x, y, D) -> None:
    """fig_pcv4_programme.icon_s2 in the four site groups of the site figure (marker and colour of
    fig_paper_regimes.GROUPS): the nine sites on the map, and under it the profiles of one deep-ocean, one gravel-shelf
    and one shallow-sea site (P.S2_SITES), six training days each."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    import fig_paper_regimes as FR
    import fig_sites
    FH = fig.get_figheight()
    axm = fig.add_axes([x / TEXT_WIDTH_IN, y / FH, P.ICON_W / TEXT_WIDTH_IN, ICON_H / FH], projection=ccrs.Robinson())
    axm.set_extent([-180, 180, -52, 66], crs=ccrs.PlateCarree())
    (mx0, mx1), (my0, my1) = axm.get_xlim(), axm.get_ylim()
    map_h = P.ICON_W * (my1 - my0) / (mx1 - mx0)
    axm.set_position([x / TEXT_WIDTH_IN, (y + ICON_H - map_h) / FH, P.ICON_W / TEXT_WIDTH_IN, map_h / FH])
    axm.add_feature(cfeature.OCEAN, facecolor=P.OCEAN, edgecolor="none", zorder=0)
    axm.add_feature(cfeature.LAND, facecolor=P.LAND, edgecolor="none", zorder=1)
    axm.spines["geo"].set_linewidth(0.5)
    axm.spines["geo"].set_edgecolor(style.MUTED)
    assert sorted(fig_sites.ORDER) == sorted(FR.GROUP_OF), "the nine sites of the map are not the nine of the site figure"
    for slug in fig_sites.ORDER:
        lat, lon = fig_sites.centre(slug)
        _, mk, col = FR.GROUPS[FR.GROUP_OF[slug]]
        axm.plot(lon, lat, marker=mk, ms=3.8 if mk != "D" else 3.3, mfc=col, mec="white", mew=0.35, ls="none",
                 transform=ccrs.PlateCarree(), zorder=4)
    gap = 0.05
    pw = (P.ICON_W - 2 * gap) / 3
    ph = ICON_H - map_h - 0.05
    assert len(D["s2"]) == len(P.S2_SITES)
    for i, ((slug, _), (_, z, profs, h)) in enumerate(zip(P.S2_SITES, D["s2"])):
        ax = P.inset(fig, x + i * (pw + gap), y, pw, ph)
        m = z <= h
        for prof in profs:
            ax.plot(prof[m], z[m], color=FR.GROUPS[FR.GROUP_OF[slug]][2], lw=0.6)
        lo, hi = profs[:, m].min(), profs[:, m].max()
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(h, 0)
    print("  Stage 2 pictogram: profiles of", ", ".join(f"{slug} ({FR.GROUPS[FR.GROUP_OF[slug]][0]})" for slug, _ in P.S2_SITES))


def icon_s4(fig, x, y, D, rd: bool) -> None:
    """The Stage 3B or 2B pictogram (arms S4a, S4b): c_true and one generated profile c_obs over the Stage 3 depth range."""
    axp, axs = P.split(fig, x, y, prof_w=S4_PROF_W)
    z_max = float(D["rd_h"].max())
    m = D["z_sim"] <= z_max
    est = D["c_true"] + EXAG * (D["obs"][0] - D["c_true"])
    axp.plot(est[m], D["z_sim"][m], color=ESTIMATE_COLOR, lw=0.8)
    axp.plot(D["c_true"][m], D["z_sim"][m], color=INK, lw=0.85)
    axp.set_xlim(1478, 1575)        # the Stage 3 axis, extended to faster sound so the two words clear the profiles
    axp.set_ylim(P.Z_SHOW, 0.0)
    # 4 and the text
    axp.text(0.97, 0.80, r"$c_{\mathrm{true}}$", transform=axp.transAxes, ha="right", va="center", fontsize=8, color=INK)
    axp.text(0.97, 0.67, r"$c_{\mathrm{obs}}$", transform=axp.transAxes, ha="right", va="center", fontsize=8, color=ESTIMATE_COLOR)
    if rd:
        P.section(axs, D["rd_r"], D["rd_z"], D["rd"], D["rd_sr"], D["rd_h"], D["rd_src"])
    else:
        P.section(axs, D["ri_r"], D["ri_z"], D["ri_s4b"], np.array([0.0, P.R_SHOW]), np.array([P.FLAT_M, P.FLAT_M]), D["ri_src"])


BENCH = P.PAPER_C / "output" / "benchmark_cur5"
TRACK_SITE = "atl3"             # the tracks drawn come from one ATL3 episode, see track_episode
# 1 Dec 2026: the start-centred expanding square is replaced by the expanding square on contact of the MARLIN study
# (lawnmower until the first detection, then a square about that position)
SQUARE_S_M = 5657.0        # leg increment S of the square on contact (benchmark_cur5.py SPACING_M)
SQUARE_STEPS = 475         # its twelve legs, S, S, 2S, ..., 6S, 6S (appendix)
SQUARE_MIN_STEPS = 60      # at least about five legs of the square drawn before capture, as in the MARLIN paper
PATTERNS = (("lawnmower", "Lawnmower"), ("spiral", "Spiral"), ("contact_investigation", "Expanding square\nafter detection"))

# ---- layout, bottom to top (in) ----------------------------------------------------------------------------------------
#: Every header strip takes three lines (HEAD2): the stage name, then its propagation model; every title takes two lines,
#: so the pictograms of a row align.
HEAD2 = HEAD + 2 * LINE
N_TITLE = 2
H_STAGE = HEAD2 + T_TOP + N_TITLE * LINE + I_GAP + ICON_H + ICON_Y
GAP_ROW = 0.32                                          # main row to the lower row; the vertical arrows run in this gap
LAB_T = 0.17                                            # one 8 pt label line under a pictogram
TRACK_GAP = 0.10                                        # between two search-pattern pictograms
Y_LOW = M
Y_MAIN = Y_LOW + H_STAGE + GAP_ROW
H = Y_MAIN + H_STAGE + M
#: Four columns, as in the thesis figure: Stages 0 to 3 in the upper row; in the lower row the benchmark strip under
#: Stages 0 and 1, Stage 2B under Stage 2 and Stage 3B under Stage 3, each fed from the stage above it (6 Dec 2026: names
#: from STAGE_NAME). The boxes keep the paper width, so the grid is centred in the text width.
N_COL = 4
X = [M + i * (BW + G) for i in range(N_COL)]

#: The curriculum: (header lines: name, then setting; title lines, setting, column)
DASH = "–"
MISMATCH = ["Forecast sound", "speed error"]
#: Headers name the propagation model with its noun; the model name takes two lines, since "Range-independent model" is
#: wider than a box at 8 pt.
MODEL = {"sph": "Spherical spreading\nmodel", "ri": "Range-independent\nmodel", "rd": "Range-dependent\nmodel"}
MAIN = [(STAGE_NAME["S0"] + "\n" + MODEL["sph"], ["Homogeneous", "domain"], "sph", 0),
        (STAGE_NAME["S1"] + "\n" + MODEL["ri"], ["Single site", "(ATL3)"], "ri", 1),
        (STAGE_NAME["S2"] + "\n" + MODEL["ri"], ["Multiple sites"], "ri", 2),
        (STAGE_NAME["S3"] + "\n" + MODEL["rd"], ["Multiple sites,", "GEBCO bathymetry"], "rd", 3)]
RI = (STAGE_NAME["S4b"] + "\n" + MODEL["ri"], MISMATCH, "ri", 2)     # lower row, under Stage 2: Stage 2B (arm S4b)
RD4 = (STAGE_NAME["S4a"] + "\n" + MODEL["rd"], MISMATCH, "rd", 3)    # lower row, under Stage 3: Stage 3B (arm S4a)
#: The Stage 2B and 3B pictograms: the depth range and sound speed axis of Stage 3, so that the profile reads as the same
#: water, and the estimate drawn visibly apart from the analysis profile. The estimate error (one selected member, Fig.
#: 3's set) is drawn EXAG times enlarged: at its true size it is under a line width.
EXAG = 5.0
S4_PROF_W = 0.52                 # in, wide enough for the two 8 pt words that name the lines beside the profiles


def stage_box(ax, x, y, w, h, header, setting, title=(), color=None, alpha=None, head=HEAD2):
    """A box with a tinted header strip: the name in bold and the setting under it, then bold title lines under the strip."""
    color = color or SET_COLOR[setting]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", lw=1.0, ec=color, fc="white", zorder=2))
    a = alpha if alpha is not None else HEAD_ALPHA[setting]
    ax.add_patch(FancyBboxPatch((x, y + h - head), w, head, boxstyle="round,pad=0.0,rounding_size=0.05", lw=0, fc=color,
                                alpha=a, zorder=2))
    for k, line in enumerate(header.split("\n")):   # one line per LINE below the first, which sits where a one-line header sits
        ax.text(x + PAD, y + h - HEAD / 2 - k * LINE, line, ha="left", va="center", fontsize=FS,
                fontweight="bold" if k == 0 else "normal", color=INK, zorder=3)
    for k, line in enumerate(title):
        ax.text(x + PAD, y + h - head - T_TOP - k * LINE, line, ha="left", va="top", fontsize=FS, fontweight="bold", color=INK, zorder=3)


def track_episode() -> int:
    """The ATL3 episode drawn for every pattern. 1 Dec 2026: of the episodes all patterns capture, those whose first
    detection with the square on contact lies at least 2S from every domain edge and whose capture comes 60 steps or
    more into the twelve legs of the square, so that the square is drawn whole about the detection, as in the MARLIN
    paper; of these, the one whose shortest track is longest.
    """
    recs = {m: {r["episode"]: r for r in json.loads((BENCH / f"{m}__ch6.json").read_text())["episodes"] if r["site"] == TRACK_SITE}
            for m, _ in PATTERNS}
    ok = []
    for e, r in recs["contact_investigation"].items():
        if not all(recs[m][e]["success"] for m, _ in PATTERNS):
            continue
        k = r["first_detection_step"]
        px, py = r["pos"][k][0], r["pos"][k][1]
        edge = min(px, py, r["x_size"] - px, r["y_size"] - py)
        if k > 0 and edge >= 2 * SQUARE_S_M and SQUARE_MIN_STEPS <= r["steps"] - k <= SQUARE_STEPS:
            ok.append(e)
    assert ok, "no ATL3 episode shows the whole square on contact"
    import os
    print(f"  candidate episodes: {sorted(ok)}")
    if os.environ.get("CUR5_EP"):
        return int(os.environ["CUR5_EP"])
    return max(ok, key=lambda e: min(recs[m][e]["steps"] for m, _ in PATTERNS))


def tracks(fig, x, y, side, method, episode):
    """Plan view of one benchmark episode: the track of the pattern, the start and the source with the capture radius."""
    rec = next(r for r in json.loads((BENCH / f"{method}__ch6.json").read_text())["episodes"]
               if r["site"] == TRACK_SITE and r["episode"] == episode)
    ax = P.inset(fig, x, y, side, side)
    ax.set_facecolor(P.OCEAN)
    pos = np.asarray(rec["pos"])[:, :2] / 1e3
    if method == "contact_investigation":
        # as in the MARLIN paper: the lawnmower up to the first detection light, the square about it full, the
        # detection an open circle
        k = rec["first_detection_step"]
        ax.plot(pos[:k + 1, 0], pos[:k + 1, 1], color=INK, lw=0.5, alpha=0.35, solid_joinstyle="round")
        ax.plot(pos[k:, 0], pos[k:, 1], color=INK, lw=0.9, solid_joinstyle="round")
        ax.plot(*pos[k], marker="o", ms=3.6, mfc="white", mec=INK, mew=0.7, ls="none", zorder=4)
    else:
        ax.plot(pos[:, 0], pos[:, 1], color=INK, lw=0.7, solid_joinstyle="round")
    ax.plot(*pos[0], marker="^", ms=4.5, mfc=INK, mec="white", mew=0.4, ls="none")
    sx, sy = rec["source_m"][0] / 1e3, rec["source_m"][1] / 1e3
    ax.add_patch(Circle((sx, sy), 3.0, fc="none", ec="white", lw=0.7, ls=(0, (2, 1.5))))
    ax.plot(sx, sy, marker="*", ms=P.SOURCE_MS, mfc="#E91E63", mec="white", mew=0.4, ls="none")
    ax.set_xlim(0, rec["x_size"] / 1e3)
    ax.set_ylim(0, rec["y_size"] / 1e3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--out-dir":
        style.OUT = Path(sys.argv[2])
    apply_style()
    D = P.load_icon_data()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_WIDTH_IN)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- the curriculum, left to right -------------------------------------------------------------------------------------
    for header, title, setting, col in MAIN:
        stage_box(ax, X[col], Y_MAIN, BW, H_STAGE, header, setting, title=title)
    yi = Y_MAIN + ICON_Y
    P.icon_s0(fig, X[0] + PAD, yi)
    P.icon_s1(fig, X[1] + PAD, yi, D)
    icon_s2(fig, X[2] + PAD, yi, D)
    P.icon_s3(fig, X[3] + PAD, yi, D)
    y_mid = yi + 0.5 * ICON_H                                # the hand-overs run pictogram to pictogram
    for i in range(N_COL - 1):
        arrow(ax, [(X[i] + BW, y_mid), (X[i + 1], y_mid)])

    # ---- Stage 2B below Stage 2 and Stage 3B below Stage 3, each fed from the stage above it -------------------------------
    for (header, title, setting, col), rd in ((RI, False), (RD4, True)):
        stage_box(ax, X[col], Y_LOW, BW, H_STAGE, header, setting, title=title)
        icon_s4(fig, X[col] + PAD, Y_LOW + ICON_Y, D, rd=rd)   # one format for both (26 Nov 2026)
        xc = X[col] + 0.5 * BW
        arrow(ax, [(xc, Y_MAIN), (xc, Y_LOW + H_STAGE)])
    x_s2 = X[2]

    # ---- the benchmark comparison: the search patterns, at the lower left ---------------------------------------------------
    xb, wb = X[0], X[1] + BW - X[0]
    side = (wb - 2 * PAD - (len(PATTERNS) - 1) * TRACK_GAP) / len(PATTERNS)
    n_lab = max(name.count("\n") + 1 for _, name in PATTERNS)   # label lines under the pictograms
    hb = HEAD + T_TOP + side + n_lab * LAB_T + B_PAD
    yb = Y_LOW + H_STAGE - hb                                # top aligned with Stage 2B
    shift = (H_STAGE - hb) / 2   # redraw3: the box spans the lower row and the patterns sit in its middle, as in f2517a3
    hb, yb = H_STAGE, Y_LOW
    assert xb + wb < x_s2 - 0.1, "the benchmark strip reaches the Stage 2B box"
    stage_box(ax, xb, yb, wb, hb, "Benchmark comparison: reference strategies", None, color=TEST, alpha=0.22, head=HEAD)
    ep = track_episode()
    print(f"  search patterns: ATL3 benchmark episode {ep}")
    y_t = yb + shift + B_PAD + n_lab * LAB_T
    for k, (method, name) in enumerate(PATTERNS):
        x_t = xb + PAD + k * (side + TRACK_GAP)
        tracks(fig, x_t, y_t, side, method, ep)
        ax.text(x_t + 0.5 * side, yb + shift + B_PAD + 0.5 * n_lab * LAB_T, name, ha="center", va="center", fontsize=8, color=INK, zorder=3,
                linespacing=1.0)

    # ---- checks: nothing leaves the page or its box -------------------------------------------------------------------------
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    boxes = [(p.get_x(), p.get_y(), p.get_width(), p.get_height()) for p in ax.patches if isinstance(p, FancyBboxPatch) and p.get_linewidth() > 0]
    for t in ax.texts:
        if not t.get_text():
            continue
        bb = t.get_window_extent(rend).transformed(inv)
        if bb.x1 > TEXT_WIDTH_IN - M or bb.x0 < 0:
            print(f"  WARNING text leaves the figure: {t.get_text()!r} ({bb.x0:.2f} to {bb.x1:.2f} in)")
        xc, yc_ = t.get_position()
        home = [b for b in boxes if b[0] <= xc <= b[0] + b[2] and b[1] <= yc_ <= b[1] + b[3]]
        for bx, by, bw, bh in home[:1]:
            if bb.x1 > bx + bw - 0.02 or bb.x0 < bx + 0.02:
                print(f"  WARNING text exceeds its box: {t.get_text()!r} ({bb.x0 - bx:+.3f} in left, {bx + bw - bb.x1:+.3f} in right)")
    save(fig, "cur5_design", exts=("pdf", "png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
