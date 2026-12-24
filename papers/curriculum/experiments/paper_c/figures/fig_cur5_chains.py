#!/usr/bin/env python3
"""The per-site chains and the Stage 5 site selector as a training-flow diagram (Paper C, main text, Fig. 1b; 9 Nov 2026).

The second panel of the programme figure, in the visual language of fig_pcv4_programme.py (the first panel): one box
per level, tinted by propagation setting, solid arrows from the checkpoint a level continues from (star: the hand-over
checkpoint, saved at the promotion threshold or, failing that, at the level's step cap).

What it states is the plan of hex/cur5_jobs.py as run (seeds 42 to 44, the eight sites other than ATL3):
  Stage 1 at one site   Stage 1 at that single site (median profile, flat seabed) from the seed's Stage 0 policy;
  Stage 3 from each     the nine-site range-dependent Stage 3 from that site's Stage 1 policy (Stage 2 skipped);
  Stage 4a from each    the nine-site Stage 4a from that Stage 3 policy;
  Stage 4b from each    the nine-site Stage 4b from that site's Stage 1 policy;
  Stage 5               hex/cur5_stage5.py: at each of the four levels a classifier names the site from the first
                        observation of an episode and that site's policy runs the episode; no policy is trained.
The diagram states the design; it contains no result. No abbreviation is shown.

Writes figures/generated/cur5_chains.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import CLASS_COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, save  # noqa: E402
import fig_pcv4_programme as P  # noqa: E402
from fig_pcv4_programme import BW, FS, G, HEAD, HEAD_LEN, M, PAD, SET_COLOR, arrow  # noqa: E402

SELECTOR = "#4B3F72"  # Stage 5 trains no policy: its own tint, none of the three propagation settings
#: 10 Nov 2026: the boxes carry a pictogram and a row of eight dots (one policy per site, regime colours) instead of
#: sentences; columns as in fig_pcv4_programme.py.
DOTS = 0.17                                             # in, the row of policy dots under a pictogram
H_BOX = P.H_MAIN + DOTS
H_S5 = HEAD + 0.50
GAP_DOWN = 0.26                                         # in, box row to the Stage 5 bar
RISE = 0.25                                             # in, headroom for the Stage 1 to Stage 4b arrow
Y_S5 = M
Y_BOX = Y_S5 + H_S5 + GAP_DOWN
H = Y_BOX + H_BOX + RISE + M
X = [M + i * (BW + G) for i in range(5)]
ICON_Y = Y_BOX + P.ICON_Y + DOTS
#: (header, name, setting)
BOXES = [("Stage 0", "Spherical spreading", "sph"), ("Stage 1", "One site each", "ri"), ("Stage 3", "Real bathymetry", "rd"),
         ("Stage 4a", "Forecast error", "rd"), ("Stage 4b", "Forecast error, flat", "ri")]


def box(ax, x, y, w, h, header, name, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", lw=1.0, ec=color, fc="white",
                                zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - HEAD), w, HEAD, boxstyle="round,pad=0.0,rounding_size=0.05", lw=0, fc=color,
                                alpha=0.22, zorder=2))
    ax.text(x + PAD, y + h - HEAD / 2, header, ha="left", va="center", fontsize=FS, fontweight="bold", color=INK, zorder=3)
    if name:
        ax.text(x + PAD, y + h - HEAD - P.T_TOP, name, ha="left", va="top", fontsize=FS, fontweight="bold", color=INK,
                zorder=3)


def site_classes():
    """(slug, regime) of the eight sites other than ATL3, in the order of Fig. 3."""
    import fig_sites
    import sites
    return [(s, sites.SITES[s]["site_class"]) for s in fig_sites.ORDER if s != "atl3"]


def dots(ax, x, y, w, pick=None, ms=5.0):
    """Eight policy dots, one per site, in regime colours; ``pick`` rings one."""
    sc = site_classes()
    xs = np.linspace(x + 0.09, x + w - 0.09, len(sc))
    for i, (xi, (_, cls)) in enumerate(zip(xs, sc)):
        ax.plot(xi, y, marker="o", ms=ms, mfc=CLASS_COLORS[cls], mec="white", mew=0.4, ls="none", zorder=4)
        if pick == i:
            ax.plot(xi, y, marker="o", ms=ms + 5.5, mfc="none", mec=INK, mew=1.1, ls="none", zorder=5)
    return xs


def icon_s1x(fig, x, y):
    """The eight sites on the map of Stage 2's pictogram, and each site's median training profile to its flat seabed."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    import fig_sites
    import sites
    FH = fig.get_figheight()
    axm = fig.add_axes([x / TEXT_WIDTH_IN, y / FH, P.ICON_W / TEXT_WIDTH_IN, P.ICON_H / FH], projection=ccrs.Robinson())
    axm.set_extent([-180, 180, -27, 60], crs=ccrs.PlateCarree())
    (mx0, mx1), (my0, my1) = axm.get_xlim(), axm.get_ylim()
    map_h = P.ICON_W * (my1 - my0) / (mx1 - mx0)
    axm.set_position([x / TEXT_WIDTH_IN, (y + P.ICON_H - map_h) / FH, P.ICON_W / TEXT_WIDTH_IN, map_h / FH])
    axm.add_feature(cfeature.OCEAN, facecolor=P.OCEAN, edgecolor="none", zorder=0)
    axm.add_feature(cfeature.LAND, facecolor=P.LAND, edgecolor="none", zorder=1)
    axm.spines["geo"].set_linewidth(0.5)
    axm.spines["geo"].set_edgecolor(MUTED)
    sc = site_classes()
    for slug, cls in sc:
        lat, lon = fig_sites.centre(slug)
        axm.plot(lon, lat, marker="o", ms=3.8, mfc=CLASS_COLORS[cls], mec="white", mew=0.35, ls="none",
                 transform=ccrs.PlateCarree(), zorder=4)
    gap = 0.025
    pw = (P.ICON_W - (len(sc) - 1) * gap) / len(sc)
    ph = P.ICON_H - map_h - 0.05
    for i, (slug, cls) in enumerate(sc):
        d = np.load(sites.SITES[slug]["pool_train"])
        z, med = np.asarray(d["depths"], float), np.median(np.asarray(d["profiles"], float), axis=0)
        h = float(sites.site_report(slug)["seabed"]["median_depth_m"])
        m = (z <= h) & np.isfinite(med)
        ax = P.inset(fig, x + i * (pw + gap), y, pw, ph)
        ax.plot(med[m], z[m], color=CLASS_COLORS[cls], lw=0.8)
        lo, hi = med[m].min(), med[m].max()
        pad = 0.15 * max(hi - lo, 0.5)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(h, 0)


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--out-dir":
        style.OUT = Path(sys.argv[2])
    apply_style()
    D = P.load_icon_data()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_WIDTH_IN)
    ax.set_ylim(0, H)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")

    box(ax, X[0], Y_BOX + DOTS, BW, P.H_MAIN, *BOXES[0][:2], SET_COLOR[BOXES[0][2]])
    for x, (header, name, setting) in zip(X[1:], BOXES[1:]):
        box(ax, x, Y_BOX, BW, H_BOX, header, name, SET_COLOR[setting])
        dots(ax, x, Y_BOX + P.ICON_Y + 0.5 * DOTS, BW)
    P.icon_s0(fig, X[0] + PAD, ICON_Y)
    icon_s1x(fig, X[1] + PAD, ICON_Y)
    P.icon_s3(fig, X[2] + PAD, ICON_Y, D)
    P.icon_s4(fig, X[3] + PAD, ICON_Y, D, rd=True, label=True)
    P.icon_s4(fig, X[4] + PAD, ICON_Y, D, rd=False)

    # arrows: Stage 0 to Stage 1 at each site, on to Stage 3 and Stage 4a; Stage 4b branches from Stage 1 over the top
    y_mid = ICON_Y + 0.5 * P.ICON_H
    for i in (0, 1, 2):
        arrow(ax, [(X[i] + BW, y_mid), (X[i + 1], y_mid)], "star", (X[i] + BW + 0.5 * (G - HEAD_LEN), y_mid))
    x_up, x_dn, y_top = X[1] + 0.75 * BW, X[4] + 0.5 * BW, Y_BOX + H_BOX + 0.14
    arrow(ax, [(x_up, Y_BOX + H_BOX), (x_up, y_top), (x_dn, y_top), (x_dn, Y_BOX + H_BOX)], "star",
          (0.5 * (X[2] + BW + X[3]), y_top))

    # Stage 5: at each of the four stages, first observation -> classifier -> the policy of that site
    x5, w5 = X[1], X[4] + BW - X[1]
    box(ax, x5, Y_S5, w5, H_S5, "Stage 5: site classifier", None, SELECTOR)
    for x in X[1:]:
        arrow(ax, [(x + 0.5 * BW, Y_BOX), (x + 0.5 * BW, Y_S5 + H_S5)])
    yc = Y_S5 + 0.25

    def inner(a, b):  # an arrow drawn over the bar's fill
        ax.annotate("", xy=b, xytext=a, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=P.HEAD_SCALE, shrinkA=0, shrinkB=0))
    xo = x5 + 0.25
    n_obs, cell = 14, 0.075
    rng = np.random.default_rng(5)
    for k, v in enumerate(rng.uniform(0.15, 0.9, n_obs)):  # an observation vector, drawn as a strip of cells (illustrative)
        ax.add_patch(Rectangle((xo + k * cell, yc - 0.06), cell, 0.12, fc=to_rgba(SELECTOR, v), ec="white", lw=0.3, zorder=3))
    x_obs1 = xo + n_obs * cell
    ax.text(xo + 0.5 * n_obs * cell, yc - 0.10, "first observation", ha="center", va="top", fontsize=8, color=INK)
    xk, wk = x_obs1 + 0.45, 0.80
    ax.add_patch(FancyBboxPatch((xk, yc - 0.13), wk, 0.26, boxstyle="round,pad=0.0,rounding_size=0.04", lw=1.0, ec=SELECTOR,
                                fc=to_rgba(SELECTOR, 0.15), zorder=3))
    ax.text(xk + 0.5 * wk, yc, "classifier", ha="center", va="center", fontsize=FS, color=INK, zorder=4)
    inner((x_obs1 + 0.06, yc), (xk - 0.02, yc))
    xd, wd = xk + wk + 0.45, 1.45
    xs = dots(ax, xd, yc, wd, pick=3, ms=6.0)
    inner((xk + wk + 0.02, yc), (xs[0] - 0.12, yc))
    ax.text(xd + 0.5 * wd, yc - 0.13, "policy of that site", ha="center", va="top", fontsize=8, color=INK)
    xe = xs[-1] + 0.5
    inner((xs[-1] + 0.12, yc), (xe, yc))
    ax.text(xe + 0.06, yc, "episode", ha="left", va="center", fontsize=FS, color=INK)

    save(fig, "cur5_chains", exts=("pdf", "png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
