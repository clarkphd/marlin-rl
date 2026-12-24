"""The two environmental observation components at three sites: what is sampled, and what the policy sees.

Columns: a deep site (ATL3), a shelf site (Celtic Sea) and a shallow site (Southern North Sea), each one held-out
episode over the real GEBCO seabed with an estimate up to 90 days old observed (the evaluation setting). Rows:
(a) the seabed around the platform with the 16 section samples along its heading; (b) the seabed section in metres
with the reference depth; (c) the conditioning profile against the Munk reference at the 16 sample depths; (d) the
32 encoded values, the deviations the policy observes. Run from the repository root.

Layout: designed at the text width and included at natural size, every text at the style floors (8 pt, ticks 7 pt),
rows closer together. Row (d) shares one encoded-value axis; the maps of row (a) carry the same 0/20/40 km ticks, so
only the first is labelled (the Celtic Sea box is 43 x 45 km, so the axes are not shared, which would clip it); rows
(b) and (c) keep their own depth axes, which differ by two orders of magnitude between the sites. The colour bar
sits beside the last map so the columns stay aligned; the profile and Munk curves of (c) are labelled directly in
the last column, and the seabed and profile labels of (d) sit on the side of zero their bars leave free.

Subfigures: the row letters (a) to (d) are no longer drawn; each row is also saved on its own by style.save_panels
(observation_components_a to _d, the colour bar with the maps of (a) and the encoded-shoaling axes with the sections
of (b)), for LaTeX subfigures whose sub-captions carry the letters. Every row is saved over the same horizontal
extent (that of all four rows together), so the three site columns stay aligned when the rows are stacked. The
layout is unchanged.
"""

from __future__ import annotations

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from style import COLORS, INK, MUTED, TEXT_WIDTH_IN, MARKER_START, apply_style, save, save_panels, PAPER_B
import sites
from build_v32_configs import cached_pe
from marlin.config.loader import load_config
from marlin.ocean.sound_speed import munk_ssp

SITES_SHOWN = [("atl3", "ATL3 (deep)"), ("celtic_sea", "Celtic Sea (shelf)"), ("north_sea", "Southern North Sea (shallow)")]
EPISODE_SEED = 100_011
REF_DEPTH, DEPTH_SCALE, AXIS_SPEED, SPEED_SCALE = 3900.0, 4000.0, 1500.0, 50.0

# Layout, in inches at the printed size.
FIG_W = TEXT_WIDTH_IN
LEFT, RIGHT, GAP = 0.50, 0.62, 0.58   # margins (colour bar and encoded-shoaling label on the right); column gap (the (b) twin ticks)
COL_W = (FIG_W - LEFT - RIGHT - 2 * GAP) / 3
ROW_H = [COL_W, 1.0, 1.2, 0.9]        # (a) square maps, (b) section, (c) profile, (d) encoded values
TOP, ROW_GAP, BOTTOM = 0.20, 0.36, 0.36
FIG_H = TOP + sum(ROW_H) + 3 * ROW_GAP + BOTTOM
#: (c): where the estimate's age sits (axes x, axes y, vertical alignment), clear of the curves and the open markers
AGE_NOTE = {"atl3": (0.97, 0.62, "center"), "celtic_sea": (0.97, 0.03, "bottom"), "north_sea": (0.97, 0.03, "bottom")}


def observe(site: str) -> dict:
    ocean = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=False, observed="lagged", lag_days_max=90.0, real_seabed=True)
    cfg = load_config(str(PAPER_B / "env_config_atl3_envobs.json"), overrides=cached_pe(ocean))
    env = gym.make("Marlin-v3", config=cfg)
    obs, _ = env.reset(seed=EPISODE_SEED)
    u = env.unwrapped
    builder = next(v for v in vars(u).values() if hasattr(v, "_env_slices"))
    (a, b), (c, d) = builder._env_slices()
    section = np.asarray(u._seabed_section(), dtype=float)
    profile = np.asarray(u._conditioning_profile(), dtype=float)
    depths = np.asarray(u.ocean.z_vals, dtype=float)
    idx = np.linspace(0, len(profile) - 1, 16).astype(int)
    pos = np.asarray(u.platform.position, dtype=float)
    ori = np.asarray(u.platform.orientation, dtype=float)
    heading = float(np.arctan2(ori[1], ori[0]))
    length = u.SEABED_SECTION_FRACTION * min(u.ocean.x_size, u.ocean.y_size)
    r = np.linspace(0.0, length, u.SEABED_SECTION_SAMPLES)
    sx = np.clip(pos[0] + r * np.cos(heading), 0.0, u.ocean.x_size)
    sy = np.clip(pos[1] + r * np.sin(heading), 0.0, u.ocean.y_size)
    out = {"enc_seabed": obs[a:b].copy(), "enc_profile": obs[c:d].copy(), "section": section, "r_km": r / 1e3,
           "profile": profile, "depths": depths, "idx": idx, "munk": munk_ssp(depths, c1=AXIS_SPEED),
           "bathy": np.asarray(u.ocean._bathy_2d, dtype=float), "xg": np.asarray(u.ocean.x_vals) / 1e3, "yg": np.asarray(u.ocean.y_vals) / 1e3,
           "pos_km": pos[:2] / 1e3, "sx_km": sx / 1e3, "sy_km": sy / 1e3, "water_depth": float(section[0]),
           "domain": (u.ocean.x_size / 1e3, u.ocean.y_size / 1e3), "draw": getattr(u.ocean, "last_draw", None)}
    env.close()
    return out


def _labelled(*axes) -> list:
    """Axes with their visible axis labels, for save_panels: matplotlib's Axes.get_tightbbox counts an axis label only at
    its centre (a layout-only box), so a label longer than its axes would be cropped from the panel file."""
    out = []
    for a in axes:
        out.append(a)
        out += [lab for lab in (a.xaxis.label, a.yaxis.label) if lab.get_visible() and lab.get_text().strip()]
    return out


def _row_spans(fig, rows) -> list:
    """For each row, a zero-height rectangle spanning the horizontal extent of all the rows together. It is never drawn
    (not added to the figure); given to save_panels with the row, it makes every row file the same width, so the three
    site columns stay aligned when the rows are stacked as subfigures."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [Bbox.union([a.get_tightbbox(r) if isinstance(a, Axes) else a.get_window_extent(r) for a in arts]) for arts in rows]
    to_fig = fig.transFigure.inverted()
    (x0, _), (x1, _) = to_fig.transform([(min(b.x0 for b in boxes), 0.0), (max(b.x1 for b in boxes), 0.0)])
    ys = [to_fig.transform([(0.0, 0.5 * (b.y0 + b.y1))])[0][1] for b in boxes]
    return [Rectangle((x0, y), x1 - x0, 0.0, transform=fig.transFigure, fill=False, lw=0) for y in ys]


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    data = [(label, observe(site)) for site, label in SITES_SHOWN]
    n = len(data)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    axes = np.empty((4, n), dtype=object)
    y = FIG_H - TOP
    for row in range(4):
        y -= ROW_H[row]
        for k in range(n):
            rect = ((LEFT + k * (COL_W + GAP)) / FIG_W, y / FIG_H, COL_W / FIG_W, ROW_H[row] / FIG_H)
            axes[row, k] = fig.add_axes(rect, sharey=axes[3, 0] if row == 3 and k > 0 else None)  # (d): one encoded-value axis
        y -= ROW_GAP
    norm = LogNorm(vmin=10.0, vmax=6000.0)
    im = None
    twins = []  # the encoded-shoaling axes of (b): twins are not children of their axes, so save_panels is given them
    for k, ((label, e), (site, _)) in enumerate(zip(data, SITES_SHOWN)):
        # (a) the seabed around the platform and the section samples
        ax = axes[0, k]
        im = ax.pcolormesh(e["xg"], e["yg"], np.clip(e["bathy"].T, 10.0, 6000.0), cmap="Blues", norm=norm, shading="auto", rasterized=True, alpha=0.9)
        ax.plot(e["sx_km"], e["sy_km"], color=COLORS["warning"], lw=1.0, zorder=3)
        ax.scatter(e["sx_km"], e["sy_km"], s=5, color=COLORS["warning"], zorder=4, lw=0)
        ax.scatter(e["pos_km"][0], e["pos_km"][1], **MARKER_START)
        xk, yk = e["domain"]
        ax.set_xlim(0, xk); ax.set_ylim(0, yk); ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 20, 40])
        ax.set_title(label, pad=3)
        ax.set_xlabel("Easting (km)", labelpad=1)
        if k == 0:
            ax.set_ylabel("Northing (km)")
        else:
            ax.tick_params(labelleft=False)  # the same 0/20/40 km ticks as the first map
        # (b) the seabed section
        ax = axes[1, k]
        ax.plot(e["r_km"], e["section"], color=COLORS["warning"], lw=1.2, marker="o", ms=2.5, mec="white", mew=0.4, zorder=3)
        dmin, dmax = float(e["section"].min()), float(e["section"].max())
        pad = max(0.15 * (dmax - dmin), 0.08 * dmax, 2.0)
        lo, hi = max(0.0, dmin - pad), dmax + pad
        if lo <= REF_DEPTH <= hi:
            ax.axhline(REF_DEPTH, color=MUTED, lw=0.7, ls="--", zorder=2)
            ax.text(e["r_km"][-1], REF_DEPTH, "reference 3900 m ", ha="right", va="top", color=MUTED)  # under the line, inside the axes
        else:
            ax.text(0.98, 0.04, "reference\n3900 m,\noff scale", transform=ax.transAxes, ha="right", va="bottom", color=MUTED)  # narrow: the shelf sections leave only the lower right
        ax.set_ylim(hi, lo)
        ax.set_xlim(0, e["r_km"][-1])
        ax.set_xlabel("Distance along the heading (km)", labelpad=1)
        if k == 0:
            ax.set_ylabel("Seabed depth (m)")
        tw = ax.twinx()
        twins.append(tw)
        tw.set_ylim((REF_DEPTH - hi) / DEPTH_SCALE, (REF_DEPTH - lo) / DEPTH_SCALE)
        tw.tick_params(colors=COLORS["warning"])
        if k == n - 1:
            tw.set_ylabel("Encoded shoaling", color=COLORS["warning"])
        # (c) the conditioning profile against the Munk reference
        ax = axes[2, k]
        zmax = min(float(e["depths"][-1]), max(1.25 * e["water_depth"], e["water_depth"] + 10.0))
        inwater = e["depths"] <= e["water_depth"]
        ax.plot(e["munk"][inwater], e["depths"][inwater], color=MUTED, lw=0.9, ls="--", zorder=2, label="Munk reference")
        ax.plot(e["profile"][inwater], e["depths"][inwater], color=COLORS["primary"], lw=1.2, zorder=3, label="Conditioning profile")
        zs, cs = e["depths"][e["idx"]], e["profile"][e["idx"]]
        below = zs > e["water_depth"]
        ax.scatter(cs[~below], zs[~below], s=9, color=COLORS["primary"], zorder=4, lw=0)
        ax.scatter(cs[below], np.minimum(zs[below], zmax), s=9, facecolors="none", edgecolors=MUTED, zorder=4, lw=0.6)
        ax.axhline(e["water_depth"], color=COLORS["warning"], lw=0.7, zorder=2)
        ax.set_ylim(zmax, 0)
        cmin = min(e["profile"][inwater].min(), e["munk"][inwater].min()); cmax = max(e["profile"][inwater].max(), e["munk"][inwater].max())
        ax.set_xlim(cmin - 3, cmax + 3)
        ax.set_xlabel("Sound speed (m s$^{-1}$)", labelpad=1)
        if k == 0:
            ax.set_ylabel("Depth (m)")
        if k == n - 1:  # the two curves labelled where they run, in place of a legend that would cover them
            zi, span = e["depths"][inwater], cmax - cmin + 6
            zp = 0.12 * e["water_depth"]
            ax.text(np.interp(zp, zi, e["profile"][inwater]) + 0.04 * span, zp, "Conditioning profile", ha="left", va="center", color=COLORS["primary"])
            zm = 0.45 * e["water_depth"]
            ax.text(np.interp(zm, zi, e["munk"][inwater]) - 0.04 * span, zm, "Munk reference", ha="right", va="center", color=MUTED)
        age = (e["draw"] or {}).get("lag_days") if isinstance(e["draw"], dict) else None
        if age is not None:
            ax_, ay_, ava = AGE_NOTE.get(site, (0.98, 0.04, "bottom"))
            ax.text(ax_, ay_, f"estimate {age:.0f} d old", transform=ax.transAxes, ha="right", va=ava, color=MUTED)
        # (d) what the policy sees
        ax = axes[3, k]
        xs = np.arange(32)
        ax.bar(xs[:16], e["enc_seabed"], color=COLORS["warning"], width=0.8, lw=0)
        ax.bar(xs[16:], e["enc_profile"], color=COLORS["primary"], width=0.8, lw=0)
        ax.axhline(0.0, color=INK, lw=0.5)
        ax.axvline(15.5, color=MUTED, lw=0.5, ls=":")
        ax.set_ylim(-1.05, 1.05); ax.set_xlim(-0.8, 31.8)
        ax.set_xticks([0, 15, 16, 31]); labels = ax.set_xticklabels(["s1", "s16", "p1", "p16"])
        labels[1].set_ha("right"); labels[2].set_ha("left")
        ax.set_xlabel("Observation component", labelpad=1)
        if k == 0:
            ax.set_ylabel("Encoded value")
        else:
            ax.tick_params(labelleft=False)  # the encoded-value axis of the first column
        # each half named on the side of zero its bars leave free
        for x0, vals, name, col in ((7.5, e["enc_seabed"], "seabed", COLORS["warning"]), (23.5, e["enc_profile"], "profile", COLORS["primary"])):
            ax.text(x0, -0.55 if float(np.mean(vals)) > 0 else 0.55, name, ha="center", va="center", color=col)
    cax = axes[0, n - 1].inset_axes([1.06, 0.0, 0.06, 1.0])  # beside the last map, so the columns stay aligned
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Seabed depth (m)")
    save(fig, "observation_components")
    # one file per row, each a subfigure: (a) with its colour bar (an inset of the last map), (b) with its twin axes;
    # every row over the same horizontal extent, so the columns align when the rows are stacked
    rows = [_labelled(*axes[0], cax), _labelled(*axes[1], *twins), _labelled(*axes[2]), _labelled(*axes[3])]
    rows = [arts + [span] for arts, span in zip(rows, _row_spans(fig, rows))]
    save_panels(fig, list(zip("abcd", rows)), "observation_components")
    plt.close(fig)


if __name__ == "__main__":
    main()
