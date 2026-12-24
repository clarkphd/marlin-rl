"""Two profiles per episode, from real ATL3 states: the conditioning profile the policy observes, the true profile
the episode draws, and the 15 Hz Range-independent propagation loss fields the two produce at the task geometry.

Abbreviations spelled out: the panel titles name the propagation loss in words ("expected: propagation loss for
c_obs", "met: propagation loss for c_true", "propagation-loss difference |PL_true - PL_obs|"; were "PL for...") and
the colour bar of (d) reads "Loss difference |dPL| (dB)". This is the first save through style.save since 13 Oct
(the 13 Oct file was cropped to its content), so the 6 to 7 pt text is raised to the 8 pt floor; the figure is 3.25
in tall (was 0.36 of the width), the margins and the key of (a) are placed so that every label is on the page, the
long key entry is broken over two lines, the panel titles sit 0.05 above the axes (the title of (b) touched its "0"
tick label) and "full column" is written in the free lower left of the inset. The two fields are re-solved on every
run (two range-independent solves, a few seconds); output/mismatch_concept_numbers.json is unchanged by this edit.
Subfigures: the panel letters are no longer drawn; each panel keeps its bold title where the "(a)..." label stood.
The key of (a), which runs on under (b), is drawn as a figure legend at the same anchor (unchanged on the page) so
that it can be saved as a strip of its own. style.save_panels writes mismatch_concept_a to _d, the two colour bars
as one strip (mismatch_concept_cbar, as they sit under (b) to (d)) and the key (mismatch_concept_legend), for LaTeX
subfigures whose sub-captions carry the letters. Each panel file is as tall as the row, so the panels stand in LaTeX
as they do in the figure. The layout is unchanged. Run from the repository root: python
experiments/paper_c/figures/fig_mismatch_concept.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
from style import (COLORS, INK, MUTED, TEXT_WIDTH_IN, PL_CMAP, PL_VMIN, PL_VMAX, PL_LABEL, PL_TICKS, MARKER_SOURCE,
                   MIN_TEXT_PT, apply_style, depth_axis_km, save, save_panels, PAPER_C)

FREQ = 15.0
SOURCE_XY = (30000.0, 30000.0)
SOURCE_DEPTH = 500.0
RECEIVER_DEPTH = 100.0
R_MIN = 1000.0          # the near field excluded from the difference statistics, as in pl_calibration.py
THRESHOLD_DB = 6.0
Z_SHOW = 600.0          # the upper column shown in panel (a)
FIG_H = 3.25            # in (0.36 of the width, 2.57 in, before the 8 pt floor)
C_TRUE_LABEL = "$c_{\\mathrm{true}}$: true profile, drawn for the episode"
C_OBS_LABEL = "$c_{\\mathrm{obs}}$: conditioning profile, the estimate the policy observes"


def panel_title(ax, text: str, x: float, y: float) -> None:
    """The panel's title, bold, where style.panel_label drew "(a)  title" (the letter is now the LaTeX sub-caption's)."""
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT, fontweight="bold", color=INK)


def _labelled(*axes) -> list:
    """Axes with their visible axis labels, for save_panels: matplotlib's Axes.get_tightbbox counts an axis label only at
    its centre (a layout-only box), so a label longer than its axes would be cropped from the panel file."""
    out = []
    for a in axes:
        out.append(a)
        out += [lab for lab in (a.xaxis.label, a.yaxis.label) if lab.get_visible() and lab.get_text().strip()]
    return out


def _row_height(fig, panels) -> list:
    """For panels side by side in one row: per panel, a zero-width rectangle at its centre spanning the height of the whole
    row. It is never drawn (not added to the figure); given to save_panels with its panel, it makes every panel file of the
    row as tall as the row, so that in LaTeX, where a [t] subfigure aligns the bottom edge of its image, the panels stand
    exactly as they do in the figure (otherwise a panel whose x label hangs lower would be raised by the difference)."""
    from matplotlib.axes._base import _AxesBase
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [Bbox.union([a.get_tightbbox(r) if isinstance(a, _AxesBase) else a.get_window_extent(r) for a in arts]) for arts in panels]
    to_fig = fig.transFigure.inverted()
    (_, y0), (_, y1) = to_fig.transform([(0.0, min(b.y0 for b in boxes)), (0.0, max(b.y1 for b in boxes))])
    xs = [to_fig.transform([(0.5 * (b.x0 + b.x1), 0.0)])[0][0] for b in boxes]
    return [Rectangle((x, y0), 0.0, y1 - y0, transform=fig.transFigure, fill=False, lw=0) for x in xs]


def pick_held_out(ev_profiles: np.ndarray, med: np.ndarray, z: np.ndarray) -> tuple[int, float, float]:
    """The held-out profile whose sigma of (c_true - c_obs) over the upper 200 m is the median of the block."""
    dev = ev_profiles - med
    s200 = dev[:, z <= 200.0].std(axis=1)
    k = int(np.argsort(s200)[s200.size // 2])
    return k, float(s200[k]), float(dev[k].std())


def solve_two(profiles: list[np.ndarray]):
    from pl_calibration import build_env
    env, ocean_cfg = build_env("atl3", 1.0)
    oc = env.ocean
    out = []
    for prof in profiles:
        oc._set_range_independent_field(prof)
        oc._build_interpolators()
        oc.bump_field_version()
        res = env._cached_prop.precompute(FREQ, SOURCE_XY, SOURCE_DEPTH, RECEIVER_DEPTH)
        out.append(np.asarray(res.pl_grid, dtype=np.float64))
    ranges, depths = np.asarray(res.ranges, dtype=float), np.asarray(res.depths, dtype=float)
    env.close()
    return out, ranges, depths, float(ocean_cfg["bathymetry"]["depth_m"])


def main() -> None:
    apply_style()
    tr = np.load(sites.SITES["atl3"]["pool_train"]); ev = np.load(sites.SITES["atl3"]["pool_eval"])
    z, c_obs = tr["depths"], tr["median"]
    k, s200, sfull = pick_held_out(ev["profiles"], c_obs, z)
    c_true = ev["profiles"][k]
    dc = c_true - c_obs

    (pl_obs, pl_true), r, zp, water_depth = solve_two([c_obs, c_true])
    dpl = np.abs(pl_true - pl_obs)
    stat = dpl[r >= R_MIN][:, zp <= water_depth]
    mean_dpl, frac6, max_dpl = float(stat.mean()), float((stat > THRESHOLD_DB).mean()), float(stat.max())
    numbers = {"held_out_index": k, "sigma_dc_upper200": s200, "sigma_dc_full": sfull, "field_mean_dpl_db": mean_dpl,
               "frac_cells_over_6db": frac6, "max_dpl_db": max_dpl, "max_abs_dc_m_s": float(np.abs(dc).max()),
               "max_abs_dc_below_600m_m_s": float(np.abs(dc[z > Z_SHOW]).max()), "water_depth_m": water_depth}
    print(json.dumps(numbers, indent=1))
    (PAPER_C / "output").mkdir(exist_ok=True)
    (PAPER_C / "output" / "mismatch_concept_numbers.json").write_text(json.dumps(numbers, indent=1))

    rk = r / 1000.0
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, FIG_H))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.0, 1.0, 1.0], wspace=0.3, left=0.075, right=0.985,
                          top=1.0 - 0.36 / FIG_H, bottom=1.12 / FIG_H)

    # (a) the two profiles over the upper column, the mismatch shaded, the full column as an inset
    ax = axa = fig.add_subplot(gs[0, 0]); m = z <= Z_SHOW
    ax.fill_betweenx(z[m], c_obs[m], c_true[m], color=COLORS["primary"], alpha=0.22, lw=0)
    ax.plot(c_obs[m], z[m], color=INK, lw=1.2, ls=(0, (4, 2)))
    ax.plot(c_true[m], z[m], color=COLORS["primary"], lw=1.2)
    ax.set_ylim(Z_SHOW, 0); ax.set_xlabel("Sound speed (m s$^{-1}$)"); ax.set_ylabel("Depth (m)")
    # a figure legend anchored in the axes of (a), exactly where the axes legend was, so that it is a strip of its own
    leg = fig.legend(handles=[Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 2)), label="$c_{\\mathrm{obs}}$: conditioning profile, the estimate the policy observes"),
                       Line2D([], [], color=COLORS["primary"], lw=1.2, label="$c_{\\mathrm{true}}$: true profile, drawn for the episode"),
                       Patch(fc=COLORS["primary"], alpha=0.22, label=f"$\\Delta c = c_{{\\mathrm{{true}}}} - c_{{\\mathrm{{obs}}}}$: $\\sigma_{{\\Delta c}}$ = "
                             f"{s200:.1f} m s$^{{-1}}$ (upper 200 m),\n{sfull:.1f} m s$^{{-1}}$ (full column)")],
              fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(-0.3, -0.24), bbox_transform=ax.transAxes,
              handlelength=1.4, borderaxespad=0.0,
              labelspacing=0.4, handletextpad=0.6)
    ins = ax.inset_axes([0.5, 0.1, 0.47, 0.4])
    ins.plot(c_obs, z, color=INK, lw=0.8, ls=(0, (4, 2))); ins.plot(c_true, z, color=COLORS["primary"], lw=0.8)
    ins.set_ylim(z[-1], 0); ins.set_xlim(1480, 1548); ins.set_xticks([1500, 1540]); ins.xaxis.tick_top()
    ins.set_yticks([0, 3000, 6000]); ins.set_yticklabels(["0", "3", "6 km"])
    ins.tick_params(labelsize=7, length=1.5, pad=1.5); ins.grid(False)
    ins.text(0.06, 0.04, "full\ncolumn", transform=ins.transAxes, ha="left", va="bottom", fontsize=8, color=MUTED, linespacing=1.0)
    panel_title(ax, "two profiles per episode", x=-0.30, y=1.05)

    # (b), (c): the field the policy expects and the field it meets
    axes = []
    for col, (pl, title) in enumerate(((pl_obs, "expected: propagation loss\nfor $c_{\\mathrm{obs}}$"),
                                       (pl_true, "met: propagation loss\nfor $c_{\\mathrm{true}}$")), start=1):
        axm = fig.add_subplot(gs[0, col], sharey=axes[0] if axes else None)
        im = axm.pcolormesh(rk, zp, pl.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="auto", rasterized=True)
        axm.scatter([0.0], [SOURCE_DEPTH], **MARKER_SOURCE, clip_on=False)
        axm.set_ylim(zp[-1], 0); axm.set_xlim(0, rk[-1]); axm.set_xlabel("Range (km)"); axm.grid(False)
        panel_title(axm, title, x=-0.12 if col == 1 else -0.06, y=1.05)
        axes.append(axm)
    depth_axis_km(axes[0], "Depth (km)"); axes[0].set_xticks([0, 10, 20, 30, 40])
    axes[1].set_xticks([0, 10, 20, 30, 40]); axes[1].tick_params(labelleft=False)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", pad=0.2, fraction=0.045, aspect=45, ticks=PL_TICKS)
    cb.set_label(PL_LABEL, fontsize=8); cb.ax.tick_params(labelsize=7)

    # (d) the absolute difference
    axd = fig.add_subplot(gs[0, 3], sharey=axes[0])
    imd = axd.pcolormesh(rk, zp, dpl.T, cmap="Blues", vmin=0, vmax=20, shading="auto", rasterized=True)
    axd.set_ylim(zp[-1], 0); axd.set_xlim(0, rk[-1]); axd.set_xlabel("Range (km)"); axd.set_xticks([0, 10, 20, 30, 40]); axd.grid(False)
    axd.tick_params(labelleft=False)
    axd.text(0.97, 0.05, f"mean {mean_dpl:.1f} dB\n{100 * frac6:.0f} % of cells > {THRESHOLD_DB:g} dB", transform=axd.transAxes,
             ha="right", va="bottom", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    panel_title(axd, "propagation-loss difference\n$|\\mathrm{PL}_{\\mathrm{true}} - \\mathrm{PL}_{\\mathrm{obs}}|$", x=-0.12, y=1.05)
    cbd = fig.colorbar(imd, ax=[axd], orientation="horizontal", pad=0.2, fraction=0.045, aspect=22, ticks=[0, 5, 10, 15, 20])
    cbd.set_label("Loss difference $|\\Delta\\mathrm{PL}|$ (dB)", fontsize=8); cbd.ax.tick_params(labelsize=7)

    save(fig, "mismatch_concept")
    # one file per subfigure, each as tall as the row so that the four stand in LaTeX as in the figure (the profiles of (a)
    # reach lower than the fields); the colour bars (that of (b) and (c) shared, that of (d) level with it) and the key of
    # the profiles are strips of their own
    row = [_labelled(axa), _labelled(axes[0]), _labelled(axes[1]), _labelled(axd)]
    row = [arts + [span] for arts, span in zip(row, _row_height(fig, row))]
    save_panels(fig, list(zip("abcd", row)) + [("cbar", _labelled(cb.ax, cbd.ax)), ("legend", [leg])], "mismatch_concept")
    plt.close(fig)


if __name__ == "__main__":
    main()
