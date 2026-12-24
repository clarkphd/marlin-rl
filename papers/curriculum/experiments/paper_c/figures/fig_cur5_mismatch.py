"""Sound speed mismatch on the benchmark (Paper C, main text, Section VII-E, Fig. "mismatch"; layout of 5 Nov 2026).

(a) Per regime, each final policy's benchmark success with the forecast-error estimate observed (filled marker, the
    main benchmark) and with the true profile observed (open marker, the secondary score) on the same episodes,
    joined by a line: IQM over seeds of each seed's site-mean success in the regime, stratified bootstrap 95 %
    intervals (cur5_common). The axis of each regime spans its own values.
(b) Per site, the change in success when the estimate replaces the true profile in the observation (estimate minus
true, percentage points) for S3 (trained without mismatch), S4a (mismatch, RD) and S4b (mismatch, RI): IQM over
seeds of the paired per-seed difference on the same 100 episodes, bootstrap 95 % interval over seeds. Shaded: the
deep sites and the Grand Banks, where the profile can change detection (Section VI). Layout (figure-sizing audit, 5
Nov 2026): (a) above (b), one column per regime (deep, shelf, shallow), so that each site of (b) sits below its
regime in (a). The columns of (a) share the policy axis (codes on the first only) and keep their own success scales;
the columns of (b) share the change axis (sites along it, the three policies dodged, vertical intervals). Markers
about 6 pt, interval lines 1.4 pt. Subfigures: (a) and (b) keep their titles without the letter, and
style.save_panels writes each row, its three regime columns and its legend, as cur5_mismatch_{a,b}.{pdf,png}.

Reads experiments/paper_c/output/cur5_results.json (schema in cur5_results_schema.py); with --mock, SYNTHETIC data,
a watermark and a loud warning. Writes figures/generated/cur5_mismatch.{pdf,png}, the panels cur5_mismatch_{a,b}.{pdf,png}
and cur5_mismatch_numbers.json (for mock data output/cur5_mismatch_numbers_MOCK.json instead). Plotting only: no
training or evaluation is run.
Run from the repository root: python experiments/paper_c/figures/fig_cur5_mismatch.py [--mock]

Reader names (figure audit, 11 Nov 2026; appearance and labels only, no statistic changed): the policies are named in
full (ARM_NAME: "Stage 2", "Stage 3 (from Stage 2d)", ...) on the policy axis of (a) and in the legend of (b), never by
code; the success quantity is "Episodes captured (%)"; no title is drawn above a row (the sub-captions name the rows;
the regime tag above each column stays). The three columns of (a) now share ONE success range (the values of all three
regimes, same rule as before for the limits), each with its own tick labels, so the single axis label under the row
holds for every column. Backup: scratchpad joe/bak/fig_cur5_mismatch_pre_joe_2026-11-11.py.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402
from matplotlib.legend_handler import HandlerErrorbar  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import cur5_common as C  # noqa: E402
import cur5_results_schema as S  # noqa: E402
from style import CLASS_LABEL, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_mismatch"
H_IN = 4.42           # 4.30 until 5 Nov 2026: the full site names of (b) take two lines (TICK)
A_ROW = (0.35, 1.78)  # (a): axes top and height, inches from the top of the page
B_ROW = (2.70, 1.30)  # (b)
#: tick labels of (b): the full site names, the four long ones on two lines
TICK = {"ne_pacific": "North-east\nPacific", "indian_ocean": "Central\nIndian Ocean", "nw_australia": "North-west\nAustralia",
        "north_sea": "Southern\nNorth Sea"}
#: (a) rows, top to bottom, grouped by stage (a gap between groups)
ROW_GROUPS = [["S2", "S2d"], ["S3", "S3f2d", "S3d"], ["S4a", "S4b"]]
DELTA_POLICIES = ["S3", "S4a", "S4b"]
#: the name a reader sees for each policy; the codes stay internal (11 Nov 2026). As fig_cur5_results.ARM_NAME.
ARM_NAME = {"S2": "Stage 2", "S2d": "Stage 2d", "S3": "Stage 3", "S3f2d": "Stage 3 (from Stage 2d)", "S3d": "Stage 3d",
            "S4a": "Stage 4a", "S4b": "Stage 4b"}
#: policy-axis labels of (a): the long name on two lines
ARM_TICK = {**ARM_NAME, "S3f2d": "Stage 3\n(from Stage 2d)"}
#: (a): True, one success range for the three regime columns (limits from the values of all regimes; grid every 10,
#: labels every 20) and one axis label under the row; False, each column spans its own values (the layout until
#: 11 Nov 2026) and then carries its own axis label, so that no label is shared between different ranges
SHARED_RANGE = True
LEGEND_A_IN, LEGEND_B_IN = 0.255, 0.115   # centre of each legend line above its row's axes top, inches
SHADE = "#EBEBEB"
PAIR_DY = 0.24      # (a) the true marker sits PAIR_DY above the row, the estimate marker PAIR_DY below
DODGE = 0.24        # (b) horizontal spacing of the three policies within a site (sites one unit apart)
MS_SCALE = 6.0 / C.MARKER_SIZE["o"]   # markers at 6 pt ("o"; the other shapes matched to it by C.MARKER_SIZE)
CI_LW = 1.4         # interval lines, (a) and (b)
WSPACE = 0.11       # gap between the regime columns, as a fraction of the column width (each column of (a) has its
                    # own success scale, so the end tick labels of neighbouring columns need clear space)


def rows(groups, gap=0.45):
    y, out = 0.0, {}
    for g in groups:
        for k in g:
            out[k] = y
            y += 1.0
        y += gap
    return out


def nice_limits(lo: float, hi: float, min_span: float, pad: float, step: float, cap: tuple[float, float]) -> tuple[float, float]:
    lo, hi = lo - pad, hi + pad
    if hi - lo < min_span:
        c = 0.5 * (lo + hi)
        lo, hi = c - min_span / 2, c + min_span / 2
    lo, hi = step * math.floor(lo / step), step * math.ceil(hi / step)
    return max(lo, cap[0]), min(hi, cap[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_args(ap)
    args = ap.parse_args()
    R = C.prepare(args, "fig_cur5_mismatch.py")
    mock = S.is_mock(R)
    apply_style()

    W, H = TEXT_WIDTH_IN, H_IN
    fig = plt.figure(figsize=(W, H))

    def axes_at(x, top, w, h, **kw):
        return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H], **kw)

    L, Rm = 0.88, 0.08                     # left: the policy names of (a) (the longest on two lines) and (b)'s y label
    cw = (W - L - Rm) / (3 + 2 * WSPACE)   # column width, one column per regime
    gc = WSPACE * cw
    ya, ha = A_ROW
    yb, hb = B_ROW
    nums = {"figure": NAME, "script": "experiments/paper_c/figures/fig_cur5_mismatch.py", "mock": mock,
            "source": R.get("source"), "seeds": R["seeds"]}

    # ---------------------------------------------------------------- (a) estimate against true observed, per regime
    pols = [p for g in ROW_GROUPS for p in g if p in R["benchmark"]["policies"]]
    ry = rows([[p for p in g if p in pols] for g in ROW_GROUPS])
    vals = {r: {p: {c: C.success_iqm(R, p, c, r) for c in S.CONDITIONS} for p in pols} for r in S.REGIMES}
    nums["success_by_regime"] = {r: {p: {c: {"iqm_pct": 100 * v[0], "ci95_pct": [100 * v[1], 100 * v[2]]}
                                         for c, v in d.items()} for p, d in vr.items()} for r, vr in vals.items()}
    axes_a = []
    for i, regime in enumerate(S.REGIMES):
        ax = axes_at(L + i * (cw + gc), ya, cw, ha, **({"sharey": axes_a[0]} if axes_a else {}))
        axes_a.append(ax)
        # the limits rule of before, applied to all regimes together (SHARED_RANGE) or to this regime
        allv = [100 * x for r_ in (S.REGIMES if SHARED_RANGE else (regime,)) for p in pols for c in S.CONDITIONS
                for x in vals[r_][p][c]]
        lo, hi = nice_limits(float(np.nanmin(allv)), float(np.nanmax(allv)), 20.0, 2.0, 10.0, (0.0, 100.0))
        for p in pols:
            st = C.ARM_STYLE[p]
            y = ry[p]
            (te, tlo, thi), (ee, elo, ehi) = vals[regime][p]["true"], vals[regime][p]["estimate"]
            ax.plot([100 * te, 100 * ee], [y - PAIR_DY, y + PAIR_DY], color=st["color"], lw=0.8, zorder=3)
            for (v, vlo, vhi), dy, filled in (((te, tlo, thi), -PAIR_DY, False), ((ee, elo, ehi), PAIR_DY, True)):
                ax.plot([100 * vlo, 100 * vhi], [y + dy, y + dy], color=st["color"], lw=CI_LW, zorder=2,
                        solid_capstyle="butt")
                ax.plot(100 * v, y + dy, ls="none", marker=st["marker"], ms=C.msize(st["marker"], MS_SCALE),
                        mfc=st["color"] if filled else "white", mec=st["color"], mew=1.0, zorder=4)
        ax.set_xlim(lo, hi)
        span = hi - lo
        ax.set_xticks(np.arange(hi, lo - 0.1, -10.0)[::-1])   # ticks run down from the upper limit, so it is labelled
        every = 10 if span <= 60 else 20                      # a grid line every 10, a label every 10 or 20
        ax.xaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _, hi=hi, every=every: f"{v:g}" if abs((hi - v) / every - round((hi - v) / every)) < 1e-6 else ""))
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=2.5, pad=2)
        ax.grid(axis="y", visible=False)
        ax.set_title(CLASS_LABEL[regime], fontsize=8, color=INK, pad=3)
        if i == 0:   # the policy axis is shared: limits, ticks and codes are set once
            ax.set_ylim(max(ry.values()) + 0.6, -0.6)
            ax.set_yticks([ry[p] for p in pols])
            ax.set_yticklabels([ARM_TICK[p] for p in pols], linespacing=0.95)
        else:
            ax.tick_params(axis="y", labelleft=False)
    for ax in ([axes_a[1]] if SHARED_RANGE else axes_a):   # one label centred under the row only when the range is one
        ax.set_xlabel("Episodes captured (%)", labelpad=2)

    # ---------------------------------------------------------------- (b) change per site, below its regime
    dpols = [p for p in DELTA_POLICIES if p in R["benchmark"]["policies"]]
    nums["delta_by_site"] = {}
    allv, delta = [], {}
    for p in dpols:
        for s in S.SITES:
            v, lo_, hi_ = (100 * x for x in C.delta_iqm(R, p, [s], s))
            allv += [lo_, hi_]
            delta[p, s] = (v, lo_, hi_)
            nums["delta_by_site"].setdefault(s, {})[p] = {"iqm_points": v, "ci95_points": [lo_, hi_],
                                                          "n_seeds": len(C.policy_seeds(R, p))}
    axes_b = []
    for i, regime in enumerate(S.REGIMES):
        ax = axes_at(L + i * (cw + gc), yb, cw, hb, **({"sharey": axes_b[0]} if axes_b else {}))
        axes_b.append(ax)
        sites = list(S.REGIME_SITES[regime])
        for k, s in enumerate(sites):
            if s in S.PROFILE_SENSITIVE:
                ax.axvspan(k - 0.5, k + 0.5, color=SHADE, lw=0, zorder=0)
        ax.axhline(0.0, color=INK, lw=0.7, zorder=1)
        for j, p in enumerate(dpols):
            st = C.ARM_STYLE[p]
            off = (j - (len(dpols) - 1) / 2) * DODGE
            for k, s in enumerate(sites):
                v, lo_, hi_ = delta[p, s]
                ax.plot([k + off, k + off], [lo_, hi_], color=st["color"], lw=CI_LW, zorder=2, solid_capstyle="butt")
                ax.plot(k + off, v, ls="none", marker=st["marker"], ms=C.msize(st["marker"], MS_SCALE), mfc=st["color"],
                        mec="white", mew=0.5, zorder=4)
        ax.set_xlim(-0.5, len(sites) - 0.5)
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels([TICK.get(s, S.SITES[s]["short"]) for s in sites])
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", length=2.5, pad=2)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(CLASS_LABEL[regime], color=MUTED, labelpad=2)   # the regime of each group of sites
        if i:
            ax.tick_params(axis="y", labelleft=False)
    axb = axes_b[0]   # the change axis is shared: limits, ticks and label are set once
    lo, hi = nice_limits(float(np.nanmin(allv + [0.0])), float(np.nanmax(allv + [0.0])), 8.0, 1.0, 2.0, (-100.0, 100.0))
    axb.set_ylim(lo, hi)
    span = hi - lo
    step = 2 if span <= 12 else (4 if span <= 24 else 10)
    axb.set_yticks(np.arange(math.ceil(lo / step) * step, hi + 0.01, step))
    axb.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+g}".replace("-", "−") if v else "0"))
    axb.set_ylabel("Change in episodes captured\n(percentage points)", labelpad=2)
    # the y label of (b) starts where the policy names of (a) start, so that the two subfigures have one width and their
    # regime columns stay aligned when each is centred on the page
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    target = axes_a[0].get_tightbbox(rend).x0
    bb = axb.yaxis.label.get_window_extent(rend)
    if bb.x0 > target:
        x_lab = axb.transAxes.inverted().transform((bb.x1, 0.0))[0]
        for _ in range(3):   # the label's anchor is not exactly its right edge: converge on the measured left edge
            x_lab -= (axb.yaxis.label.get_window_extent(rend).x0 - target) / axb.bbox.width
            axb.yaxis.set_label_coords(x_lab, 0.5)
            fig.canvas.draw()

    # ---------------------------------------------------------------- legends, right-aligned on each panel's label line
    def line_centre(top_in: float, above_in: float) -> float:
        """Figure fraction of the line ``above_in`` inches above an axes top at ``top_in`` inches from the page top."""
        return 1 - (top_in - above_in) / H

    ref = "#555555"
    ms_ref = C.msize("o", MS_SCALE)
    h_a = [Line2D([], [], ls="none", marker="o", ms=ms_ref, mfc="white", mec=ref, mew=1.0, label="True profile observed"),
           Line2D([], [], ls="none", marker="o", ms=ms_ref, mfc=ref, mec=ref, mew=1.0,
                  label="Forecast-error estimate observed")]
    leg_a = fig.legend(handles=h_a, loc="center right", ncol=2, frameon=False,
                       bbox_to_anchor=(1 - Rm / W, line_centre(ya, LEGEND_A_IN)), handlelength=1.0, handletextpad=0.4,
                       columnspacing=1.2, borderaxespad=0.0, borderpad=0.0)
    h_b = []
    for p in dpols:   # marker with a vertical bar, as drawn in (b)
        st = C.ARM_STYLE[p]
        mk = Line2D([], [], ls="none", marker=st["marker"], ms=C.msize(st["marker"], MS_SCALE), mfc=st["color"],
                    mec="white", mew=0.5)
        h_b.append(ErrorbarContainer((mk, (), (LineCollection([], colors=st["color"], linewidths=CI_LW),)),
                                     has_xerr=False, has_yerr=True, label=ARM_NAME[p]))
    h_b.append(Patch(facecolor=SHADE, edgecolor="none", label="Profile can change detection"))
    leg_b = fig.legend(handles=h_b, loc="center right", ncol=len(h_b), frameon=False,
                       bbox_to_anchor=(1 - Rm / W, line_centre(yb, LEGEND_B_IN)), handlelength=1.4, handletextpad=0.4,
                       columnspacing=1.1, borderaxespad=0.0, borderpad=0.0,
                       handler_map={ErrorbarContainer: HandlerErrorbar(yerr_size=0.7)})   # bar 1.4 x the font size

    if mock:
        C.add_mock_watermark(fig, axes_a + axes_b)
    save(fig, NAME, exts=("pdf", "png"))
    # one file per subfigure; a 4 pt margin, as the vertical bars of the legend handles of (b) (1.4 x the font size)
    # reach 2.8 pt beyond the legend's own box, which is all the crop measures
    # an empty text at the right-hand extent of (a) (its last tick label), kept with (b): both crops then have one width
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    x1 = fig.transFigure.inverted().transform((max(ax.get_tightbbox(rend).x1 for ax in axes_a), 0.0))[0]
    edge_b = fig.text(x1, axes_b[-1].get_position().y0, "")
    save_panels(fig, [("a", axes_a + [leg_a]), ("b", axes_b + [leg_b, edge_b])], NAME, pad_pt=4.0)
    C.write_numbers(nums, NAME, mock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
