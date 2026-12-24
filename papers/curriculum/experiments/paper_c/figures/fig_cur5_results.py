"""Results of the multi-stage curriculum (Paper C, main text, Section VII, Fig. "results"; layout of 5 Nov 2026).

(a) Training curves: success on each arm's own gate sets (100 deterministic episodes, sets A and B alternating)
    against cumulative training steps, the steps of every earlier stage of the route included. Thin: each seed;
    bold: the IQM over seeds, each seed aligned on its own steps since the arm's start and drawn from the IQM of the
    seeds' start steps; a seed whose arm has ended holds its last evaluation, and an arm that ends at promotion stops
    at its IQM promotion step. Small stars: each seed's promotion (the second of two
    consecutive evaluations with Wilson 95 % lower bound >= 0.70, 79/100); large star: the IQM promotion step at the
    IQM success of those evaluations, drawn when every seed promoted. Dotted: 79 %.
(b) Benchmark success over the nine sites (RD propagation, forecast-error estimate observed; IQM over seeds of each
seed's site-mean success, stratified bootstrap 95 % interval) against the wall-clock cost of the policy's route (IQM
over seeds, bootstrap interval; log scale; cost model of cur5_results_schema). The classical patterns need no
training and sit at zero cost, on the strip left of the axis break. (c-e) Time to capture per regime: the share of
the regime's 300 benchmark episodes captured within t steps, IQM over seeds for S3, S3d, S4a and S4b, one run each
for the lawnmower and the spiral, and the straight run from the start to the capture radius, ceil((r0 - 3 km) / 500
m) steps, which bounds every curve. Layout (figure-sizing audit, 5 Nov 2026): (a) and (b) in width ratio 1.6: 1;
(c-e) share both axes, with y tick labels on (c) only and gaps of 0.07 panel widths; legend symbols drawn larger
than in the panels so that they read beside the 8 pt legend text. Subfigures: each panel keeps its title without the
letter, (c), (d) and (e) each carry the x label (one label under the row until then), and style.save_panels writes
cur5_results_{a,...,e}.{pdf,png} and the two legend rows, which serve every panel, as the strip
cur5_results_legend.{pdf,png}.

Reads experiments/paper_c/output/cur5_results.json (schema in cur5_results_schema.py); with --mock, SYNTHETIC data,
a watermark and a loud warning. Writes figures/generated/cur5_results.{pdf,png}, the panels and the legend strip, and
cur5_results_numbers.json (for mock data output/cur5_results_numbers_MOCK.json instead). Plotting only: no training or
evaluation is run.
Run from the repository root: python experiments/paper_c/figures/fig_cur5_results.py [--mock]

Reader names (figure audit, 11 Nov 2026; appearance and labels only, no statistic changed): every arm is named in full
(ARM_NAME: "Stage 2", "Stage 3 (from Stage 2d)", ...) in the legend and in the direct labels, never by its code; the
success axis of (a) is "Episodes captured (%)" as in (c-e) and that of (b) "Episodes captured, nine sites (%)"; no
title is drawn above a panel (the sub-captions name the panels); the fourth pattern is "Lawnmower, then gradient
climb", the name of the benchmark table; the straight run to the capture radius is "Direct transit, source position
known", also the table's name. The arms take two legend rows and the patterns a third.
Backup: scratchpad joe/bak/fig_cur5_results_pre_joe_2026-11-11.py.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

import cur5_common as C  # noqa: E402
import cur5_results_schema as S  # noqa: E402
from style import INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_results"
H_IN = 4.50
TOP_ROW = (0.66, 1.58)       # (a), (b): axes top and height, inches from the top of the page (below three legend rows)
BOTTOM_ROW = (2.68, 1.515)   # (c-e)
LEGEND_ROWS_IN = (0.03, 0.21, 0.39)   # top of each legend row, inches from the top of the page
AB_RATIO = 1.6               # width of (a) : width of (b) (zero-cost strip, break and cost axis together)
CDE_WSPACE = 0.07            # (c-e) share the y axis; gap between panels as a fraction of the panel width
TRAIN_ORDER = ["S0", "S1", "S1d", "S2", "S2d", "S3", "S3f2d", "S3d", "S4a", "S4b"]
#: the name a reader sees for each arm (legend and direct labels); the codes stay internal (11 Nov 2026)
ARM_NAME = {"S0": "Stage 0", "S1": "Stage 1", "S1d": "Stage 1d", "S2": "Stage 2", "S2d": "Stage 2d", "S3": "Stage 3",
            "S3f2d": "Stage 3 (from Stage 2d)", "S3d": "Stage 3d", "S4a": "Stage 4a", "S4b": "Stage 4b"}
LEGEND_ROW1 = ["S0", "S1", "S1d", "S2", "S2d", "S3"]   # the other arms and the promotion star: row 2
#: pattern names as in the benchmark table (table_cur5_benchmark.tex), where they differ from cur5_results_schema
PATTERN_NAME = {**S.PATTERNS, "lawnmower_gradient": "Lawnmower, then gradient climb"}
#: the straight run from the start to the capture radius, ceil((r0 - 3 km) / 500 m) steps: the benchmark table's
#: "Direct transit, source position known"
DIRECT_LABEL = "Direct transit, source position known"
CURVE_POLICIES = ["S3", "S3d", "S4a", "S4b"]
CURVE_PATTERNS = ["lawnmower", "spiral"]
#: elapsed steps at which each policy's curve carries its marker, staggered so that no two markers coincide
MARK_STEPS = {"S3": (110, 410, 710), "S3d": (185, 485, 785), "S4a": (260, 560), "S4b": (335, 635)}
THRESHOLD_PCT = 79.0     # 79/100: the smallest count whose Wilson 95 % lower bound reaches 0.70
STAR = "*"
STAR_SEED_MS, STAR_IQM_MS = 4.2, 8.5
LEG_MS, LEG_LW = 1.3, 1.7    # legend markers (x cur5_common.MARKER_SIZE: "o" at 6 pt) and line width
#: label offsets (points) at the end of a bold training curve, in order of preference
LINE_END = [(3, 0, "left", "center"), (2, 4, "left", "bottom"), (2, -4, "left", "top"), (0, 5, "center", "bottom"),
            (0, -5, "center", "top"), (-2, 5, "right", "bottom"), (-2, -5, "right", "top"), (8, 0, "left", "center"),
            (4, 10, "left", "bottom"), (4, -10, "left", "top"), (0, 11, "center", "bottom"), (0, -11, "center", "top"),
            (-4, 11, "right", "bottom"), (-4, -11, "right", "top")]
#: further offsets for the full stage names (11 Nov 2026): a label that finds no clear place at the end of its curve
#: moves into clear space and is joined to the curve end by a thin line (LEADER_MIN_PT and longer)
FAR = [(r * ux, r * uy, ha, va) for r in (14, 20, 28, 36, 46)
       for ux, uy, ha, va in ((0.6, -0.8, "left", "top"), (0.0, -1.0, "center", "top"), (-0.6, -0.8, "right", "top"),
                              (0.6, 0.8, "left", "bottom"), (0.0, 1.0, "center", "bottom"), (-0.6, 0.8, "right", "bottom"),
                              (1.0, 0.0, "left", "center"))]
LEADER_MIN_PT = 9.0


def add_leaders(ax, items, texts) -> None:
    """A thin line from the labelled point to each direct label that sits LEADER_MIN_PT or more away from it."""
    for it, t in zip(items, texts):
        dx, dy = t.xyann
        if math.hypot(dx, dy) < LEADER_MIN_PT:
            continue
        ax.annotate("", (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", annotation_clip=False, zorder=8,
                    arrowprops={"arrowstyle": "-", "color": it["color"], "lw": 0.5, "shrinkA": 0.5, "shrinkB": 1.5})


def mega(x):
    return np.asarray(x, dtype=float) / 1e6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_args(ap)
    args = ap.parse_args()
    R = C.prepare(args, "fig_cur5_results.py")
    mock = S.is_mock(R)
    apply_style()
    lim = C.max_steps(R)

    W, H = TEXT_WIDTH_IN, H_IN
    fig = plt.figure(figsize=(W, H))

    def axes_at(x, top, w, h, **kw):
        return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H], **kw)

    Lm, Rm = 0.50, 0.08
    y1, h1 = TOP_ROW              # top row: axes top and height, inches from the top of the page
    y2, h2 = BOTTOM_ROW           # bottom row
    gab = 0.60                    # (a) right edge to (b) left edge: (b)'s y label and tick labels
    wa = AB_RATIO / (AB_RATIO + 1.0) * (W - Lm - Rm - gab)   # (a) width; (b) (strip, break, cost axis) the rest
    xb = Lm + wa + gab            # (b) strip left edge
    ws, gs = 0.25, 0.05           # (b) strip width, gap to the cost axis
    xbm = xb + ws + gs
    wbm = W - Rm - xbm
    cw = (W - Lm - Rm) / (3 + 2 * CDE_WSPACE)   # (c-e) panel width
    gc = CDE_WSPACE * cw                        # (c-e) gap between panels
    nums = {"figure": NAME, "script": "experiments/paper_c/figures/fig_cur5_results.py", "mock": mock,
            "source": R.get("source"), "seeds": R["seeds"]}

    # ---------------------------------------------------------------- (a) training curves
    ax = axes_at(Lm, y1, wa, h1)
    ax_a = ax
    ax.axhline(THRESHOLD_PCT, color=MUTED, lw=0.7, ls=(0, (1.0, 1.6)), zorder=1)
    x_max = 0.0
    nums["training"] = {}
    ends, star_pts, thin = [], [], []
    for arm in TRAIN_ORDER:
        if arm not in R["arms"] or not R["arms"][arm]["seeds"]:
            continue
        st = C.ARM_STYLE[arm]
        curves = C.arm_curves(R, arm)
        for c in curves:
            ax.plot(mega(c["steps"]), 100 * c["success"], color=st["color"], lw=0.45, alpha=st.get("thin_alpha", 0.40),
                    zorder=2)
            thin.append((mega(c["steps"]), 100 * c["success"]))
            x_max = max(x_max, float(mega(c["steps"][-1])))
        rec = {"seeds": {c["seed"]: {"start_M": float(mega(c["start"])), "end_M": float(mega(c["end"])),
                                     "promotion_M": None if c["promotion_step"] is None else float(mega(c["promotion_step"])),
                                     "success_at_promotion": c["promotion_success"]} for c in curves}}
        cur = C.arm_iqm_curve(R, arm)
        if cur is not None:
            ax.plot(mega(cur[0]), 100 * cur[1], color=st["color"], lw=1.35, zorder=4, solid_capstyle="round")
            rec["iqm_curve"] = {"steps_M": mega(cur[0]), "success_pct": 100 * cur[1]}
            ends.append((arm, mega(cur[0]), 100 * cur[1]))
        else:   # one seed: label the end of its curve
            c = max(curves, key=lambda c: c["steps"][-1])
            ends.append((arm, mega(c["steps"]), 100 * c["success"]))
        prom = [c for c in curves if c["promotion_step"] is not None]
        for c in prom:
            ax.plot(mega(c["promotion_step"]), 100 * c["promotion_success"], ls="none", marker=STAR, ms=STAR_SEED_MS,
                    mfc=st["color"], mec="white", mew=0.3, zorder=5)
            star_pts.append((float(mega(c["promotion_step"])), 100 * c["promotion_success"], STAR_SEED_MS))
        if S.ARMS[arm]["promotion"] and prom and len(prom) == len(curves):
            px = float(C.iqm([c["promotion_step"] for c in prom]))
            py = float(C.iqm([c["promotion_success"] for c in prom]))
            ax.plot(mega(px), 100 * py, ls="none", marker=STAR, ms=STAR_IQM_MS, mfc=st["color"], mec=INK, mew=0.6, zorder=6)
            star_pts.append((float(mega(px)), 100 * py, STAR_IQM_MS))
            rec["iqm_promotion"] = {"steps_M": float(mega(px)), "success_pct": 100 * py}
        nums["training"][arm] = rec
    ax.set_xlim(0, 10 * math.ceil(1.03 * x_max / 10))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Cumulative training steps, earlier stages included (millions)", labelpad=2)
    ax.set_ylabel("Episodes captured (%)", labelpad=2)
    ax.tick_params(length=2.5, pad=2)
    thr = ax.annotate("79/100", (1.0, THRESHOLD_PCT), xycoords=("axes fraction", "data"), xytext=(-2, -1.5),
                      textcoords="offset points", ha="right", va="top", color=MUTED, zorder=3)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    # obstacles for the labels: the bold curves, and the seed curves sampled four times more sparsely (a quarter weight)
    obst = np.vstack([C.line_points(ax, x, y) for _, x, y in ends] + [C.line_points(ax, x, y, 12.0) for x, y in thin])
    boxes = [C.marker_box(ax, x, y, ms) for x, y, ms in star_pts] + [thr.get_window_extent(rend).padded(1)]
    items = [{"x": float(x[-1]), "y": float(y[-1]), "text": ARM_NAME[arm], "color": C.label_color(C.ARM_STYLE[arm]["color"])}
             for arm, x, y in sorted(ends, key=lambda e: e[1][-1])]
    add_leaders(ax, items, C.place_labels(ax, items, obst, boxes, candidates=LINE_END + FAR))

    # ---------------------------------------------------------------- (b) benchmark success against cost
    axs = axes_at(xb, y1, ws, h1)
    axm = axes_at(xbm, y1, wbm, h1, sharey=axs)
    nums["benchmark_vs_cost"] = {"policies": {}, "patterns": {}}
    offsets = np.linspace(-0.42, 0.42, len(S.PATTERNS))
    for off, pid in zip(offsets, S.PATTERNS):
        if pid not in R["benchmark"]["patterns"]:
            continue
        p = C.pattern_success(R, pid, None)
        ps = C.PATTERN_STYLE[pid]
        axs.plot(off, 100 * p, ls="none", marker=ps["marker"], ms=C.msize(ps["marker"]), mfc="white",
                 mec=C.PATTERN_GREY, mew=0.8, zorder=4, clip_on=False)
        nums["benchmark_vs_cost"]["patterns"][pid] = {"success_pct": 100 * p, "cost_h": 0.0}
    axs.set_xlim(-0.75, 0.75)
    axs.set_xticks([0])
    axs.set_xticklabels(["0"])
    pts, costs = [], []
    for pol in S.POLICIES:
        if pol not in R["benchmark"]["policies"] or pol not in R["arms"]:
            continue
        st = C.ARM_STYLE[pol]
        sc, slo, shi = C.success_iqm(R, pol, "estimate", None)
        cc, clo, chi = C.cost_iqm(R, pol)
        costs += [clo, chi, cc]
        axm.errorbar(cc, 100 * sc, xerr=[[cc - clo], [chi - cc]], yerr=[[100 * (sc - slo)], [100 * (shi - sc)]],
                     fmt="none", ecolor=st["color"], elinewidth=0.75, capsize=0, zorder=3)
        ms = C.msize(st["marker"], 1.05)
        axm.plot(cc, 100 * sc, ls="none", marker=st["marker"], ms=ms, mfc=st["color"], mec="white", mew=0.5, zorder=5)
        pts.append((pol, cc, 100 * sc, ms, (clo, chi), (100 * slo, 100 * shi)))
        nums["benchmark_vs_cost"]["policies"][pol] = {"success_pct": [100 * sc, 100 * slo, 100 * shi],
                                                      "cost_h": [cc, clo, chi], "n_seeds": len(C.policy_seeds(R, pol))}
    axm.set_xscale("log")
    lo_c, hi_c = float(np.nanmin(costs)), float(np.nanmax(costs))   # an interval is NaN for a single seed
    axm.set_xlim(10 ** (math.floor(math.log10(lo_c / 1.4) * 2) / 2), 10 ** (math.ceil(math.log10(hi_c * 1.4) * 2) / 2))
    x0, x1 = axm.get_xlim()
    axm.xaxis.set_major_locator(FixedLocator([v for v in (1, 3, 10, 30, 100, 300, 1000, 3000) if x0 <= v <= x1]))
    axm.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axm.xaxis.set_minor_locator(NullLocator())
    axm.xaxis.set_minor_formatter(NullFormatter())
    axs.set_ylim(0, 104)
    axs.set_yticks([0, 25, 50, 75, 100])
    for a_ in (axs, axm):
        a_.tick_params(length=2.5, pad=2)
    axm.tick_params(axis="y", labelleft=False, length=0)
    axs.spines["right"].set_visible(False)
    axm.spines["left"].set_visible(False)
    d = 0.06  # in: axis-break marks on the bottom and top spines
    # inches from the lower left of the figure, through transFigure (not fig.dpi_scale_trans, which a cropped save of
    # the subfigure does not shift, so the marks would leave the panel; 5 Nov 2026)
    inches = Affine2D().scale(*(1.0 / fig.get_size_inches())) + fig.transFigure   # the page as drawn: whole pixels
    for a_, xf in ((axs, 1.0), (axm, 0.0)):
        p = a_.get_position()
        for yf in (0.0, 1.0):
            x0_, y0_ = (p.x0 + xf * p.width) * W, (p.y0 + yf * p.height) * H
            a_.plot([x0_ - d / 2, x0_ + d / 2], [y0_ - d, y0_ + d], transform=inches, color=INK, lw=0.7,
                    clip_on=False, zorder=7)
    axs.set_ylabel("Episodes captured, nine sites (%)", labelpad=2)
    axm.set_xlabel("Cumulative training cost (h)", labelpad=2)
    fig.canvas.draw()
    boxes = [C.marker_box(axm, x, y, ms) for _, x, y, ms, _, _ in pts]
    from matplotlib.transforms import Bbox
    for _, x, y, _, (xa, xb_), (ya, yb) in pts:   # the whiskers, as thin boxes
        for (u0, v0), (u1, v1) in (((xa, y), (xb_, y)), ((x, ya), (x, yb))):
            P = axm.transData.transform([(u0, v0), (u1, v1)])
            boxes.append(Bbox([[P[:, 0].min() - 2.0, P[:, 1].min() - 2.0], [P[:, 0].max() + 2.0, P[:, 1].max() + 2.0]]))
    items = [{"x": x, "y": y, "text": ARM_NAME[pol], "color": C.label_color(C.ARM_STYLE[pol]["color"])}
             for pol, x, y, *_ in sorted(pts, key=lambda q: q[1])]
    add_leaders(axm, items, C.place_labels(axm, items, None, boxes, candidates=C.AROUND + FAR))

    # ---------------------------------------------------------------- (c-e) time to capture
    t = np.arange(0, lim + 1)
    nums["time_to_capture"] = {}
    axes_c = []
    for i, regime in enumerate(S.REGIMES):
        ax = axes_at(Lm + i * (cw + gc), y2, cw, h2, **({"sharex": axes_c[0], "sharey": axes_c[0]} if axes_c else {}))
        axes_c.append(ax)
        rec = {"n_episodes": sum(R["benchmark"]["episodes"][s]["n"] for s in C.regime_sites(R, regime)), "policies": {},
               "patterns": {}}
        b = C.straight_arrival(R, regime)
        ax.plot(t, 100 * b, color=C.BOUND_STYLE["color"], ls=C.BOUND_STYLE["ls"], lw=C.BOUND_STYLE["lw"], zorder=2)
        rec["straight_run_pct"] = 100 * b
        for pid in CURVE_PATTERNS:
            if pid not in R["benchmark"]["patterns"]:
                continue
            a = C.pattern_arrival(R, pid, regime)
            ax.plot(t, 100 * a, color=C.PATTERN_GREY, ls=C.PATTERN_STYLE[pid]["ls"], lw=1.0, zorder=3)
            rec["patterns"][pid] = {"pct_captured_by_step": 100 * a, "median_time": C.pattern_median_time(R, pid, regime),
                                    "pct_captured_within_200": 100 * float(a[200])}
        for pol in CURVE_POLICIES:
            if pol not in R["benchmark"]["policies"]:
                continue
            st = C.ARM_STYLE[pol]
            a = C.policy_arrival_iqm(R, pol, "estimate", regime)
            ax.plot(t, 100 * a, color=st["color"], lw=1.25, zorder=4, marker=st["marker"], markevery=list(MARK_STEPS[pol]),
                    ms=C.msize(st["marker"], 0.85), mfc=st["color"], mec="white", mew=0.4)
            sites = C.regime_sites(R, regime)
            within = [C.captured_within(C.policy_cells(R, pol, sd, "estimate", sites), 200, lim)
                      for sd in C.policy_seeds(R, pol, "estimate")]
            rec["policies"][pol] = {"iqm_pct_captured_by_step": 100 * a,
                                    "median_time_per_seed": C.median_time_per_seed(R, pol, "estimate", regime),
                                    "pct_captured_within_200_per_seed": [100 * v for v in within],
                                    "pct_captured_within_200_iqm": 100 * float(C.iqm(within))}
        nums["time_to_capture"][regime] = rec
        ax.tick_params(length=2.5, pad=2)
        if i == 0:   # the axes are shared: limits, ticks and the y label are set once, on (c)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, 100)
            ax.set_xticks([0, 200, 400, 600, lim])
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_ylabel("Episodes captured (%)", labelpad=2)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xlabel("Elapsed steps (500 s each)", labelpad=2)   # under each panel: each is its own subfigure

    # ---------------------------------------------------------------- legends: arms (row 1), patterns (row 2)
    # legend symbols are drawn larger than in the panels (markers about 6 pt, lines 1.7 pt) so they read beside 8 pt text
    row1, row2 = [], []
    for arm in TRAIN_ORDER:
        if arm not in R["arms"] and arm not in R["benchmark"]["policies"]:
            continue
        st = C.ARM_STYLE[arm]
        (row1 if arm in LEGEND_ROW1 else row2).append(
            Line2D([], [], color=st["color"], lw=LEG_LW, marker=st["marker"] or "None",
                   ms=C.msize(st["marker"], LEG_MS) if st["marker"] else 0, mfc=st["color"], mec="white",
                   mew=0.5, solid_capstyle="butt", label=ARM_NAME[arm]))
    row2.append(Line2D([], [], ls="none", marker=STAR, ms=STAR_IQM_MS, mfc="white", mec=INK, mew=0.7, label="Promotion"))
    row3 = [Line2D([], [], color=C.PATTERN_GREY, ls=C.PATTERN_STYLE[p]["ls"] if p in CURVE_PATTERNS else "None", lw=1.25,
                   marker=C.PATTERN_STYLE[p]["marker"], ms=C.msize(C.PATTERN_STYLE[p]["marker"], LEG_MS), mfc="white",
                   mec=C.PATTERN_GREY, mew=0.9, label=PATTERN_NAME[p]) for p in S.PATTERNS if p in R["benchmark"]["patterns"]]
    row3.append(Line2D([], [], color=C.BOUND_STYLE["color"], ls=C.BOUND_STYLE["ls"], lw=1.15, label=DIRECT_LABEL))
    cx = 0.5
    legs = [fig.legend(handles=row, loc="upper center", ncol=len(row), frameon=False, bbox_to_anchor=(cx, 1 - top / H),
                       handlelength=2.4, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0)
            for row, top in zip((row1, row2, row3), LEGEND_ROWS_IN)]

    if mock:
        C.add_mock_watermark(fig, [ax_a, axm] + axes_c)
    save(fig, NAME, exts=("pdf", "png"))
    # one file per subfigure; the two legend rows serve every panel and are a strip without a letter
    save_panels(fig, [("legend", legs), ("a", [ax_a]), ("b", [axs, axm]), ("c", [axes_c[0]]),
                      ("d", [axes_c[1]]), ("e", [axes_c[2]])], NAME)
    C.write_numbers(nums, NAME, mock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
