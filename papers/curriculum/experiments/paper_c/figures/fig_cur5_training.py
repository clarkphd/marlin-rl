#!/usr/bin/env python3
"""Fig. ``fig:training``: the training record of the cur5 curriculum, one panel per research question (9 Nov 2026).

Four panels, each its own subfigure (style.save_panels), under one legend strip:

* ``a``  the single-site stage at ATL3 on total training steps: Stage 0 then Stage 1 as one line per seed (Stage 0 is
       evaluated in its own environment, which the caption says), against Stage 1d from random initialisation;
* ``b``  the nine-site range-independent stage on its own steps: Stage 2 (from Stage 1) against Stage 2d (from scratch);
* ``c``  the nine-site range-dependent stage: Stage 3 (from Stage 2), Stage 3f2d (from Stage 2d), Stage 3d (from scratch);
* ``d``  the stages that observe the forecast-error estimate: Stage 4b (from Stage 2) and Stage 4a (from Stage 3).

Every point is one periodic evaluation of 100 episodes in the stage's own environment (figures/cur5_live.py, the
snapshot of the tracker export); where two evaluations share a step (a restart, or the final evaluation at the end of a
stage) the line shows their mean. Thin lines are seeds. The bold line is the interquartile mean over the five seeds,
drawn only at steps every seed has reached; in panel b it is taken of each seed's five-evaluation centred moving average.
Stars mark the evaluation at which a seed met the promotion rule. Unfinished arms are interim: the x-axis of panels c
and d grows with the runs.

Writes figures/generated/cur5_training.{pdf,png}, the panels cur5_training_{legend,a,b,c,d}.{pdf,png}, and the
subfigure block <paper>/figbody_cur5_training.tex with each panel at its natural width.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import INK, MUTED, TEXT_WIDTH_IN, apply_style, save  # noqa: E402
from cur5_common import ARM_STYLE, msize  # noqa: E402
import cur5_live as L  # noqa: E402

PAPER = paths.PAPER
STAR = "#E69F00"  # the promotion star of the programme diagram (fig_pcv4_programme.py)
NICE = (5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 250)
LABEL = {"S0": "Stage 0", "S1": "Stage 1", "S1d": "Stage 1d (random initialisation)", "S2": "Stage 2",
         "S2d": "Stage 2d (random initialisation)", "S3": "Stage 3", "S3f2d": "Stage 3 (from Stage 2d)",
         "S3d": "Stage 3d (random initialisation)", "S4b": "Stage 4b", "S4a": "Stage 4a"}
SHORT = {k: v.split(" (")[0] for k, v in LABEL.items()}
THIN = dict(lw=0.7, alpha=0.55, solid_capstyle="round")
BOLD = dict(lw=1.8, solid_capstyle="round")


def collapse(curve, col=0):
    """Evaluations as (steps, success) arrays, those at the same step averaged."""
    out: dict[float, list[float]] = {}
    for p in curve:
        out.setdefault(p[col], []).append(p[2])
    x = np.array(sorted(out))
    return x, np.array([np.mean(out[v]) for v in x])


def nice_ceiling(x: float, cap: float) -> float:
    return float(min(next((n for n in NICE if n >= x), NICE[-1]), cap))


def iqm_line(per_seed, smooth: int = 1):
    """Interquartile mean over seeds at the steps every seed has an evaluation at."""
    if len(per_seed) < len(L.SEEDS):
        return np.array([]), np.array([])
    common = sorted(set.intersection(*[set(x.tolist()) for x, _ in per_seed]))
    if not common:
        return np.array([]), np.array([])
    rows = []
    for x, y in per_seed:
        if smooth > 1:
            k = np.ones(smooth)
            y = np.convolve(y, k, mode="same") / np.convolve(np.ones_like(y), k, mode="same")
        lut = dict(zip(x.tolist(), y.tolist()))
        rows.append([lut[c] for c in common])
    return np.array(common), np.array([L.iqm(col) for col in np.array(rows).T])


def frame(ax, xmax, xlabel):
    ax.axhline(L.THRESHOLD_PCT, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Episodes captured (%)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw_arm(ax, curves, arm, col=0, smooth=1, dots=False, bold=True, runs=None):
    """One arm: a thin line per seed (with the arm's marker at each evaluation when ``dots``) and the bold line."""
    st = ARM_STYLE[arm]
    per_seed = []
    pts = {"marker": st["marker"], "ms": msize(st["marker"], 0.6), "mew": 0} if dots else {}
    # with fewer than five seeds no bold line is drawn, so the seed lines carry the panel at full weight
    thin = THIN if all(curves.get((arm, s)) for s in L.SEEDS) else dict(lw=1.2, alpha=1.0, solid_capstyle="round")
    for s in L.SEEDS:
        c = curves.get((arm, s))
        if not c:
            continue
        x, y = collapse(c, col)
        per_seed.append((x, y))
        ax.plot(x, y, color=st["color"], zorder=2, **thin, **pts)
    for (x, y), s in zip(per_seed, [s for s in L.SEEDS if curves.get((arm, s))]):
        # the evaluation at which the seed reached the promotion threshold (training continues to the plateau)
        at = (runs or {}).get((arm, s), {}).get("promoted_at_m")
        if at is not None and len(x):
            i = int(np.argmin(np.abs(x - at)))
            ax.plot(x[i], y[i], marker="*", ms=7.5, mfc=STAR, mec=INK, mew=0.5, zorder=5, clip_on=False)
    if bold:
        x, y = iqm_line(per_seed, smooth)
        if len(x):
            every = max(1, len(x) // 9)
            ax.plot(x, y, color=st["color"], zorder=3, marker=st["marker"], ms=msize(st["marker"], 0.9), mec="white",
                    mew=0.5, markevery=(every // 2, every), **BOLD)
    return per_seed


def direct_label(ax, arm, per_seed, xmax):
    """Name the arm at the end of its lines: to the right where there is room, otherwise above the last evaluations."""
    if not per_seed:
        return
    x_end = max(x[-1] for x, _ in per_seed)
    tail = [y[x >= x_end - 0.12 * xmax] for x, y in per_seed]
    if x_end < 0.55 * xmax:
        ax.text(x_end + 0.025 * xmax, float(np.mean([y[-1] for _, y in per_seed])), SHORT[arm], ha="left", va="center",
                color=INK, fontsize=8, zorder=6)
    else:
        ax.text(x_end, float(max(t.max() for t in tail if len(t))) + 4.0, SHORT[arm], ha="right", va="bottom", color=INK,
                fontsize=8, zorder=6, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=PAPER)
    a = ap.parse_args()
    apply_style()
    D = L.load()
    curves, runs = D["curves"], D["runs"]

    W = TEXT_WIDTH_IN
    AW, AH = 2.86, 1.50                    # axes size
    X0 = (0.50, 4.12)                      # left edges of the two columns
    Y0 = (0.40 + AH + 0.66, 0.40)          # bottom edges of the two rows (top row first)
    LEG_H = 0.50
    H = Y0[0] + AH + 0.10 + LEG_H
    fig = plt.figure(figsize=(W, H))

    def axes(col, row):
        return fig.add_axes([X0[col] / W, Y0[row] / H, AW / W, AH / H])

    # ---- a: ATL3, total training steps --------------------------------------------------------------------------
    axa = axes(0, 0)
    ends = []
    for s in L.SEEDS:
        x0, y0 = collapse(curves[("S0", s)])
        x1, y1 = collapse(curves[("S1", s)], col=1)
        xd, yd = collapse(curves[("S1d", s)])
        axa.plot(x0, y0, color=ARM_STYLE["S0"]["color"], zorder=2, lw=0.9, solid_capstyle="round")
        # Stage 1 continues the Stage 0 run of the same seed: one unbroken line, the colour changing at the hand-over
        axa.plot(np.concatenate([x0[-1:], x1]), np.concatenate([y0[-1:], y1]), color=ARM_STYLE["S1"]["color"], zorder=3,
                 lw=1.0, solid_capstyle="round")
        axa.plot(xd, yd, color=ARM_STYLE["S1d"]["color"], zorder=3, lw=1.0, ls=(0, (4, 1.2)))
        for arm, x, y in (("S0", x0, y0), ("S1", x1, y1), ("S1d", xd, yd)):
            if runs[(arm, s)]["stop_reason"] == "gate":
                axa.plot(x[-1], y[-1], marker="*", ms=7.5 if arm != "S0" else 5.5, mfc=STAR, mec=INK, mew=0.5, zorder=5,
                         clip_on=False)
        ends += [x1[-1], xd[-1]]
    frame(axa, nice_ceiling(max(ends) + 0.5, 250), "Total training steps (millions)")

    # ---- b: nine sites, range-independent -----------------------------------------------------------------------
    axb = axes(1, 0)
    cap_b = max(runs[(arm, s)]["cap_m"] for arm in ("S2", "S2d") for s in L.SEEDS)
    for arm in ("S2", "S2d"):
        direct_label(axb, arm, draw_arm(axb, curves, arm, smooth=5, runs=runs), cap_b)
    frame(axb, cap_b, "Steps in the stage (millions)")
    axb.set_xticks(np.arange(0, cap_b + 1, 50))

    # ---- c: nine sites, range-dependent -------------------------------------------------------------------------
    axc = axes(0, 1)
    reach = []
    arms_c = [arm for arm in ("S3", "S3f2d", "S3d") if any((arm, s) in curves for s in L.SEEDS)]
    drawn = {arm: draw_arm(axc, curves, arm, dots=True, runs=runs) for arm in arms_c}
    reach = [x[-1] for ps in drawn.values() for x, _ in ps]
    cap_c = max(runs[("S3", s)]["cap_m"] for s in L.SEEDS)
    xmax_c = nice_ceiling(max(reach, default=1) * 1.05, cap_c)
    for arm, ps in drawn.items():
        direct_label(axc, arm, ps, xmax_c)
    frame(axc, xmax_c, "Steps in the stage (millions)")

    # ---- d: the forecast-error estimate observed ----------------------------------------------------------------
    axd = axes(1, 1)
    reach = []
    arms_d = [arm for arm in ("S4b", "S4a") if any((arm, s) in curves for s in L.SEEDS)]
    drawn = {arm: draw_arm(axd, curves, arm, dots=True, runs=runs) for arm in arms_d}
    reach = [x[-1] for ps in drawn.values() for x, _ in ps]
    cap_d = max(runs[("S4b", s)]["cap_m"] for s in L.SEEDS)
    xmax_d = nice_ceiling(max(reach, default=1) * 1.05, cap_d)
    for arm, ps in drawn.items():
        direct_label(axd, arm, ps, xmax_d)
    frame(axd, xmax_d, "Steps in the stage (millions)")

    # ---- legend strip --------------------------------------------------------------------------------------------
    def arm_handle(arm):
        st = ARM_STYLE[arm]
        if arm in ("S0", "S1", "S1d"):
            return Line2D([], [], color=st["color"], lw=1.2, ls=(0, (4, 1.2)) if arm == "S1d" else "-", label=LABEL[arm])
        return Line2D([], [], color=st["color"], lw=1.8, marker=st["marker"], ms=msize(st["marker"], 0.9), mec="white",
                      mew=0.5, label=LABEL[arm])

    # a panel whose runs have not produced an evaluation says so, instead of showing empty axes
    for ax_, arms_ in ((axc, arms_c), (axd, arms_d)):
        if not arms_:
            ax_.text(0.5, 0.42, "pending", transform=ax_.transAxes, ha="center", va="center", color=style.MUTED,
                     fontsize=9, style="italic")
    handles = [arm_handle(arm) for arm in ["S0", "S1", "S1d", "S2", "S2d"] + arms_c + arms_d]
    handles += [Line2D([], [], ls="none", marker="*", ms=7.5, mfc=STAR, mec=INK, mew=0.5, label="Promotion"),
                Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1, 2)), label="Promotion threshold")]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.02 / H), ncol=5, frameon=False,
                     handlelength=1.6, columnspacing=0.9, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0)

    save(fig, "cur5_training", exts=("pdf", "png"))
    sizes = style.save_panels(fig, [("legend", [leg]), ("a", [axa]), ("b", [axb]), ("c", [axc]), ("d", [axd])],
                              "cur5_training")

    # ---- the subfigure block, each panel at its natural width ---------------------------------------------------
    # short sub-captions: the legend names the runs, the sub-caption names the comparison
    cap = {
        "a": "Stage~0 to Stage~1 comparison (ATL3).",
        "b": "Stage~2 comparison (nine sites, range-independent).",
        "c": "Stage~3 comparison (nine sites, range-dependent).",
        "d": "Stage~4 comparison (forecast-error estimate observed).",
    }
    for k, arms_ in (("c", arms_c), ("d", arms_d)):
        if len(arms_) == 1:
            cap[k] = cap[k].replace(f"Stage~{'3' if k == 'c' else '4'} comparison", SHORT[arms_[0]].replace(" ", "~"))
    body = ["% Generated by experiments/paper_c/figures/fig_cur5_training.py; do not edit by hand.",
            "\\includegraphics{figures/generated/cur5_training_legend.pdf}", "", "\\smallskip"]
    for row in (("a", "b"), ("c", "d")):
        for i, k in enumerate(row):
            body += [f"\\begin{{subfigure}}[t]{{{sizes[k][0]:.2f}in}}\\centering",
                     f"  \\includegraphics{{figures/generated/cur5_training_{k}.pdf}}",
                     f"  \\caption{{{cap[k]}}}\\label{{fig:training_{k}}}",
                     "\\end{subfigure}" + ("\\hfill" if i == 0 else "%")]
        if row[0] == "a":
            body += ["", "\\smallskip"]
    (a.paper / "figbody_cur5_training.tex").write_text("\n".join(body) + "\n")
    print("wrote", a.paper / "figbody_cur5_training.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
