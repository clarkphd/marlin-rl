"""The pilot (preliminary study) programme as a diagram (Paper C, supplementary material S11; 3 Nov 2026).

Only the output name and the stage codes shown changed. The codes are the preliminary study's display codes
(pcv4_macros.display_code: P1-P7, controls P5s, P7t, P7c), clear of the main curriculum's S0-S4b; the internal tags
(S1... C4lag) still key the data.

One box per stage, grouped in three bands by propagation setting (Spherical, Range-independent, Range-dependent), each
giving the stage's name and code, what changes from the stage before, the behaviour the stage is designed to train, and
its realised steps and gate result on seed 44. The control arms branch (dashed) from the stage they continue; the
Single-Stage Baseline sits beside the programme. Steps, gate results and hours come from
experiments/paper_c/output/pcv4_numbers.json (seed 44); the design text is the programme's stated intent, not a result.
Each of the four comparisons the paper tests (COMPARISONS) is marked by a labelled badge in the bottom-right corner of
every box it involves, with a key under the Single-Stage box; the forest plot of the comparisons reuses these colours.
Writes figures/generated/pcv4_pilot_programme.{pdf,png}.

Abbreviations spelled out: "signal-to-noise ratio" (was SNR) and "parabolic equation" (was PE) in the box text; the
body is wrapped without breaking at hyphens, so "signal-to-noise" stays whole, and every box keeps its number of
lines (and so its size). PPO stays (a name, defined in the supplementary text), as do "vs" and "M" (million). Run
from the repository root: python experiments/paper_c/figures/fig_pcv4_pilot_programme.py
"""
from __future__ import annotations

import json
import textwrap

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import style  # noqa: F401
from style import COLORS, DIRECT_COLOR, INK, MUTED, PAPER_C, TEXT_WIDTH_IN, apply_style, save
from pcv4_macros import display_code  # noqa: E402  (the codes shown: P1-P7, P5s, P7t, P7c)

SEED = 44
SET_COLOR = {"sph": "#6C757D", "ri": COLORS["success"], "rd": "#2F4F4F"}
SET_NAME = {"sph": "Spherical", "ri": "Range-independent", "rd": "Range-dependent"}

#: (code, name, setting, what changes, target behaviour)
STAGES = {
    "S1": ("Spherical-Fixed", "sph", "idealised ocean, 100 Hz; fixed source and start", "follow the rising signal-to-noise ratio to one source"),
    "S2": ("Spherical Random-Start", "sph", "platform start randomised", "reach the source from any start"),
    "S3": ("Spherical Baseline", "sph", "source position randomised", "search until a detection, then approach the source"),
    "C1": ("Single-Site Flat", "ri", "ATL3; parabolic equation at 15 Hz, one field per episode, flat seabed; true profile observed",
           "search under modal propagation at a real site"),
    "C2": ("Multi-Site Flat", "ri", "one of four sites (two deep, two shelf) per episode", "search that transfers across sites"),
    "C3": ("Multi-Site Bathymetric", "rd", "parabolic equation solved every step over the real seabed",
           "search over real bathymetry, including the shelf"),
    "C4lag": ("Delayed-Estimate", "rd", "observed profile 1 to 90 days old", "search with an outdated profile"),
}
CONTROLS = {
    "C2single": ("Single-Site Control", "ri", "C1", "P4 continued at ATL3 alone for P5's steps; isolates site variety"),
    "C4true": ("True-Profile Control", "rd", "C3", "P6 continued, true profile observed; isolates training under latency"),
    "C4clim": ("Climatological Control", "rd", "C3", "P6 continued, site median observed; isolates use of the estimate"),
}
WRAP = 36
LINE = 0.14   # in, one 8 pt line
HEAD = 0.27   # in, title strip
FOOT = 0.20   # in, footer line

#: The four comparisons the paper tests: label -> (colour, key text). Okabe-Ito colours, which stay distinct under the
#: common colour-vision deficiencies; the label inside each badge carries the meaning without colour.
COMPARISONS = {
    "Cost": ("#0072B2", "curriculum vs Single-Stage at equal clock"),
    "Sites": ("#E69F00", "four sites vs one"),
    "Profile": ("#CC79A7", "profile observed in training"),
    "Fidelity": ("#009E73", "spherical vs flat vs bathymetric"),
}
#: The boxes each comparison involves ("direct" is the Single-Stage Baseline); badges run in COMPARISONS order.
IN_COMPARISON = {"S3": ("Fidelity",), "C2": ("Sites", "Fidelity"), "C2single": ("Sites",),
                 "C4lag": ("Cost", "Profile", "Fidelity"), "C4true": ("Profile",), "C4clim": ("Profile",),
                 "direct": ("Cost",)}
BADGE_H = 0.15      # in, badge height
BADGE_PAD = 0.045   # in, each side of the label
BADGE_GAP = 0.04    # in, between badges in a row
BADGE_Y = 0.19      # in, badge bottom above the box bottom: the row above the footer line
CAP = 0.66 * 8 / 72  # in, cap height of the 8 pt label, to centre it optically in the badge


def stage_facts() -> tuple[dict, dict]:
    num = json.loads((PAPER_C / "output" / "pcv4_numbers.json").read_text())
    st = {s["tag"]: s for s in num["stages"] if s["seed"] == SEED}
    return st, num["direct"][str(SEED)]


def footer(s: dict) -> str:
    steps = s["timesteps_used"] / 1e6
    gate = f"gate {100 * s['gate_final_success']:.0f} %" + (", passed" if s["promoted"] else ", budgeted")
    return (f"{steps:.1f}M" if steps < 10 else f"{steps:.0f}M") + f" steps · {gate}"


def body_lines(change, target):
    lines = []
    if change:
        lines += textwrap.wrap("Change: " + change, WRAP, break_on_hyphens=False)
    if target:
        lines += textwrap.wrap(("Target: " if change else "") + target, WRAP, break_on_hyphens=False)
    return lines


def needed_h(change, target, foot=True):
    return HEAD + 0.10 + len(body_lines(change, target)) * LINE + (FOOT if foot else 0) + 0.06


def box(ax, x, y, w, h, title, code, change, target, foot, color, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", lw=0.9 if dashed else 1.0,
                                ls="--" if dashed else "-", ec=color, fc="white", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - HEAD), w, HEAD, boxstyle="round,pad=0.0,rounding_size=0.06", lw=0,
                                fc=color, alpha=0.10 if dashed else 0.18, zorder=2))
    ax.text(x + 0.07, y + h - HEAD / 2, f"{title}  ({display_code(code)})", ha="left", va="center", fontsize=8, fontweight="bold", color=INK, zorder=3)
    ty = y + h - HEAD - 0.07
    for ln in body_lines(change, target):
        ax.text(x + 0.07, ty, ln, ha="left", va="top", fontsize=8, color=INK, zorder=3)
        ty -= LINE
    if foot:
        ax.text(x + 0.07, y + 0.05, foot, ha="left", va="bottom", fontsize=8, color=MUTED, zorder=3)


def _luminance(color) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def label_color(fill) -> str:
    """White or ink, whichever has the higher WCAG contrast against the badge fill."""
    lf = _luminance(fill)
    return "white" if 1.05 / (lf + 0.05) > (lf + 0.05) / (_luminance(INK) + 0.05) else INK


def text_w(ax, s, **kw) -> float:
    """Width of an 8 pt text in inches (the axes maps one data unit to one inch)."""
    t = ax.text(0, 0, s, fontsize=8, **kw)
    w = t.get_window_extent(ax.figure.canvas.get_renderer()).width / ax.figure.dpi
    t.remove()
    return w


def badge_w(ax, label) -> float:
    return text_w(ax, label, fontweight="bold") + 2 * BADGE_PAD


def badge(ax, x, y, label, w=None) -> float:
    """One comparison badge with its lower-left corner at (x, y), fitted to its label unless w is given; returns its width."""
    color = COMPARISONS[label][0]
    w = w or badge_w(ax, label)
    ax.add_patch(FancyBboxPatch((x, y), w, BADGE_H, boxstyle=f"round,pad=0.0,rounding_size={BADGE_H / 2}", lw=0, fc=color,
                                zorder=4))
    ax.text(x + w / 2, y + (BADGE_H - CAP) / 2, label, ha="center", va="baseline", fontsize=8, fontweight="bold",
            color=label_color(color), zorder=5)
    return w


def badge_row(ax, x_right, y, labels) -> None:
    """The badges for labels in a row, right-aligned at x_right, bottoms at y."""
    x = x_right - sum(badge_w(ax, lb) for lb in labels) - BADGE_GAP * (len(labels) - 1)
    for lb in labels:
        x += badge(ax, x, y, lb) + BADGE_GAP


def elbow(ax, pts, color=INK, dashed=False):
    """A polyline through pts with an arrowhead on its last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=0.9 if not dashed else 0.8, ls="--" if dashed else "-",
            zorder=1, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9, lw=0, color=color, zorder=1,
                                 shrinkA=0, shrinkB=0))


def main() -> None:
    apply_style()
    st, direct = stage_facts()
    W = TEXT_WIDTH_IN
    bx = [0.40, 2.68, 4.96]
    bw = 2.13
    gap = 0.30
    h_ctrl = needed_h(None, CONTROLS["C4true"][3])
    row_h = {
        "sph": max(needed_h(STAGES[c][2], STAGES[c][3]) for c in ("S1", "S2", "S3")),
        "ri": max([needed_h(STAGES[c][2], STAGES[c][3]) for c in ("C1", "C2")] + [needed_h(None, CONTROLS["C2single"][3])]),
        "rd": max([needed_h(STAGES[c][2], STAGES[c][3]) for c in ("C3", "C4lag")] + [2 * h_ctrl + 0.08]),
    }
    hb = 0.66
    y_key = 0.05                              # bottom row of the badge key
    key_pitch = BADGE_H + 0.04                # its two rows
    yb0 = y_key + key_pitch + BADGE_H + 0.09  # the Single-Stage Baseline box, above the key
    H = yb0 + hb + gap + row_h["rd"] + gap + row_h["ri"] + gap + row_h["sph"] + 0.10
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_xticks([])  # no hidden tick labels for save()'s page check to report
    ax.set_yticks([])
    y_rd = yb0 + hb + gap
    y_ri = y_rd + row_h["rd"] + gap
    y_sph = y_ri + row_h["ri"] + gap
    rows = {"sph": y_sph, "ri": y_ri, "rd": y_rd}
    for kind, y in rows.items():
        ax.add_patch(FancyBboxPatch((0.02, y - 0.07), W - 0.04, row_h[kind] + 0.14, boxstyle="round,pad=0.0,rounding_size=0.05",
                                    lw=0, fc=SET_COLOR[kind], alpha=0.07, zorder=0))
        ax.text(0.17, y + row_h[kind] / 2, SET_NAME[kind], rotation=90, ha="center", va="center", fontsize=8,
                fontweight="bold", color=SET_COLOR[kind])

    pos = {"S1": (bx[0], "sph"), "S2": (bx[1], "sph"), "S3": (bx[2], "sph"), "C1": (bx[0], "ri"), "C2": (bx[1], "ri"),
           "C3": (bx[0], "rd"), "C4lag": (bx[1], "rd")}
    geo = {}
    for code, (name, kind, change, target) in STAGES.items():
        x, r = pos[code]
        y, h = rows[r], row_h[r]
        box(ax, x, y, bw, h, name, code, change, target, footer(st[code]), SET_COLOR[kind])
        geo[code] = (x, y, bw, h)
    name, kind, parent, what = CONTROLS["C2single"]
    y, h = rows["ri"], row_h["ri"]
    box(ax, bx[2], y, bw, h, name, "C2single", None, what, footer(st["C2single"]), SET_COLOR[kind], dashed=True)
    geo["C2single"] = (bx[2], y, bw, h)
    for i, code in enumerate(("C4true", "C4clim")):
        name, kind, parent, what = CONTROLS[code]
        y = rows["rd"] + row_h["rd"] - h_ctrl - i * (h_ctrl + 0.08)
        box(ax, bx[2], y, bw, h_ctrl, name, code, None, what, footer(st[code]), SET_COLOR[kind], dashed=True)
        geo[code] = (bx[2], y, bw, h_ctrl)

    def mid_r(c):
        x, y, w, h = geo[c]
        return (x + w, y + h / 2)

    def mid_l(c):
        x, y, w, h = geo[c]
        return (x, y + h / 2)

    # curriculum flow
    for a, b in (("S1", "S2"), ("S2", "S3"), ("C1", "C2"), ("C3", "C4lag")):
        elbow(ax, [mid_r(a), mid_l(b)])
    x, y, w, h = geo["S3"]
    x1, y1, w1, h1 = geo["C1"]
    ym = y - gap / 2
    elbow(ax, [(x + w / 2, y), (x + w / 2, ym), (x1 + w1 / 2, ym), (x1 + w1 / 2, y1 + h1)])
    x, y, w, h = geo["C2"]
    x3, y3, w3, h3 = geo["C3"]
    ym = y - gap / 2
    elbow(ax, [(x + w / 2, y), (x + w / 2, ym), (x3 + w3 / 2, ym), (x3 + w3 / 2, y3 + h3)])
    # branches to the controls (dashed), routed below the row
    x1, y1, w1, h1 = geo["C1"]
    xs, ys, ws, hs = geo["C2single"]
    yb = y1 - 0.035
    elbow(ax, [(x1 + 0.25 * w1, y1), (x1 + 0.25 * w1, yb), (xs + 0.5 * ws, yb), (xs + 0.5 * ws, ys)], color=MUTED, dashed=True)
    x3, y3, w3, h3 = geo["C3"]
    xc, yc, wc, hc = geo["C4clim"]
    xt, yt, wt, ht = geo["C4true"]
    yb = y3 - 0.035
    xg = 0.5 * (bx[1] + bw + bx[2])  # the gap between the C4lag column and the control column
    ax.plot([x3 + 0.25 * w3, x3 + 0.25 * w3, xg, xg], [y3, yb, yb, yt + ht / 2], color=MUTED, lw=0.8, ls="--", zorder=1)
    for (xx, yy, ww, hh) in (geo["C4true"], geo["C4clim"]):
        ax.plot([xg, xx - 0.01], [yy + hh / 2, yy + hh / 2], color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.add_patch(FancyArrowPatch((xx - 0.06, yy + hh / 2), (xx, yy + hh / 2), arrowstyle="-|>", mutation_scale=8, lw=0,
                                     color=MUTED, zorder=1, shrinkA=0, shrinkB=0))

    # the Single-Stage Baseline beside the programme
    ax.add_patch(FancyBboxPatch((bx[0], yb0), bx[2] + bw - bx[0], hb, boxstyle="round,pad=0.0,rounding_size=0.06", lw=1.0,
                                ec=DIRECT_COLOR, fc="white", zorder=2))
    ax.text(bx[0] + 0.07, yb0 + hb - 0.13, "Single-Stage Baseline", ha="left", va="center", fontsize=8, fontweight="bold", color=INK)
    ax.text(bx[0] + 0.07, yb0 + hb - 0.26,
            "PPO from scratch in the Delayed-Estimate environment, with the same observation, hyperparameters and gate;",
            ha="left", va="top", fontsize=8, color=INK)
    ax.text(bx[0] + 0.07, yb0 + hb - 0.26 - LINE, "compared with the curriculum at equal wall-clock time.",
            ha="left", va="top", fontsize=8, color=INK)
    ax.text(bx[2] + bw - 0.07, yb0 + 0.05,
            f"{direct['timesteps_used'] / 1e6:.0f}M steps · {direct['elapsed_h']:.1f} h · gate {100 * direct['gate_final_success']:.0f} %, budgeted",
            ha="right", va="bottom", fontsize=8, color=MUTED)
    geo["direct"] = (bx[0], yb0, bx[2] + bw - bx[0], hb)

    # the comparisons the paper tests: badges in the bottom-right corner of each box involved, above the footer line
    for code, labels in IN_COMPARISON.items():
        x, y, w, h = geo[code]
        badge_row(ax, x + w - 0.07, y + BADGE_Y, labels)
    # and their key under the Single-Stage box, two entries a row, with one badge width so the descriptions align
    gap_t = 0.06  # badge to its text
    labels = list(COMPARISONS)
    wk = max(badge_w(ax, lb) for lb in labels)
    w0 = wk + gap_t + max(text_w(ax, COMPARISONS[lb][1]) for lb in labels[::2])
    for i, lb in enumerate(labels):
        r, c = divmod(i, 2)
        x = bx[0] + c * (w0 + 0.30)
        y = y_key + (1 - r) * key_pitch
        badge(ax, x, y, lb, w=wk)
        ax.text(x + wk + gap_t, y + (BADGE_H - CAP) / 2, COMPARISONS[lb][1], ha="left", va="baseline", fontsize=8, color=INK)
    save(fig, "pcv4_pilot_programme", exts=("pdf", "png"))


if __name__ == "__main__":
    main()
