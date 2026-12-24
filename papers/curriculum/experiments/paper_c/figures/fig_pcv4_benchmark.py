"""Benchmark results of the PCv4 programme, seed 44 (Paper C, main text; 3 Nov 2026).

(a) Benchmark success pooled over the nine sites (Wilson 95 % intervals) for the curriculum S1 ... C4lag in order, with
    the deep, shelf and shallow rates as thin coloured lines; the control arms (C2single, C4true, C4clim) and the
    Single-Stage Baseline's 18M-step checkpoint (D18M, the one at the curriculum's wall clock) as hollow markers beside
    the stage they are compared with, off the main line.
(b) Forest plot of the paired contrasts on identical episodes, grouped by the question each answers (Cost, Sites,
    Profile, Fidelity): the difference over the nine sites (n = 900) with its Newcombe 95 % interval, and the
    difference at the four training sites (n = 400) and the five held-out sites (n = 500) as smaller offset markers;
    exact two-sided McNemar p for each of the three at the right.

Reads experiments/paper_c/output/pcv4_numbers.json (written by pcv4_numbers.py) and plots it as stored; nothing is
recomputed. Writes <manuscript>/figures/generated/pcv4_benchmark.{pdf,png} and pcv4_benchmark_numbers.json, which
lists every plotted value copied from pcv4_numbers.json. fig_pcv4_stages.py draws the per-site heatmap and is
unchanged. Subfigures: the "(a)" and "(b)" labels are gone, the inch positions of (b) go through transFigure (a
cropped save does not shift fig.dpi_scale_trans), and style.save_panels writes pcv4_benchmark_{a,b}.{pdf,png}, (a)
with its two legend rows and (b) with its legend, row labels, question badges, p values and column heads.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D, blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I
from style import CLASS_COLORS, CLASS_LABEL, DIRECT_COLOR, INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels

sys.path.insert(0, str(PAPER_C))
import pcv4_numbers as pn  # noqa: E402  (CURRICULUM, CONTROLS, REGIMES)
from pcv4_macros import STAGE_NAME, display_code, stage_label  # noqa: E402  (plain-language stage names, 3 Nov 2026; codes P1-P7, 4 Nov)

# ── the one place to change the question colours ───────────────────────────────────────────────────────────────────
#: Badge colour of each question heading in (b). PLACEHOLDER (Paul Tol's muted indigo, green, olive, wine; adjacent
#: pairs checked at OKLab dE >= 9 under protan, deutan and tritan simulation) until the stage diagram's hex values are
#: sent. The badge text switches between white and ink by contrast, so any colour can go here.
QUESTION_COLORS = {"Cost": "#0072B2", "Sites": "#E69F00", "Profile": "#CC79A7", "Fidelity": "#009E73"}  # as the stage diagram's badges

NAME = "pcv4_benchmark"
SEED = 44
NUMBERS = PAPER_C / "output" / "pcv4_numbers.json"

#: Panel (b): (question, what it asks, [(A, B), ...]); each row is A - B on identical episodes.
QUESTIONS = [
    ("Cost", "the curriculum against the Single-Stage Baseline at equal wall clock ({clock} h)", [("C4lag", "D18M")]),
    ("Sites", "training on four sites against ATL3 alone", [("C2", "C2single"), ("C4lag", "C2single")]),
    ("Profile", "the profile observed in training: delayed estimate, true profile or climatology",
     [("C4lag", "C4true"), ("C4lag", "C4clim"), ("C4clim", "C4true")]),
    ("Fidelity", "each step up in propagation fidelity: spherical, flat seabed, real seabed",
     [("C2", "S3"), ("C4lag", "S3"), ("C4lag", "C2"), ("C3", "C2")]),
]
#: Plain names for the row labels; the Single-Stage checkpoint is named as the baseline it is.
ROW_NAME = {**STAGE_NAME, "D18M": "Single-Stage Baseline (18M)"}
#: Panel (a): the arms off the main line, the stage each sits beside, its x offset, marker and colour.
OFF_LINE = [("C2single", "C2", 0.27, "s", INK), ("C4true", "C4lag", 0.24, "^", INK), ("C4clim", "C4lag", 0.48, "D", INK),
            ("D18M", "C4lag", 0.72, "v", DIRECT_COLOR)]
OFF_LABEL = {t: stage_label(t) for t in ("C2single", "C4true", "C4clim")} | {"D18M": "Single-Stage Baseline, 18M (D18M)"}
MODE_BANDS = [("Spherical", -0.5, 2.5), ("Range-independent (flat seabed)", 2.5, 4.5), ("Range-dependent (real seabed)", 4.5, 6.98)]

#: Panel (b) site groups: pooled prominently on the row, training above and held-out below as smaller markers.
SUB = {"all": dict(dy=0.0, marker="o", ms=5.0, mfc=INK, mec="white", mew=0.6, color=INK, lw=1.7, z=5),
       "training": dict(dy=-0.28, marker="s", ms=3.3, mfc="#5A5A5A", mec="#5A5A5A", mew=0.6, color="#5A5A5A", lw=0.9, z=4),
       "heldout": dict(dy=0.28, marker="D", ms=3.3, mfc="white", mec="#5A5A5A", mew=0.8, color="#5A5A5A", lw=0.9, z=4)}
SUB_LABEL = {"all": "All nine sites (n = {n})", "training": "Four training sites (n = {n})", "heldout": "Five held-out sites (n = {n})"}
GROUPS = ("all", "training", "heldout")
P_HEAD = {"all": "All", "training": "Training", "heldout": "Held-out"}

# ── layout (inches; designed at the printed width, figure*) ─────────────────────────────────────────────────────────
W, H = TEXT_WIDTH_IN, 4.90
A_LEFT, A_RIGHT, A_TOP, A_H = 0.50, 0.06, 0.40, 1.12   # (a) axes: left margin, right margin, distance from top, height
B_LABEL_X, B_ROWLABEL_X, B_QUESTION_X = 0.06, 0.16, 0.74
B_LEFT, B_TOP, B_BOTTOM = 2.48, 2.25, 0.36               # (b) forest axes left edge, distance from top, bottom
P_COLS = 1.46                                           # width of the McNemar p block right of the forest axes
P_STEP = 0.46
ROW_H, HEAD_H = 1.0, 0.82                               # row heights in data units of (b)


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def badge_text_colour(hex_colour: str) -> str:
    """White or ink, whichever has the higher WCAG contrast on the badge."""
    rgb = [int(hex_colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    ink = [int(INK.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    y_ink = sum(w * (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for w, c in zip((0.2126, 0.7152, 0.0722), ink))
    return "white" if 1.05 / (y + 0.05) >= (y + 0.05) / (y_ink + 0.05) else INK


def tick_label(tag: str) -> str:
    return "\n".join(textwrap.wrap(STAGE_NAME[tag], 13, break_on_hyphens=False, break_long_words=False) + [f"({display_code(tag)})"])


def load() -> tuple[dict, dict, dict]:
    num = json.loads(NUMBERS.read_text())
    pooled = {(r["tag"], r["group"]): r for r in num["pooled"] if r["seed"] == SEED}
    contrasts = {(r["a"], r["b"], r["group"]): r for r in num["contrasts"] if r["seed"] == SEED}
    return num, pooled, contrasts


def need(table: dict, key: tuple, what: str) -> dict:
    rec = table.get(key)
    if rec is None or not rec.get("complete", False):
        raise SystemExit(f"{what} {key} for seed {SEED} is missing or incomplete in {NUMBERS}")
    return rec


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    _, pooled, contrasts = load()
    clock = re.search(r"\(([\d.]+) h\)", need(contrasts, ("C4lag", "D18M", "all"), "contrast")["label"]).group(1)
    record: dict = {"source": str(NUMBERS.relative_to(PAPER_C.parents[1])), "seed": SEED,
                    "units": "fractions as stored in pcv4_numbers.json (multiply by 100 for % or percentage points)",
                    "question_colors": QUESTION_COLORS, "progression": [], "contrasts": []}

    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([A_LEFT / W, (H - A_TOP - A_H) / H, (W - A_LEFT - A_RIGHT) / W, A_H / H])
    axb = fig.add_axes([B_LEFT / W, B_BOTTOM / H, (W - B_LEFT - P_COLS) / W, (H - B_TOP - B_BOTTOM) / H])

    # ── (a) progression ───────────────────────────────────────────────────────────────────────────────────────────
    xs = list(range(len(pn.CURRICULUM)))
    for k, (label, x0, x1) in enumerate(MODE_BANDS):
        if k % 2 == 0:
            axa.axvspan(x0, x1, color="0.93", lw=0, zorder=0)
        axa.text(0.5 * (x0 + x1), 0.985, label, ha="center", va="top", fontsize=8, color=MUTED, zorder=1)
    for group in pn.REGIMES:  # regime rates: thin, lighter, no intervals (they are in the numbers file)
        recs = [need(pooled, (t, group), "pooled") for t in pn.CURRICULUM]
        axa.plot(xs, [r["p"] for r in recs], color=CLASS_COLORS[group], lw=0.9, marker="o", ms=3.0, mec="white", mew=0.4,
                 alpha=0.85, zorder=3)
        for x, t, r in zip(xs, pn.CURRICULUM, recs):
            record["progression"].append(dict(tag=t, name=stage_label(t), role="stage", group=group, x=x, **pick(r)))
    recs = [need(pooled, (t, "all"), "pooled") for t in pn.CURRICULUM]
    ys = [r["p"] for r in recs]
    axa.errorbar(xs, ys, yerr=[[y - r["wilson_lo"] for y, r in zip(ys, recs)], [r["wilson_hi"] - y for y, r in zip(ys, recs)]],
                 color=INK, lw=1.5, marker="o", ms=5.0, mec="white", mew=0.6, capsize=2, elinewidth=0.8, zorder=5)
    for x, t, r in zip(xs, pn.CURRICULUM, recs):
        record["progression"].append(dict(tag=t, name=stage_label(t), role="stage", group="all", x=x, **pick(r)))
    for tag, beside, dx, marker, col in OFF_LINE:
        r = need(pooled, (tag, "all"), "pooled")
        x = pn.CURRICULUM.index(beside) + dx
        axa.errorbar([x], [r["p"]], yerr=[[r["p"] - r["wilson_lo"]], [r["wilson_hi"] - r["p"]]], color=col, marker=marker, ms=4.6,
                     mfc="white", mec=col, mew=0.9, ls="none", capsize=2, elinewidth=0.8, zorder=6)
        record["progression"].append(dict(tag=tag, name=OFF_LABEL[tag], role="baseline" if tag == "D18M" else "control",
                                          beside=beside, group="all", x=x, **pick(r)))
    axa.set_xlim(-0.5, MODE_BANDS[-1][2])
    axa.set_ylim(0, 1.0)
    axa.set_xticks(xs)
    axa.set_xticklabels([tick_label(t) for t in pn.CURRICULUM], fontsize=7, linespacing=1.05)
    axa.tick_params(axis="x", length=0, pad=3)
    axa.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axa.set_yticklabels(["0", "20", "40", "60", "80", "100"])
    axa.set_ylabel("Benchmark success (%)", labelpad=3)
    axa.grid(True, axis="y", color="0.85", lw=0.5, zorder=0)
    for s in ("top", "right"):
        axa.spines[s].set_visible(False)
    handles = [Line2D([], [], color=INK, lw=1.5, marker="o", ms=5.0, mec="white", label="All nine sites (Wilson 95 %)")]
    handles += [Line2D([], [], color=CLASS_COLORS[g], lw=0.9, marker="o", ms=3.0, mec="white", alpha=0.85, label=CLASS_LABEL[g] + " sites")
                for g in pn.REGIMES]
    handles += [Line2D([], [], color=col, marker=m, ms=4.6, mfc="white", mec=col, mew=0.9, ls="none", label=OFF_LABEL[t])
                for t, _, _, m, col in OFF_LINE]
    # two one-row legends: the lines and the Single-Stage Baseline, then the three control arms (all hollow, ink)
    kw = dict(loc="upper left", fontsize=8, frameon=False, handlelength=1.8, handletextpad=0.5, columnspacing=1.3, borderaxespad=0, borderpad=0)
    legends_a = [fig.legend(handles=handles[:4] + handles[-1:], bbox_to_anchor=(0.36 / W, 1 - 0.02 / H), ncol=5, **kw),  # figure legends accumulate
                 fig.legend(handles=handles[4:7], bbox_to_anchor=(0.36 / W, 1 - 0.19 / H), ncol=3, **kw)]

    # ── (b) forest plot grouped by question ──────────────────────────────────────────────────────────────────────
    # x in inches from the left of the figure (through transFigure, so that the cropped save of the subfigure keeps
    # the texts and hairlines in place; fig.dpi_scale_trans is not shifted by a crop), y in the rows of (b)
    # (the figure's own width, which matplotlib rounds to whole pixels, so that an inch is exactly fig.dpi pixels)
    inch_x = blended_transform_factory(Affine2D().scale(1.0 / fig.get_size_inches()[0], 1.0) + fig.transFigure, axb.transData)
    n_texts = len(fig.texts)   # the figure texts from here on belong to (b)
    y, rows, heads = 0.0, [], []
    for q, ask, pairs in QUESTIONS:
        heads.append((q, ask.format(clock=clock), y + HEAD_H / 2))
        y += HEAD_H
        first = len(rows)
        for a, b in pairs:
            rows.append((q, a, b, y + ROW_H / 2))
            y += ROW_H
        heads[-1] += (rows[first][3] - ROW_H / 2, rows[-1][3] + ROW_H / 2)
    y_end = y
    lo_x, hi_x = 0.0, 0.0
    ax_right_in = W - P_COLS
    p_x = [ax_right_in + 0.30 + k * P_STEP for k in range(3)]
    for q, a, b, yc in rows:
        entry = {"question": q, "a": a, "b": b, "label": f"{ROW_NAME[a]} − {ROW_NAME[b]}"}
        for g in GROUPS:
            r = need(contrasts, (a, b, g), "contrast")
            st = SUB[g]
            yy = yc + st["dy"]
            axb.plot([100 * r["diff_lo"], 100 * r["diff_hi"]], [yy, yy], color=st["color"], lw=st["lw"], solid_capstyle="butt", zorder=st["z"])
            axb.plot(100 * r["diff"], yy, marker=st["marker"], ms=st["ms"], mfc=st["mfc"], mec=st["mec"], mew=st["mew"], ls="none", zorder=st["z"] + 1)
            lo_x, hi_x = min(lo_x, 100 * r["diff_lo"]), max(hi_x, 100 * r["diff_hi"])
            k = GROUPS.index(g)
            fig.text(p_x[k], yc, fmt_p(r["mcnemar_p"]), transform=inch_x, ha="center", va="center", fontsize=8,
                     color=INK, fontweight="bold" if g == "all" else "normal")
            entry[g] = {key: r[key] for key in ("n", "p_a", "p_b", "diff", "diff_lo", "diff_hi", "mcnemar_p", "both", "a_only", "b_only",
                                                 "neither", "ci_method", "test")} | {"mcnemar_p_text": fmt_p(r["mcnemar_p"])}
        record["contrasts"].append(entry)
        fig.text(B_ROWLABEL_X, yc, entry["label"], transform=inch_x, ha="left", va="center", fontsize=8, color=INK)
    x0, x1 = 10 * ((lo_x // 10)), 10 * (-(-hi_x // 10))
    axb.set_xlim(x0 - 2, x1 + 2)
    ticks = list(range(int(x0), int(x1) + 1, 10))
    for q, ask, yh, y_top, y_bot in heads:
        col = QUESTION_COLORS[q]
        fig.text(B_LABEL_X + 0.035, yh, q, transform=inch_x, ha="left", va="center", fontsize=8, fontweight="bold",
                 color=badge_text_colour(col), bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", fc=col, ec="none"))
        fig.text(B_QUESTION_X, yh, ask[0].upper() + ask[1:], transform=inch_x, ha="left", va="center", fontsize=8, color=MUTED)
        # gridlines and the zero line only across the question's rows, so the heading lines stay clear
        axb.vlines([t for t in ticks if t != 0], y_top, y_bot, color="0.88", lw=0.5, zorder=1)
        axb.vlines(0, y_top, y_bot, color=MUTED, lw=0.8, zorder=2)
    for (_, _, _, yc), (_, _, _, yn) in zip(rows, rows[1:]):
        if yn - yc == ROW_H:  # hairline between rows of one question (label column to p columns)
            axb.plot([B_ROWLABEL_X, W - 0.06], [yc + ROW_H / 2] * 2, transform=inch_x, color="0.9", lw=0.4, clip_on=False, zorder=0)
    axb.set_ylim(y_end, 0)
    axb.set_yticks([])
    axb.set_xticks(ticks)
    axb.set_xticklabels([f"{t:+d}".replace("-", "\u2212") if t else "0" for t in ticks])
    axb.set_xlabel("Paired difference, first $-$ second (percentage points)", labelpad=3)
    for s in ("top", "right", "left"):
        axb.spines[s].set_visible(False)
    # header: panel label, marker legend over the forest, McNemar column heads over the p block
    top_in = H - B_TOP
    n_of = {g: need(contrasts, ("C4lag", "C4true", g), "contrast")["n"] for g in GROUPS}
    sub_handles = [Line2D([], [], color=SUB[g]["color"], lw=SUB[g]["lw"], marker=SUB[g]["marker"], ms=SUB[g]["ms"], mfc=SUB[g]["mfc"],
                          mec=SUB[g]["mec"], mew=SUB[g]["mew"], label=SUB_LABEL[g].format(n=n_of[g])) for g in GROUPS]
    legend_b = fig.legend(handles=sub_handles, loc="lower left", bbox_to_anchor=(0.36 / W, (top_in + 0.06) / H), ncol=3,
                          fontsize=8, frameon=False, handlelength=2.0, handletextpad=0.5, columnspacing=1.4, borderaxespad=0,
                          borderpad=0)
    fig.text((p_x[0] + p_x[2]) / 2 / W, (top_in + 0.21) / H, "Exact McNemar $p$", ha="center", va="bottom", fontsize=8, color=INK)
    for k, g in enumerate(GROUPS):
        fig.text(p_x[k] / W, (top_in + 0.07) / H, P_HEAD[g], ha="center", va="bottom", fontsize=8, color=INK,
                 fontweight="bold" if g == "all" else "normal")

    save(fig, NAME, exts=("pdf", "png"))
    # one file per subfigure: (b) takes its figure texts and the badges round the question names, whose boxes reach
    # beyond the text extents that the crop otherwise measures
    texts_b = fig.texts[n_texts:]
    badges = [t.get_bbox_patch() for t in texts_b if t.get_bbox_patch() is not None]
    save_panels(fig, [("a", [axa, *legends_a]), ("b", [axb, legend_b, *texts_b, *badges])], NAME)
    plt.close(fig)
    path = OUT / f"{NAME}_numbers.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print("wrote", path)


def pick(r: dict) -> dict:
    return {k: r[k] for k in ("n", "successes", "p", "wilson_lo", "wilson_hi")}


if __name__ == "__main__":
    main()
