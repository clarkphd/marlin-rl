"""Benchmark capture rate against the error level of the observed sound speed field (Paper C, appendix Fig. "pmm").

One row of four panels, one per site group, all on the same axes:
  y   benchmark capture rate, 0 to 100 % in every panel (until 26 Nov each panel had its own 60 % window), labelled
      on the first panel only;
  x   the error level of the observed sound speed field in multiples of the published forecast error, linear from 0
      (the true sound speed observed) to 3, then two named places outside the scale: the largest-error stored field
      of the site (its level differs between the site groups, 4 to 12, so it has no common place on a scale) and
      the sound speed observations set to zero. Until 26 Nov the scale was a square root to the largest level of
      each group, different in every panel.
Series: the Stage 3 policy (trained with the true sound speed observed) and the Stage 4A policy (trained with an
estimate observed) of one seed, in the colours and markers of the stages in the other figures (cur5_common.ARM_STYLE).
A line joins the levels of a policy up to the largest-error field; the point with the observations set to zero stands
apart. Bars: Wilson 95 % interval over the episodes. Band: published and measured three-day forecast error of the
site group as a level (band_by_group of output/paper_uncertainty.json, written by paper_uncertainty.py), under the data.
One legend, inside the first panel, where the deep-water data leave the lower part empty.

Left out on 26 Nov 2026, with where the reader finds them:
  - the benchmark estimate (levels 0.2 to 2.5, median 0.9, so its marker sat on the level-1 marker) and the site
    median profile (its own level, with a dotted interquartile range): Fig. "pmm_inputs" (five seeds) and Table
    "pmm_inputs" (this seed, both policies);
  - the horizontal interquartile ranges of the level over the episodes (narrower than a marker at levels 1 to 3; the
    range of the largest-error field is in the caption and in Table "pmm_inputs");
  - the shaded band, the legend strip above the panels, the x label set by LaTeX below the sub-captions, and the
    second row (time against level), which the manuscript never included: paper_mismatch_panels.tex,
    paper_mismatch_{e..h}, paper_mismatch_legend and paper_mismatch_xlabel are no longer written.

Reads output/paper_mismatch.json written by paper_mismatch.py (never run from here). Plotting only.
Writes figures/generated/paper_mismatch.{pdf,png}, the panels paper_mismatch_{a..d} and paper_mismatch_capture_panels.tex
(subfigures a to d with their sub-captions, the file the appendix inputs).
Run: python experiments/paper_c/figures/fig_paper_mismatch.py
Test hook: PAPER_MISMATCH_TEST=<dir> reads <dir>/paper_mismatch.json and writes into <dir>/generated.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import style  # noqa: E402
from style import MUTED, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402
style.MIN_TICK_PT = 7.0  # 1 Dec 2026 layout pass: at 8 pt the 'Largest error' and 'Set to zero' tick labels run together; kept at 7 pt
from cur5_common import ARM_STYLE, msize  # noqa: E402  (colour and marker of a stage, as in the other figures)

NAME = "paper_mismatch"
TEST = os.environ.get("PAPER_MISMATCH_TEST")
DATA = (Path(TEST) if TEST else PAPER_C / "output") / "paper_mismatch.json"
UNC = PAPER_C / "output" / "paper_uncertainty.json"
BAND_FILL, BAND_EDGE = "#F6E3C5", "#D9A441"     # light amber: apart from the blue of the Stage 3 line and from the grey grid
if TEST:
    style.OUT = Path(TEST) / "generated"

# 1 Dec 2026: sub-captions name the site groups as Fig. 11 heads the same four panels, not the sites
GROUPS = [("deep", "Deep water"), ("grand_banks", "Grand Banks"), ("gravel", "Gravel shelves"), ("shallow", "Shallow seas")]
GRADED = ["truth", "sigma1", "sigma2", "sigma3"]      # on the level scale, at the median level over the episodes (0, 1, 2, 3)
X_FAR, X_ZERO, X_SEP = 4.3, 5.65, 4.98                # the two named places right of the scale and the thin line between them
X_BREAK = 3.65                                        # 1 Dec 2026: the level scale is broken here; no line crosses it
XLIM = (-0.45, 6.3)
LEVEL_TICKS = [0, 1, 2, 3]
# arm: (legend, stage code of ARM_STYLE, line style) 1 Dec 2026: "one seed" in the legend, and the link between the two
# policies
POLICY = {"s3": ("Stage 3 policy,\none seed", "S3", "-"), "s4a": ("Stage 3B policy\ntrained from it", "S4a", (0, (3.2, 1.5)))}
DODGE = 0.09                                           # the two policies side by side at a level, so their bars do not cover each other


def main() -> int:
    if not DATA.exists():
        print(f"{DATA} not found: run paper_mismatch.py first")
        return 1
    res = json.loads(DATA.read_text())
    pols = {arm: res["policies"][lab]["conditions"] for arm, lab in res.get("primary", {}).items() if arm in POLICY}
    drawn = {arm: c for arm, c in pols.items() if any(g in c.get(t, {}) for t in GRADED + ["farthest", "zero_ssp"] for g, _ in GROUPS)}
    if not drawn:
        print("no complete condition of the Stage 3 or Stage 4A policy: nothing drawn")
        return 1
    apply_style()
    fband = json.loads(UNC.read_text())["band_by_group"] if UNC.exists() else {}

    W = TEXT_WIDTH_IN
    left, right, gap, top, ax_h, bot = 0.50, 0.03, 0.12, 0.06, 1.60, 0.60
    ax_w = (W - left - right - 3 * gap) / 4
    H = top + ax_h + bot
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([(left + c * (ax_w + gap)) / W, bot / H, ax_w / W, ax_h / H]) for c in range(4)]
    shown = {arm: {} for arm in drawn}
    for ax, (g, _) in zip(axes, GROUPS):
        if g in fband:          # published and measured three-day forecast error of the group as a level, under the data
            b0, b1 = fband[g]["min"], fband[g]["max"]
            assert 0.0 < b0 < b1 < LEVEL_TICKS[-1] + 0.4, f"forecast error band of {g} leaves the level scale: {b0:.2f} to {b1:.2f}"
            ax.axvspan(b0, b1, facecolor=BAND_FILL, edgecolor="none", lw=0, zorder=0.5)
            for xb in (b0, b1):
                ax.axvline(xb, color=BAND_EDGE, lw=0.5, zorder=0.6)
        ax.axvline(X_SEP, color="#C8C8C8", lw=0.5, zorder=0.4)
        ax.axvline(X_BREAK, color="#C8C8C8", lw=0.5, zorder=0.4)
        # break marks on the bottom spine: the level scale does not continue to the largest-error field
        for dx in (-0.07, 0.07):
            ax.plot([X_BREAK + dx - 0.06, X_BREAK + dx + 0.06], [-2.2, 2.2], color="black", lw=0.8, clip_on=False, zorder=6,
                    transform=ax.transData)
        ax.plot([X_BREAK - 0.07, X_BREAK + 0.07], [0, 0], color="white", lw=1.6, clip_on=False, zorder=5.5)
        for n, (arm, c) in enumerate(drawn.items()):
            _, code, ls = POLICY[arm]
            colour, mk = ARM_STYLE[code]["color"], ARM_STYLE[code]["marker"]
            off = (n - (len(drawn) - 1) / 2) * 2 * DODGE
            pts = []                                    # (x, condition) along the line of the policy
            for t in GRADED:
                if g in c.get(t, {}):
                    v = c[t][g]
                    lvl = 0.0 if t == "truth" else v["level_median"]
                    assert abs(lvl - round(lvl)) < 0.05 and v.get("level_q75", lvl) - v.get("level_q25", lvl) < 0.1, (arm, t, g, lvl)
                    pts.append((lvl, t))
            # the line joins the levels on the scale only (0 to 3); the largest-error field lies beyond the break, apart
            x = np.array([p[0] for p in pts]) + off
            y = np.array([c[t][g]["capture"] for _, t in pts])
            ax.plot(x, y, color=colour, ls=ls, lw=1.0, zorder=3)
            if g in c.get("farthest", {}):
                assert c["farthest"][g]["level_q25"] > LEVEL_TICKS[-1], f"the largest-error field of {g} lies on the level scale"
                pts.append((X_FAR, "farthest"))
            if g in c.get("zero_ssp", {}):              # not a level: apart from the line
                pts.append((X_ZERO, "zero_ssp"))
            x = np.array([p[0] for p in pts]) + off
            y = np.array([c[t][g]["capture"] for _, t in pts])
            lo = np.array([c[t][g]["capture_lo"] for _, t in pts])
            hi = np.array([c[t][g]["capture_hi"] for _, t in pts])
            assert ((lo <= y) & (y <= hi)).all()
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=colour, elinewidth=0.9, capsize=0, zorder=3.5)
            ax.plot(x, y, ls="none", marker=mk, ms=msize(mk, 0.82), mfc=colour, mec="white", mew=0.4, zorder=4, clip_on=False)
            shown[arm][g] = {t: round(float(v), 1) for (_, t), v in zip(pts, y)}
        ax.set_xlim(*XLIM)
        ax.set_ylim(0, 104)                              # room for a marker at 100 %
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(LEVEL_TICKS + [X_FAR, X_ZERO])
        ax.set_xticklabels([str(t) for t in LEVEL_TICKS] + ["Largest\nerror", "Set to\nzero"])
        for lab in ax.get_xticklabels()[len(LEVEL_TICKS):]:
            lab.set_linespacing(0.9)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Sound speed error level\n(multiples of forecast error)", linespacing=1.0, labelpad=2)
    axes[0].set_ylabel("Benchmark success rate (%)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    # one legend, in the first panel: the deep-water capture rates lie at the top and leave the rest empty
    hs = []
    for arm in drawn:
        lab, code, ls = POLICY[arm]
        colour, mk = ARM_STYLE[code]["color"], ARM_STYLE[code]["marker"]
        hs.append(Line2D([], [], color=colour, ls=ls, lw=1.0, marker=mk, ms=msize(mk, 0.82), mfc=colour, mec="white", mew=0.4, label=lab))
    hs.append(Line2D([], [], ls="none", marker="|", ms=9.0, mew=0.9, color=MUTED, label="95 % confidence\ninterval"))
    if fband:
        hs.append(Patch(facecolor=BAND_FILL, edgecolor=BAND_EDGE, lw=0.5, label="Three-day\nforecast error"))
    leg = axes[0].legend(handles=hs, loc="lower right", bbox_to_anchor=(0.965, 0.03), frameon=False, handlelength=1.8, handletextpad=0.5,
                         labelspacing=0.45, borderpad=0.0, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_linespacing(0.95)
    fig.canvas.draw()
    lb = leg.get_window_extent().transformed(axes[0].transData.inverted())
    g0 = GROUPS[0][0]
    if g0 in fband:
        assert lb.x0 > fband[g0]["max"] + 0.05, f"the legend covers the forecast error band of the first panel (legend from level {lb.x0:.2f})"
    assert lb.x1 < XLIM[1] - 0.08, f"the legend reaches the right edge of the first panel ({lb.x1:.2f} of {XLIM[1]:.2f})"
    low = min(v[g0]["capture_lo"] for c in drawn.values() for t, v in c.items() if t in GRADED + ["farthest", "zero_ssp"] and g0 in v)
    assert lb.y1 < low - 2.0, f"the legend reaches the data of the first panel ({lb.y1:.0f} % against {low:.0f} %)"

    save(fig, NAME, exts=("pdf", "png"))
    keys = "abcd"
    sizes = save_panels(fig, [(k, [ax]) for k, ax in zip(keys, axes)], NAME)
    plt.close(fig)
    widths = {k: math.ceil(sizes[k][0] * 100) / 100 for k in keys}
    total = sum(widths.values())
    assert total <= TEXT_WIDTH_IN, f"the four panels take {total:.2f} in of {TEXT_WIDTH_IN:.2f} in"

    cap = ["% generated by experiments/paper_c/figures/fig_paper_mismatch.py; do not edit"]
    for c, (g, sites) in enumerate(GROUPS):
        k = keys[c]
        cap.append(rf"\begin{{subfigure}}[t]{{{widths[k]:.2f}in}}\centering\includegraphics{{figures/generated/{NAME}_{k}.pdf}}"
                   rf"\caption{{{sites}.}}\label{{fig:pmm_{k}}}\end{{subfigure}}" + (r"\hfill" if c < 3 else ""))
    (style.OUT / f"{NAME}_capture_panels.tex").write_text("\n".join(cap) + "\n")
    print(f"wrote {style.OUT / (NAME + '_capture_panels.tex')}; row width {total:.2f} in of {TEXT_WIDTH_IN:.2f} in")
    for arm, by in shown.items():
        for g, v in by.items():
            print(f"  {POLICY[arm][0]:16s} {g:12s} " + "  ".join(f"{t} {x:.1f}" for t, x in v.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
