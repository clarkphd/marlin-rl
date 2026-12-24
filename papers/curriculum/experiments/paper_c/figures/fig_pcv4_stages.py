"""High-fidelity success of every PCv4 curriculum stage and control arm at the nine sites (Paper C, 24 Oct 2026 design).

(a) a stages x sites heatmap annotated with the success rate and its Wilson 95 % interval, control arms beneath the
stage they branch from, sites grouped by regime with the held-out sites marked; (b) success pooled over the nine sites
and over each regime against stage; (c) the paired contrasts (control arm against its stage, and the curriculum against
the direct baseline at equal clock when those cells exist) as differences with Newcombe 95 % intervals.

All numbers come from experiments/paper_c/pcv4_numbers.py (build()), so the figure and the numbers file agree. Cells
that have not been scored are hatched "pending"; the script re-runs unchanged as the campaign fills in. PCV4_SEEDS
(comma-separated) selects seeds; by default every seed with the complete curriculum scored, and counts are pooled over
them. Writes figures/generated/pcv4_stages.{pdf,png} and pcv4_stages_caption.tex next to them.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I
from style import CLASS_COLORS, CLASS_LABEL, DIRECT_COLOR, INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels

sys.path.insert(0, str(PAPER_C))
import pcv4_numbers as pn  # noqa: E402
from pcv4_macros import display_code  # noqa: E402  (the codes shown: P1-P7, P5s, P7t, P7c; 4 Nov 2026)

CMAP = colormaps["viridis"]  # perceptually uniform, sequential; dark = 0, yellow = 1
#: Heatmap rows: the curriculum in order, each control arm directly beneath the stage it branches from.
ROWS = [("S1", "Spherical-Fixed"), ("S2", "Spherical Random-Start"), ("S3", "Spherical Baseline"),
        ("C1", "Single-Site Flat"), ("C2", "Multi-Site Flat"), ("C2single", "Single-Site Control"),
        ("C3", "Multi-Site Bathymetric"), ("C4lag", "Delayed-Estimate"),
        ("C4true", "True-Profile Control"), ("C4clim", "Climatological Control")]  # plain-language names, 3 Nov 2026
MODE_OF = {"S1": "spherical", "S2": "spherical", "S3": "spherical", "C1": "median", "C2": "median", "C2single": "median",
           "C3": "full", "C4lag": "full", "C4true": "full", "C4clim": "full"}
MODE_LABEL = {"spherical": "Spherical", "median": "Range-independent (flat seabed)", "full": "Range-dependent (real seabed)"}
BRACKET_LABEL = {"spherical": "Spherical", "median": "Range-independent", "full": "Range-dependent"}
#: Paired contrasts in panel (c): (A, B, row label).
CONTRASTS = [("C2", "C2single", "Multi-Site Flat $-$\nSingle-Site Control"),
             ("C4lag", "C4true", "Delayed-Estimate $-$\nTrue-Profile Control"),
             ("C4lag", "C4clim", "Delayed-Estimate $-$\nClimatological Control"),
             ("C4lag", "C3", "Delayed-Estimate $-$\nMulti-Site Bathymetric"),
             ("C4lag", "D18M", "Delayed-Estimate $-$ Single-Stage\n(equal clock, 30.7 h)")]
CONTROL_MARKER = {"C2single": "s", "C4true": "^", "C4clim": "D"}
#: Column labels of (a): the full site name over at most two lines (one-line names on the second line), then whether it
#: is a training or a held-out site (5 Nov 2026: no abbreviated names, no T/H codes; pcv4_numbers.py keeps its short
#: names for the numbers file).
COLUMN_NAME = {"atl3": ("", "ATL3"), "ne_pacific": ("North-east", "Pacific"), "indian_ocean": ("Central", "Indian Ocean"),
               "celtic_sea": ("", "Celtic Sea"), "nw_australia": ("North-west", "Australia"), "grand_banks": ("", "Grand Banks"),
               "north_sea": ("Southern", "North Sea"), "yellow_sea": ("", "Yellow Sea"), "persian_gulf": ("", "Persian Gulf")}


def select_seeds(num: dict) -> list[int]:
    env = os.environ.get("PCV4_SEEDS")
    if env:
        return [int(s) for s in env.split(",") if s.strip()]
    have = {(c["seed"], c["tag"], c["site"]) for c in num["cells"]}
    full = [s for s in num["seeds"] if all((s, t, site) in have for t in pn.CURRICULUM for site in pn.SITE_ORDER)]
    if full:
        return full
    counts = Counter(c["seed"] for c in num["cells"])
    return [max(counts, key=counts.get)] if counts else []


def cell_counts(num: dict, seeds: list[int], tag: str, site: str):
    """(successes, n, seeds used) pooled over the seeds that have the cell, or None."""
    recs = [c for c in num["cells"] if c["seed"] in seeds and c["tag"] == tag and c["site"] == site]
    if not recs:
        return None
    return sum(r["successes"] for r in recs), sum(r["n"] for r in recs), sorted(r["seed"] for r in recs)


def pooled_counts(num: dict, seeds: list[int], tag: str, group: str):
    """(successes, n) pooled over complete group records of the seeds, or None if no seed has the group complete."""
    recs = [p for p in num["pooled"] if p["seed"] in seeds and p["tag"] == tag and p["group"] == group and p["complete"]]
    if not recs:
        return None
    return sum(r["successes"] for r in recs), sum(r["n"] for r in recs)


def contrast(num: dict, seeds: list[int], a: str, b: str, group: str):
    """Paired statistics pooled over the seeds whose contrast is complete for the group, or None."""
    recs = [c for c in num["contrasts"] if c["seed"] in seeds and c["a"] == a and c["b"] == b and c["group"] == group and c["complete"]]
    if not recs:
        return None
    return pn.paired_stats(sum(r["both"] for r in recs), sum(r["a_only"] for r in recs), sum(r["b_only"] for r in recs), sum(r["neither"] for r in recs))


def _luminance(rgb) -> float:
    """WCAG relative luminance of an sRGB colour (components 0-1)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def text_colour(value: float) -> str:
    """Ink or white, whichever has the higher WCAG contrast ratio on the cell colour.

    The switch falls at relative luminance 0.215 (CIELAB lightness 0.535, close to the audit's 0.55): cells from 49 %
    success up take ink, the darker teal, blue and purple cells white, and no cell's text is below 4.0:1 contrast
    (5 Nov 2026 audit; the old rule switched at luminance 0.3, i.e. 60 %, and fell to 3.0:1 on mid-teal cells).
    """
    from matplotlib.colors import to_rgb
    lum = _luminance(CMAP(value))
    ink = _luminance(to_rgb(INK))
    return INK if (lum + 0.05) / (ink + 0.05) >= 1.05 / (lum + 0.05) else "white"


def pending(ax, x: float, y: float, w: float = 1.0, h: float = 1.0, text: str = "pending", fontsize: float = 8) -> None:
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fill=True, fc="white", ec="0.8", hatch="///", lw=0.4, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=MUTED, zorder=3)


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    num = pn.build()
    seeds = select_seeds(num)
    if not seeds:
        raise SystemExit("no high-fidelity cells found")
    sites = pn.SITE_ORDER
    n_r, n_c = len(ROWS), len(sites)

    # Designed at the printed width (figure*, natural size): 8 pt text, 7 pt tick labels. Rows are 0.3 in tall so the
    # success (bold) and its Wilson interval both print at 8 pt; (b) and (c) share one legend; the McNemar p-values sit
    # to the right of (c), outside the data.
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.0, wspace=0.0)
    sf_a, sf_bc = fig.subfigures(2, 1, height_ratios=[3.7, 2.75], hspace=0.0)
    ax = sf_a.subplots(1, 1)
    axb, axc = sf_bc.subplots(1, 2, width_ratios=[1.05, 1.0])

    # ── (a) heatmap ───────────────────────────────────────────────────────────────────────────
    M = np.full((n_r, n_c), np.nan)
    row_n: dict[str, set] = {}
    for i, (tag, _) in enumerate(ROWS):
        for j, site in enumerate(sites):
            cc = cell_counts(num, seeds, tag, site)
            if cc is None:
                continue
            k, n, _ = cc
            M[i, j] = k / n
            row_n.setdefault(tag, set()).add(n)
            lo, hi = pn.wilson(k, n)
            col = text_colour(k / n)
            ax.text(j, i - 0.15, f"{100 * k / n:.0f}", ha="center", va="center", fontsize=8, color=col, fontweight="bold", zorder=3)
            ax.text(j, i + 0.22, f"{100 * lo:.0f}–{100 * hi:.0f}", ha="center", va="center", fontsize=8, color=col, zorder=3)
    im = ax.imshow(np.where(np.isnan(M), 0.0, M), cmap=CMAP, vmin=0, vmax=1, aspect="auto", zorder=1)
    for i in range(n_r):
        for j in range(n_c):
            if np.isnan(M[i, j]):
                pending(ax, j, i)
    ax.set_xlim(-0.5, n_c - 0.5)
    ax.set_ylim(n_r - 0.5, -0.5)
    # row separators: a line between stages, none between a stage and its control arm; heavier between modes
    for i in range(n_r - 1):
        nxt = ROWS[i + 1][0]
        if nxt in pn.CONTROLS:
            continue
        heavy = MODE_OF[nxt] != MODE_OF[ROWS[i][0]]
        ax.axhline(i + 0.5, color="white", lw=2.0 if heavy else 0.9, zorder=4)
    for j in (2.5, 5.5):
        ax.axvline(j, color="white", lw=2.0, zorder=4)
    ax.set_xticks(range(n_c))
    ax.set_xticklabels([f"{COLUMN_NAME[s][0]}\n{COLUMN_NAME[s][1]}\n{'training' if pn.SITE_INFO[s]['trained_on'] else 'held out'}"
                        for s in sites], fontsize=7)
    for t, s in zip(ax.get_xticklabels(), sites):
        t.set_color(CLASS_COLORS[pn.SITE_INFO[s]["regime"]])
    ax.set_yticks(range(n_r))
    ax.set_yticklabels([f"{desc}\n({display_code(tag)})" for tag, desc in ROWS], fontsize=7)
    for t, (tag, _) in zip(ax.get_yticklabels(), ROWS):
        t.set_color(MUTED if tag in pn.CONTROLS else INK)
        t.set_fontstyle("italic" if tag in pn.CONTROLS else "normal")
    ax.tick_params(length=0, pad=3)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # regime headers above the columns
    for k, regime in enumerate(pn.REGIMES):
        ax.text(3 * k + 1, -0.6, CLASS_LABEL[regime], ha="center", va="bottom", fontsize=8, color=CLASS_COLORS[regime], fontweight="bold", clip_on=False)
    # mode brackets to the right of the heatmap
    for mode in ("spherical", "median", "full"):
        rows = [i for i, (tag, _) in enumerate(ROWS) if MODE_OF[tag] == mode]
        y0, y1 = min(rows) - 0.42, max(rows) + 0.42
        ax.plot([n_c - 0.4, n_c - 0.4], [y0, y1], color=INK, lw=0.8, clip_on=False, transform=ax.transData)
        ax.text(n_c - 0.3, 0.5 * (y0 + y1), BRACKET_LABEL[mode], rotation=270, ha="left", va="center", fontsize=8, color=INK, clip_on=False)
    # the colour key sits in the empty corner under the row labels, beside the site names, so the heatmap takes the width
    # the vertical colour bar held on the right (5 Nov 2026 audit)
    cax = ax.inset_axes([-0.152, -0.032, 0.122, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0]); cb.set_ticklabels(["0", "25", "50", "75", "100"]); cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    cb.set_label("Success (%)", fontsize=8, labelpad=1.5)
    cb.outline.set_linewidth(0.5)
    # no panel letters drawn: each panel is a LaTeX subfigure lettered (a)-(c) by subcaption

    # ── (b) pooled by regime against stage ────────────────────────────────────────────────────
    x = np.arange(len(pn.CURRICULUM))
    series = [("all", INK, "All nine sites", 1.5, 5.0)] + [(r, CLASS_COLORS[r], CLASS_LABEL[r], 1.2, 4.2) for r in pn.REGIMES]
    for group, col, label, lw, ms in series:
        ys, los, his, xs = [], [], [], []
        for i, tag in enumerate(pn.CURRICULUM):
            pc = pooled_counts(num, seeds, tag, group)
            if pc is None:
                continue
            k, n = pc
            lo, hi = pn.wilson(k, n)
            xs.append(i); ys.append(k / n); los.append(k / n - lo); his.append(hi - k / n)
        if xs:
            axb.errorbar(xs, ys, yerr=[los, his], color=col, lw=lw, marker="o", ms=ms, mec="white", mew=0.6, capsize=2, elinewidth=0.8, label=label, zorder=4 if group == "all" else 3)
    for tag, parent in pn.CONTROLS.items():
        pc = pooled_counts(num, seeds, tag, "all")
        xi = pn.CURRICULUM.index(parent) + (0.32 if tag != "C4clim" else 0.6)
        if pc is None:
            axb.plot(xi, 0.03, marker=CONTROL_MARKER[tag], ms=5.0, mfc="white", mec=MUTED, mew=0.8, ls="none", zorder=3)
            axb.text(xi, 0.07, "pending", ha="center", va="bottom", fontsize=8, color=MUTED, rotation=90)
            continue
        k, n = pc
        lo, hi = pn.wilson(k, n)
        axb.errorbar([xi], [k / n], yerr=[[k / n - lo], [hi - k / n]], color=INK, marker=CONTROL_MARKER[tag], ms=5.0, mfc="white", mew=0.8, ls="none",
                     capsize=2, elinewidth=0.8, label=tag, zorder=5)
    # mode bands, named inside the top of the panel
    bands = {"spherical": (-0.5, 2.5), "median": (2.5, 4.5), "full": (4.5, 6.9)}
    for k, (mode, (x0, x1)) in enumerate(bands.items()):
        if k % 2 == 0:
            axb.axvspan(x0, x1, color="0.93", lw=0, zorder=0)
        axb.text(0.5 * (x0 + x1), 0.975, MODE_LABEL[mode].split(" (")[0].replace("-", "-\n"), ha="center", va="top", fontsize=8, color=MUTED)
    axb.set_xlim(-0.5, 6.9)
    axb.set_xticks(x); axb.set_xticklabels([display_code(t) for t in pn.CURRICULUM])
    axb.set_ylim(0, 1.0)
    axb.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axb.set_yticklabels(["0", "20", "40", "60", "80", "100"])
    axb.set_ylabel("Benchmark success (%)")
    axb.set_xlabel("Curriculum stage")
    axb.grid(True, axis="y", alpha=0.3, lw=0.5)

    # ── (c) paired contrasts ───────────────────────────────────────────────────────────────────
    ys = np.arange(len(CONTRASTS))[::-1]
    offsets = {"all": -0.27, "deep": 0.27, "shelf": 0.09, "shallow": -0.09}
    for y, (a, b, label) in zip(ys, CONTRASTS):
        done = False
        for group in ("deep", "shelf", "shallow", "all"):
            st = contrast(num, seeds, a, b, group)
            if st is None:
                continue
            done = True
            col = INK if group == "all" else CLASS_COLORS[group]
            yy = y + offsets[group]
            axc.plot([100 * st["diff_lo"], 100 * st["diff_hi"]], [yy, yy], color=col, lw=1.6 if group == "all" else 1.1, solid_capstyle="butt", zorder=3)
            axc.plot(100 * st["diff"], yy, marker="o", ms=5.0 if group == "all" else 4.0, color=col, mec="white", mew=0.6, ls="none", zorder=4)
            if group == "all":
                axc.text(1.03, yy, fmt_p(st["mcnemar_p"]), transform=axc.get_yaxis_transform(), ha="left", va="center", fontsize=8, color=INK,
                         clip_on=False)
        if not done:
            axc.text(0.5, y, "pending", transform=axc.get_yaxis_transform(), ha="center", va="center", fontsize=8, color=MUTED,
                     bbox=dict(fc="white", ec="0.8", lw=0.4, pad=1.2, hatch="///"), zorder=5)
    axc.axvline(0, color=MUTED, lw=0.8, zorder=2)
    for y in ys[:-1]:
        axc.axhline(y - 0.5, color="0.88", lw=0.5, zorder=1)
    axc.set_yticks(ys); axc.set_yticklabels([lab for _, _, lab in CONTRASTS])
    axc.tick_params(axis="y", length=0)
    axc.set_ylim(ys.min() - 0.55, ys.max() + 0.55)
    axc.set_xlabel("Paired difference (percentage points)")
    axc.grid(True, axis="x", alpha=0.3, lw=0.5)
    axc.grid(False, axis="y")
    lo_x = min([-5.0] + [100 * contrast(num, seeds, a, b, g)["diff_lo"] for a, b, _ in CONTRASTS for g in ("all",) + tuple(pn.REGIMES) if contrast(num, seeds, a, b, g)])
    hi_x = max([5.0] + [100 * contrast(num, seeds, a, b, g)["diff_hi"] for a, b, _ in CONTRASTS for g in ("all",) + tuple(pn.REGIMES) if contrast(num, seeds, a, b, g)])
    # symmetric 1 pp padding (the old +9 pp on the right made room for the p-values, which now sit outside the axes)
    axc.set_xlim(np.floor(lo_x / 5) * 5 - 1, np.ceil(hi_x / 5) * 5 + 1)
    axc.text(1.03, 1.0, "McNemar", transform=axc.transAxes, ha="left", va="bottom", fontsize=8, color=MUTED, clip_on=False)

    # one legend for (b) and (c): black = all nine sites, colour = regime; open markers = control arms in (b)
    handles = [plt.Line2D([], [], color=INK, marker="o", ms=5.0, lw=1.5, mec="white", label="All nine sites")]
    handles += [plt.Line2D([], [], color=CLASS_COLORS[r], marker="o", ms=4.2, lw=1.2, mec="white", label=CLASS_LABEL[r]) for r in pn.REGIMES]
    handles += [plt.Line2D([], [], color=INK, marker=CONTROL_MARKER[t], ms=5.0, mfc="white", mew=0.8, ls="none", label=dict(ROWS)[t]) for t in pn.CONTROLS]
    leg_bc = sf_bc.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=8, frameon=False, handlelength=1.8, columnspacing=1.3)

    save(fig, "pcv4_stages", exts=("pdf", "png"))
    # The legend of (b) and (c) is a strip above them. Pad 1 pt: with the default 2 pt, (b) and (c) print 2.89 + 4.25 =
    # 7.14 in, just over the 516 pt text width (7.1399 in), and LaTeX breaks the row onto two lines.
    save_panels(fig, [("a", [ax]), ("legend", [leg_bc]), ("b", [axb]), ("c", [axc])], "pcv4_stages", pad_pt=1.0)
    plt.close(fig)
    write_caption(num, seeds, row_n)


def contrast_n(num: dict, seeds: list[int], group: str) -> int:
    st = contrast(num, seeds, "C4lag", "C3", group)
    return st["n"] if st else 0


def write_caption(num: dict, seeds: list[int], row_n: dict[str, set]) -> None:
    n_cell = sorted({n for ns in row_n.values() for n in ns})
    per_site = n_cell[0] if len(n_cell) == 1 else f"{min(n_cell)}--{max(n_cell)}"
    n_sites = len(pn.SITE_ORDER)
    pend = [tag for tag, _ in ROWS if any(cell_counts(num, seeds, tag, s) is None for s in pn.SITE_ORDER)]
    d18 = contrast(num, seeds, "C4lag", "D18M", "all")
    partial = []  # contrasts drawn for some regimes only, because the other cells have not arrived
    for a, b, _ in CONTRASTS:
        if contrast(num, seeds, a, b, "all") is None:
            have = [CLASS_LABEL[r].lower() for r in pn.REGIMES if contrast(num, seeds, a, b, r) is not None]
            if have:
                partial.append(f"{display_code(a)} $-$ {display_code(b)} is shown for the {' and '.join(have)} sites only so far")
    seed_txt = f"seed {seeds[0]} only; no seed-to-seed spread is shown" if len(seeds) == 1 else f"seeds {', '.join(map(str, seeds))} pooled"
    n_all = per_site if isinstance(per_site, str) else per_site * n_sites
    n_reg = per_site if isinstance(per_site, str) else per_site * 3
    cap = (
        r"\caption{High-fidelity success of every curriculum stage and control arm at the nine sites. "
        r"Every policy is scored in the same frozen environment: full mode (the \acs{pe} field solved every step over the real \acs{gebco} seabed), "
        r"15~Hz, source level 190~dB, an estimate of the day's profile 1 to 90 days old observed, each site's 2025 held-out block, "
        f"{per_site} episodes per site with identical episode seeds for every policy ({seed_txt}). "
        r"(a) Success (\%, bold) with its Wilson 95\,\% interval beneath. Rows are the curriculum P1--P7 in order, each control arm in italics beneath the stage it branches from: "
        r"P5s is P4 continued at ATL3 alone for P5's 13M steps; P7t and P7c are P6 continued for P7's 10M steps with the true profile, "
        r"or the site's training median, observed instead of the aged estimate. Columns are grouped by regime; T marks the four training sites and H the five held-out sites. "
        + (r"Hatched cells have not been scored yet (" + ", ".join(display_code(t) for t in pend) + "). " if pend else "")
        + f"(b) The same success pooled over the nine sites (n = {n_all}) and over each regime (n = {n_reg}) against stage, Wilson 95\\,\\% intervals; "
        r"open markers are the control arms pooled over the nine sites, beside their stage. "
        r"(c) Paired differences on identical episodes in percentage points with Newcombe 95\,\% score intervals, over the nine sites (black) and per regime (colour); "
        r"$p$ is the exact two-sided McNemar test over the nine sites"
        + (". The direct baseline is PPO from scratch in full mode with the aged estimate across the four training sites; its 18M-step checkpoint is the one at the curriculum's wall clock (30.7~h)."
           if d18 else "; the contrast with the direct baseline's 18M-step checkpoint (the one at the curriculum's 30.7~h wall clock) is pending.")
        + ((" " + "; ".join(partial) + ".") if partial else "")
        + r"}" "\n" r"\label{fig:pcv4_stages}" "\n"
    )
    p = OUT / "pcv4_stages_caption.tex"
    p.write_text(cap)
    print("wrote", p)


if __name__ == "__main__":
    main()
