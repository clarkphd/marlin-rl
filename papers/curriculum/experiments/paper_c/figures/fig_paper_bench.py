"""Held-out benchmark against classical search, by site group (Paper C, Fig. "benchmark").

  Multi-site policies   one bold line, the mean over every multi-site policy with a benchmark record (the set "pol" of
                        paper_bench.py: Stages 2, 3, 4A and 4B, every seed), with a band from the 5th to the 95th
                        percentile over those policies. Until 26 Nov one line per stage with a bar from the lowest to
                        the highest seed: sixteen overlapping lines and bars that hid the one comparison that matters
                        (policies against patterns). The stages differ far less than the site groups; the values by
                        stage are in Table "benchmark" (appendix).
  Spiral, lawnmower     grey broken lines.
  Correlated random walk  broken purple line (the purple of the walk in Fig. "compute" and Fig. "regimetracks").
  Shaded                the last hours of the episode, in which the battery depletion risk observed by the policy rises
                        (first_step_in_last_24h of the JSON; never typed here).

The message a reader takes in a glance: in the top row (deep water, Grand Banks) the policy line is far to the left of
every pattern; in the bottom row (gravel shelves, shallow seas) it ends far below the spiral and the lawnmower.

Two rows of two panels and not one row of four: a legend inside a panel needs a panel wide enough for
"Correlated random walk" at 8 pt, which a quarter-width panel is not. The legend sits in the empty upper left of the
gravel-shelf panel; the script asserts that no curve passes under it. The shaded hours are named once, inside the
shading of the same panel. Axis titles on the outer panels only.

No longer drawn (26 Nov 2026):
  - one line per stage (Table "benchmark" gives each stage);
  - the direct transit with the source position known (DIRECT_TRANSIT = True draws it again as a thin black line;
    the legend then needs another place, and the assertion says so);
  - the summary panels e to h of fig_paper_bench_summary.py (every value is a cell of Table "benchmark").
    This script writes paper_bench_summary_panels.tex as a comment-only file, so that the \\input of main.tex adds
    nothing and the labels fig:benchmark_e to fig:benchmark_h no longer exist.

1 Dec 2026: the label in the shaded hours reads "Battery observation falling", the term of the caption and the text;
tick labels at 8 pt. No curve is changed.

6 Dec 2026: the policies are named by their training path (cur5_common.path_label), in one legend strip above the
panels (paper_bench_legend.pdf, first line of paper_bench_panels.tex); the direct transit and the two published
methods share the deep-water panel's legend. The shaded hours carry no label (SHADE_LABEL): the caption says that
the battery depletion risk input o_b ramps from 1 to 0 there. No curve is changed.

Reads output/paper_bench.json as it is stored. paper_bench.py is run only with --refresh (it re-reads the benchmark
records and rewrites numbers_paper_bench.tex); --from-json is accepted and is the default.
Writes figures/generated/paper_bench.{pdf,png}, the panels paper_bench_{a,b,c,d}, paper_bench_panels.tex (subfigures
with sub-captions), paper_bench_numbers.json (the values drawn at 24 h, 96 h and 120 h) and the comment-only
paper_bench_summary_panels.tex in the manuscript folder. Plotting only.
Run: python experiments/paper_c/figures/fig_paper_bench.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402

from style import INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402
from cur5_common import CRW_COLOR, CRW_DASH, PATTERN_GREY, PATTERN_STYLE, TRANSIT_COLOR  # noqa: E402  (one palette: cur5_common.py)

NAME = "paper_bench"
DATA = PAPER_C / "output" / "paper_bench.json"
# 5 Dec 2026: the published search methods of paper_extra_bench.py, from its own JSON. Two of the six are drawn, the
# strongest of each family; the others are rows of Table "benchmark" only.
EXTRA_DATA = PAPER_C / "output" / "paper_extra_bench.json"
EXTRA = {"infotaxis_sa": ("Space-aware infotaxis", "#E69F00", (6, 2, 1.5, 2), 1.5),     # Okabe-Ito orange, dash-dot
         "nested_search": ("Nested survey", "#56B4E9", (3, 1.5), 1.5)}                 # Okabe-Ito sky blue, short dashes
# (panel key, scope of the JSON, sub-caption)
PANELS = [("a", "deep", "Deep water: ATL3, NE Pacific and Indian Ocean"),
          ("b", "grand_banks", "Sand shelf: Grand Banks"),
          ("c", "gravel", "Gravel shelves: Celtic Sea and North-west Australia"),
          ("d", "shallow", "Shallow seas: North Sea, Persian Gulf and Yellow Sea")]
POLICY_SET = "pol"             # paper_bench.py: every multi-site policy (Stages 2, 3, 4A and 4B, every seed)
BAND_PCT = (5.0, 95.0)
# 1 Dec 2026 (colour audit): the walk's colour and dashes, the patterns' grey and the stage colours come from cur5_common.py
SHADE = "#ECECEC"
# 19 Dec 2026 (independent review, Fig. 7: four policy curves overlap, no uncertainty band): a band from the lowest to the
# highest of all multi-site policies (every stage, every seed) behind the four stage means
POLICY_BAND = False     # 20 Dec 2026: the "Range over policies" band and its legend entry removed
BAND_COLOR = "#DADADA"
SHADE_HOURS = False   # 7 Dec 2026: no shading of the last 24 h
DIRECT_TRANSIT = True          # the direct transit with the source position known, as a thin black line
LEGEND_PANEL = "c"             # the gravel-shelf panel: its upper left is empty
# 5 Dec 2026: places tried, in order, for the legend of the two published methods
EXTRA_LEGEND_PANELS = [("c", "lower right", 0.79)]   # left of the shaded hours and their label (checked in assert_clear)
# label, colour, dashes, line width 1 Dec 2026: one curve per stage, the mean over its five seeds, in the stage colours
# of Fig. "sitedep", "benchmark markers" and "compute" (ARM_STYLE)
from cur5_common import ARM_STYLE, path_label  # noqa: E402
# 6 Dec 2026: the legend names the training path of each policy (cur5_common.path_label: Stage 3B was Stage 4A, Stage 2B
# was Stage 4B); the arm keys of the JSON are unchanged
STAGE_CURVES = [(arm, path_label(key), ARM_STYLE[key]["color"], "-") for arm, key in (("s2", "S2"), ("s3", "S3"), ("s4a", "S4a"), ("s4b", "S4b"))]
# 6 Dec 2026: the four paths do not fit a legend inside a panel (the longest is 1.4 in at 8 pt), so they form one row
# above the panels, saved as its own strip paper_bench_legend.pdf and included above the subfigures
STAGE_LEGEND_STRIP_H = 0.24    # height of that strip (in)
# 6 Dec 2026: the shaded hours carry no label; the caption says what they are (the battery depletion risk input o_b
# ramps from 1 to 0, eq. obs_battery; no reward term changes there). A string here draws it again inside the shading of
# LEGEND_PANEL.
SHADE_LABEL = None
REF = {
    "spiral": ("Spiral", PATTERN_GREY, PATTERN_STYLE["spiral"]["ls"], 1.5),
    "lawnmower": ("Lawnmower", PATTERN_GREY, PATTERN_STYLE["lawnmower"]["ls"], 1.3),
    "crw": ("Correlated random walk", CRW_COLOR, CRW_DASH, 1.3),
    "oracle": ("Direct transit", TRANSIT_COLOR, "-", 0.9),     # 1 Dec 2026: drawn; the caption says the source position is known
}


def fresh() -> dict:
    """--refresh only: paper_bench.py is run if a record is newer than the JSON or the policy list differs."""
    import paper_bench as PB
    import paper_records as R
    stale = not DATA.exists()
    if not stale:
        d = json.loads(DATA.read_text())
        have = {lab: r["final"] for lab, r in d["records"].items() if r["kind"] == "policy"}
        now = {p["label"]: bool(p["final"]) for p in R.policies()}
        newest = max([Path(p["path"]).stat().st_mtime for p in R.policies()] + [Path(PB.__file__).stat().st_mtime])
        stale = have != now or newest > DATA.stat().st_mtime
    if stale:
        print("  output/paper_bench.json is missing or older than a record: running paper_bench.py")
        PB.main()
    return json.loads(DATA.read_text())


def policy_curves(d: dict, sc: str) -> np.ndarray:
    """Capture rate against step of every multi-site policy in one site group, one row per policy."""
    labels = d["stages"][POLICY_SET]["labels"]
    assert len(labels) == d["stages"][POLICY_SET]["n"] and len(set(labels)) == len(labels), "policy list of the JSON"
    A = np.array([d["curves"][sc]["policies"][lab] for lab in labels], dtype=float)
    stored = d["stages"][POLICY_SET]["scopes"][sc]["capture_pct"]["mean"]       # the analysis of paper_bench.py
    assert abs(A[:, -1].mean() - stored) < 1e-3, f"{sc}: mean at the last step {A[:, -1].mean():.4f} is not the stored {stored:.4f}"  # stored value is rounded
    return A


def assert_clear(fig, ax, legend, curves: list[np.ndarray], hours: np.ndarray, texts=()) -> None:
    """No drawn curve passes under a legend row or a text of the panel (each row on its own: the legend is frameless)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r) for t in legend.get_texts()] + [h.get_window_extent(r) for h in legend.legend_handles]
    pad = 2.0 * fig.dpi / 72.0                                    # 2 pt of air around every row
    for t in texts:                                               # 5 Dec 2026: no legend row over a text of the panel
        tb = t.get_window_extent(r)
        for lb in list(boxes):
            assert lb.x1 + pad < tb.x0 or lb.x0 - pad > tb.x1 or lb.y1 + pad < tb.y0 or lb.y0 - pad > tb.y1, "a legend row covers a text of the panel"
    boxes += [t.get_window_extent(r) for t in texts]
    for y in curves:
        xy = ax.transData.transform(np.column_stack([hours, np.asarray(y, dtype=float)]))
        for b in boxes:
            hit = (xy[:, 0] > b.x0 - pad) & (xy[:, 0] < b.x1 + pad) & (xy[:, 1] > b.y0 - pad) & (xy[:, 1] < b.y1 + pad)
            assert not hit.any(), "a curve passes under the legend or the label of the shaded hours: move it (LEGEND_PANEL) or shorten it"


def main() -> int:
    apply_style()
    plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})  # 1 Dec 2026: all text at least 8 pt
    d = fresh() if "--refresh" in sys.argv[1:] else json.loads(DATA.read_text())
    hours = np.arange(d["limit_steps"] + 1) * d["step_s"] / 3600.0
    limit_h = float(hours[-1])
    rise_h = d["first_step_in_last_24h"] * d["step_s"] / 3600.0   # the battery depletion risk rises from here (96 h of 120 h)
    n_pol = d["stages"][POLICY_SET]["n"]
    extra = json.loads(EXTRA_DATA.read_text())
    assert all(m in extra["available"] for m in EXTRA), "paper_extra_bench.json lacks a drawn method"

    # layout (in): two rows of two panels; axis titles on the outer panels only
    W = TEXT_WIDTH_IN
    left, gap, right = 0.50, 0.20, 0.10   # 1 Dec 2026: right 0.06 -> 0.10, room for the 8 pt "120"
    ax_w = (W - left - gap - right) / 2.0
    ax_h, top, between, bottom = 1.72, 0.07 + STAGE_LEGEND_STRIP_H, 0.34, 0.40
    H = top + ax_h + between + ax_h + bottom
    fig = plt.figure(figsize=(W, H))
    axes, drawn, numbers = {}, {}, {}
    for k, (key, sc, _) in enumerate(PANELS):
        r, c = divmod(k, 2)
        x0 = left + c * (ax_w + gap)
        y0 = H - top - ax_h - r * (ax_h + between)
        ax = fig.add_axes([x0 / W, y0 / H, ax_w / W, ax_h / H])
        cv = d["curves"][sc]
        A = policy_curves(d, sc)
        mean, lo, hi = A.mean(axis=0), np.percentile(A, BAND_PCT[0], axis=0), np.percentile(A, BAND_PCT[1], axis=0)
        stage_mean = {}
        for arm, _, _, _ in STAGE_CURVES:
            labs = d["stages"][arm]["labels"]
            assert len(labs) == 5, (arm, labs)
            stage_mean[arm] = np.array([d["curves"][sc]["policies"][lab] for lab in labs], dtype=float).mean(axis=0)
        if SHADE_HOURS:
            ax.axvspan(rise_h, limit_h, color=SHADE, lw=0, zorder=0)
        curves = []
        if POLICY_BAND:      # 19 Dec 2026 (independent review, Fig. 7: no uncertainty band): lowest to highest policy
            ax.fill_between(hours, A.min(axis=0), A.max(axis=0), color=BAND_COLOR, lw=0, zorder=1)
        if DIRECT_TRANSIT:
            ax.plot(hours, cv["methods"]["oracle"], color=REF["oracle"][1], ls=REF["oracle"][2], lw=REF["oracle"][3], zorder=2)
            curves.append(np.asarray(cv["methods"]["oracle"]))
        for m in ("crw", "lawnmower", "spiral"):
            _, col, ls, lw = REF[m]
            ax.plot(hours, cv["methods"][m], color=col, ls=ls, lw=lw, zorder=3)
            curves.append(np.asarray(cv["methods"][m]))
        for m, (_, col, ls, lw) in EXTRA.items():
            y = np.asarray(extra["curves"][sc]["methods"][m], dtype=float)
            stored = extra["records"][m]["scopes"][sc]["capture_pct"]
            assert abs(y[-1] - stored) < 0.05, f"{sc} {m}: curve ends at {y[-1]:.2f}, stored {stored:.2f}"
            ax.plot(hours, y, color=col, ls=(0, ls), lw=lw, zorder=4)
            curves.append(y)
        for arm, _, col, ls in STAGE_CURVES:
            ax.plot(hours, stage_mean[arm], color=col, ls=ls, lw=1.6, zorder=5, solid_capstyle="round")
            curves.append(stage_mean[arm])
        ax.set_xlim(0, limit_h)
        ax.set_ylim(0, 103)
        ax.set_xticks(np.arange(0.0, limit_h + 1.0, 24.0))
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if r == 1:
            ax.set_xlabel("Elapsed time (h)")
        if c == 0:
            ax.set_ylabel("Benchmark success rate (%)")
        else:
            ax.tick_params(labelleft=False)
        axes[key], drawn[key] = ax, curves
        at = lambda h: int(np.searchsorted(hours, h))  # noqa: E731
        numbers[sc] = {f"{int(h)}h": {"policies_mean": round(float(mean[at(h)]), 1), "policies_p5": round(float(lo[at(h)]), 1),
                                      "policies_p95": round(float(hi[at(h)]), 1),
                                      **{m: round(float(cv["methods"][m][at(h)]), 1) for m in ("spiral", "lawnmower", "crw")},
                                      **{m: round(float(extra["curves"][sc]["methods"][m][at(h)]), 1) for m in EXTRA}}
                       for h in (24.0, rise_h, limit_h)}

    # 1 Dec 2026: its rise crosses the upper left corner of every panel, so the legend is split between the empty lower
    # right of the deep-water panel (policies, direct transit) and of the sand-shelf panel (the walk and the two
    # patterns); each takes the first anchor at which no curve passes under any of its rows
    line = lambda m: Line2D([], [], color=REF[m][1], ls=REF[m][2], lw=REF[m][3])  # noqa: E731
    stg = [Line2D([], [], color=col, ls=ls, lw=1.6) for _, _, col, ls in STAGE_CURVES]
    xline = lambda m: Line2D([], [], color=EXTRA[m][1], ls=(0, EXTRA[m][2]), lw=EXTRA[m][3])  # noqa: E731
    # 6 Dec 2026: the training paths in a strip above the panels; inside the panels the direct transit with the two
    # published methods (deep-water panel) and the walk with the two patterns (sand-shelf panel)
    stg_labels = [name for _, name, _, _ in STAGE_CURVES]
    if POLICY_BAND:
        stg = stg + [Patch(facecolor=BAND_COLOR, edgecolor="none")]
        stg_labels = stg_labels + ["Range over policies"]
    strip = fig.legend(stg, stg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.02 / H), ncol=len(stg),
                       frameon=False, handlelength=1.6 if POLICY_BAND else 2.0, handletextpad=0.4 if POLICY_BAND else 0.5, columnspacing=0.9 if POLICY_BAND else 1.4, borderaxespad=0.0, borderpad=0.1)
    groups = [([("a", "lower right", 1.0)] + EXTRA_LEGEND_PANELS, [line("oracle")] + [xline(m) for m in EXTRA], [REF["oracle"][0]] + [EXTRA[m][0] for m in EXTRA]),
              ("b", [line(m) for m in ("crw", "lawnmower", "spiral")], [REF[m][0] for m in ("crw", "lawnmower", "spiral")])]
    lx = axes[LEGEND_PANEL]
    # 1 Dec 2026: the label uses the same term. 6 Dec 2026: not drawn (SHADE_LABEL = None); the caption explains the
    # shading.
    note = (lx.text(0.5 * (rise_h + limit_h), 4.0, SHADE_LABEL, ha="center", va="bottom", color=MUTED, linespacing=1.05, zorder=6)
            if SHADE_LABEL else None)
    legs = []
    for keys, hs, labels in groups:
        # 5 Dec 2026: a group may name several (panel, corner) places; the first clear one is taken
        places = [(keys, "lower right", 1.0)] if isinstance(keys, str) else keys
        done = False
        for key, loc, x_anchor in places:
            ax = axes[key]
            for y_anchor in (0.0, 0.02, 0.04, 0.06) if loc.startswith("lower") else (1.0, 0.98, 0.96, 0.94):
                leg = ax.legend(hs, labels, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, loc=loc, bbox_to_anchor=(x_anchor, y_anchor),
                                frameon=False, handlelength=2.6, handletextpad=0.6, labelspacing=0.32, borderaxespad=0.25, borderpad=0.2)
                try:
                    assert_clear(fig, ax, leg, drawn[key], hours, texts=(note,) if key == LEGEND_PANEL and note is not None else ())
                    print(f"  legend in panel {key}, {loc}, at height {y_anchor:.2f}")
                    done = True
                    break
                except AssertionError:
                    leg.remove()
            if done:
                break
        if not done:
            raise AssertionError(f"no clear place for the legend {labels}")
        legs.append((ax, leg, key))

    save(fig, NAME, exts=("pdf", "png"))
    for ax, leg, key in legs:
        assert_clear(fig, ax, leg, drawn[key], hours)
    fig.canvas.draw()
    r_ = fig.canvas.get_renderer()                                # the strip sits above every panel and inside the page
    sb = strip.get_window_extent(r_)
    print("STRIP", sb, fig.bbox, max(axes[k].get_tightbbox(r_).y1 for k in ("a", "b")))
    assert sb.y0 > max(axes[k].get_tightbbox(r_).y1 for k in ("a", "b")) and sb.y1 <= fig.bbox.y1 and sb.width <= fig.bbox.width, "the legend strip"
    sizes = save_panels(fig, [(key, [axes[key]]) for key, _, _ in PANELS] + [("legend", [strip])], NAME)
    for row in (PANELS[:2], PANELS[2:]):
        total = sum(sizes[k][0] for k, _, _ in row)
        print(f"  row {row[0][0]}, {row[1][0]}: panel widths sum to {total:.3f} in of {TEXT_WIDTH_IN:.3f} in")
        assert total <= TEXT_WIDTH_IN - 0.02, "the two panels of a row do not fit on one line"

    lines = ["% generated by experiments/paper_c/figures/fig_paper_bench.py; do not edit",
             "% 6 Dec 2026: the training paths of the policies, one strip above the four panels",
             f"\\includegraphics{{figures/generated/{NAME}_legend.pdf}}", "", "\\smallskip"]
    for i, (key, _, cap) in enumerate(PANELS):
        end = "\\hfill" if i % 2 == 0 else ""
        lines.append(f"\\begin{{subfigure}}[t]{{{sizes[key][0]:.2f}in}}\\centering\\includegraphics{{figures/generated/{NAME}_{key}.pdf}}"
                     f"\\caption{{{cap}.}}\\label{{fig:benchmark_{key}}}\\end{{subfigure}}{end}")
        if i == 1:
            lines += ["", "\\smallskip"]
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex")
    # the summary panels e to h are no longer part of the figure: main.tex still \inputs this file, which now adds nothing
    (OUT / f"{NAME}_summary_panels.tex").write_text(
        "% generated by experiments/paper_c/figures/fig_paper_bench.py; do not edit\n"
        "% 26 Nov 2026: panels e to h of Fig. benchmark are no longer drawn (every value is a cell of Table benchmark).\n"
        "% fig_paper_bench_summary.py --draw writes the four panels again.\n")
    print("wrote", OUT / f"{NAME}_summary_panels.tex", "(comment only)")
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({
        "source": str(DATA), "policies": n_pol, "policy_labels": d["stages"][POLICY_SET]["labels"],
        "band_percentiles": list(BAND_PCT), "battery_depletion_risk_rises_h": rise_h, "limit_h": limit_h, "drawn": numbers}, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_numbers.json")
    print(f"  {n_pol} multi-site policies; shaded from {rise_h:.0f} h to {limit_h:.0f} h")
    for sc, v in numbers.items():
        e = v[f"{int(limit_h)}h"]
        print(f"  {sc:12s} at {limit_h:.0f} h: policies {e['policies_mean']} [{e['policies_p5']}, {e['policies_p95']}], spiral {e['spiral']}, "
              f"lawnmower {e['lawnmower']}, correlated random walk {e['crw']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
