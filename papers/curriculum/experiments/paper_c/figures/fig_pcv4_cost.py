"""Computational cost and training of the PCv4 curriculum against the Single-Stage Baseline (Paper C, main text; 3 Nov 2026).

(a) Benchmark success pooled over the nine sites (n = 900 per point, Wilson 95 %) against cumulative wall-clock training
    hours: the curriculum at the end of each stage (S3, C1, C2, C3, C4lag; the reused spherical stages at their nominal
    clock, shaded) and the Single-Stage Baseline's checkpoints, with the equal-clock line. This is the data of
    fig_pcv4_clock.py panel (a), read through the same functions (pcv4_numbers.build(), select_seeds, pooled,
    stage_clock); the Single-Stage run's own gate success (a different yardstick) is left to that supplementary figure.
    Added: one horizontal reference line per complete classical search pattern, which needs no training, from
    experiments/paper_c/output/baselines_numbers.json (blind tracks scored on the same 900 benchmark episodes). Patterns
    with the same rate share one line; "lawnmower_gradient" joins automatically once it is complete.
(b) Training capture share (share of the last 100 training episodes ending in capture) against cumulative steps for
    every curriculum stage, shaded by propagation setting, as fig_pcv4_learning.py panel (b) without the control arms.
(c) The same in the Range-dependent setting only: the curriculum continuing from Multi-Site Flat (C3, C4lag) against
    the Single-Stage Baseline from scratch, against steps in that setting, as fig_pcv4_learning.py panel (d) without
    the control arms.

Writes figures/generated/pcv4_cost.{pdf,png} and pcv4_cost_numbers.json (every plotted value with its source file).
Plotting only: no training or evaluation is run here. Subfigures: the three titles keep their text without the
letter, and style.save_panels writes pcv4_cost_{a,b,c}.{pdf,png} and the legend row, which serves all three panels,
as the strip pcv4_cost_legend.{pdf,png}. Abbreviation spelled out: the equal-clock difference reads "+39 points"
(was "+39 pp").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I
import fig_pcv4_clock as fc  # noqa: E402  (panel (a) data handling)
import fig_pcv4_learning as fl  # noqa: E402  (panels (b), (c) data handling)
from style import DIRECT_COLOR, INK, MUTED, OUT, PAPER_C, REPO, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

sys.path.insert(0, str(PAPER_C))
from pcv4_macros import STAGE_NAME, display_code  # noqa: E402  (codes shown: P1-P7; 4 Nov 2026)

pn = fc.pn
BASELINES_JSON = PAPER_C / "output" / "baselines_numbers.json"
FIG_H_IN = 4.0
#: classical search patterns in display order, with a line style each (the label carries the name as well)
PATTERNS = ["lawnmower", "spiral", "lawnmower_gradient", "expanding_square", "crw", "random"]
#: one fixed style per pattern (a merged line takes its first member's), so a newly complete pattern changes no other line
PATTERN_STYLE = {"lawnmower": "-", "spiral": "-", "expanding_square": (0, (5.0, 2.0)), "crw": (0, (6.0, 1.6, 1.0, 1.6)),
                 "random": (0, (1.0, 1.4)), "lawnmower_gradient": (0, (8.0, 1.6, 1.0, 1.6, 1.0, 1.6))}
SPARE_STYLES = [(0, (2.5, 1.5)), (0, (10.0, 3.0)), (0, (3.0, 1.0, 3.0, 3.0))]
PATTERN_COLOR = "0.45"
PATTERN_TEXT = "0.30"
LABEL_BOX = dict(boxstyle="square,pad=0.08", fc="white", ec="none")  # hides grid lines behind a pattern label
PCT = "\u2009%"  # thin space before the percent sign, as \,\% in the text
YTOP = 1.045  # headroom so the 100 % reference line shows below the top spine; ticks stop at 100
#: fig_pcv4_clock.LABEL_OFFSET, with S3 nearer its point: the axis runs further right here, so the spherical band is narrower
LABEL_OFFSET = {**fc.LABEL_OFFSET, "S3": (-3, 5, "right", "bottom")}
#: (b) stage-code nudges (millions of steps) so the adjacent C3 and C4lag codes keep a gap at this width
CODE_NUDGE = {"C3": -2.0, "C4lag": 1.0}


def rel(p) -> str:
    p = Path(p)
    for cand, root in ((p, REPO), (p.resolve(), REPO.resolve())):  # results/ may be a symlink: try the path as built first
        try:
            return str(cand.relative_to(root))
        except ValueError:
            continue
    return str(p)


def r6(x):
    return None if x is None else round(float(x), 6)


# ───────────────────────────── pattern reference lines ─────────────────────────────
def pattern_lines() -> list[dict]:
    """One record per drawn line: complete patterns pooled over all nine sites, equal rates merged into one line."""
    raw = json.loads(BASELINES_JSON.read_text())["baselines"]
    ids = [k for k in PATTERNS if k in raw] + sorted(k for k in raw if k not in PATTERNS)
    lines: list[dict] = []
    for pid in ids:
        b = raw[pid]
        g = (b.get("groups") or {}).get("all")
        if not b.get("complete") or not g or g.get("complete") is False:
            continue
        rec = {"id": pid, "name": b["name"], "mode": b.get("mode"), "n": g["n"], "successes": g["successes"], "p": g["p"],
               "wilson_lo": g.get("wilson_lo"), "wilson_hi": g.get("wilson_hi")}
        same = next((ln for ln in lines if ln["successes"] == rec["successes"] and ln["n"] == rec["n"]), None)
        if same is not None:
            same["members"].append(rec)
        else:
            lines.append({"p": rec["p"], "n": rec["n"], "successes": rec["successes"], "members": [rec]})
    for i, ln in enumerate(lines):
        names = [m["name"] for m in ln["members"]]
        names = [names[0]] + [nm[0].lower() + nm[1:] for nm in names[1:]]
        ln["ids"] = [m["id"] for m in ln["members"]]
        ln["label"] = (", ".join(names) + (" (no training)" if i == 0 else "") + f": {100 * ln['p']:.0f}{PCT}")
        ln["linestyle"] = PATTERN_STYLE.get(ln["ids"][0], SPARE_STYLES[i % len(SPARE_STYLES)])
    return lines


def place_pattern_labels(ax, lines, avoid_boxes) -> list:
    """Right-aligned labels at the right edge, above each line (below for the top line or on a clash). Returns the texts."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    texts, taken = [], []
    for ln in sorted(lines, key=lambda d: -d["p"]):
        for where in (("below",) if ln["p"] >= 0.995 else ("above", "below")):
            dy, va = (2.0, "bottom") if where == "above" else (-2.0, "top")
            t = ax.annotate(ln["label"], (1.0, ln["p"]), xycoords=("axes fraction", "data"), xytext=(-3, dy), textcoords="offset points",
                            ha="right", va=va, fontsize=8, color=PATTERN_TEXT, zorder=6, bbox=LABEL_BOX)
            bb = t.get_window_extent(r)
            if not any(bb.overlaps(o) for o in taken + avoid_boxes):
                break
            t.remove()
            t = None
        if t is None:  # nothing free: keep it above and let save() report the clash
            t = ax.annotate(ln["label"], (1.0, ln["p"]), xycoords=("axes fraction", "data"), xytext=(-3, 2), textcoords="offset points",
                            ha="right", va="bottom", fontsize=8, color=PATTERN_TEXT, zorder=6, bbox=LABEL_BOX)
            where = "above (clash)"
        ln["label_position"] = where
        taken.append(t.get_window_extent(r))
        texts.append(t)
    return texts


# ───────────────────────────── panel (a) ─────────────────────────────
def panel_a(ax, num, seeds, clock, direct, lines) -> dict:
    out: dict = {"curriculum": [], "single_stage_checkpoints": [], "pattern_lines": []}
    ax.grid(True, alpha=0.3, lw=0.5)
    ax.set_ylim(0, YTOP)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_yticklabels(["0", "20", "40", "60", "80", "100"])
    ax.set_ylabel("Benchmark success (%)")
    ax.set_xlabel("Cumulative wall-clock training time (h)")
    if "S3" in clock:  # the reused spherical stages are a nominal clock
        ax.axvspan(0, clock["S3"], color="0.92", lw=0, zorder=0)
    cells = {(c["seed"], c["tag"], c["site"]): c["file"] for c in num["cells"]}
    stage_rec = {s["tag"]: s for s in num["stages"] if s["seed"] == seeds[0]}

    # curriculum at the end of each stage (fig_pcv4_clock.draw, group "all")
    xs, ys, lo, hi = [], [], [], []
    for tag in fc.CLOCK_STAGES:
        p = fc.pooled(num, seeds, tag, "all")
        if p is None or tag not in clock:
            continue
        xs.append(clock[tag]); ys.append(p[0]); lo.append(p[0] - p[1]); hi.append(p[2] - p[0])
        dx, dy, ha, va = LABEL_OFFSET[tag]
        ax.annotate(display_code(tag), (clock[tag], p[0]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8, color=INK, zorder=7)
        st = stage_rec.get(tag, {})
        out["curriculum"].append({
            "tag": tag, "name": STAGE_NAME.get(tag, tag), "clock_end_h": r6(clock[tag]), "success": r6(p[0]), "wilson_lo": r6(p[1]),
            "wilson_hi": r6(p[2]), "n": p[3], "seeds": seeds,
            "clock_source": st.get("hours_source"), "stage_dir": st.get("stage_dir"),
            "cells": [cells[(s, tag, site)] for s in seeds for site in pn.SITE_ORDER if (s, tag, site) in cells],
        })
    ax.errorbar(xs, ys, yerr=[lo, hi], color=INK, lw=1.5, marker="o", ms=5.0, mec="white", mew=0.6, capsize=2, elinewidth=0.8, zorder=5)

    # Single-Stage Baseline checkpoints at steps / measured rate
    dxs, dys, dlo, dhi = [], [], [], []
    for ck in direct.get("checkpoints", []) if direct.get("available") else []:
        p = fc.pooled(num, seeds, ck["tag"], "all")
        if p is None:
            continue
        dxs.append(ck["clock_h_design"]); dys.append(p[0]); dlo.append(p[0] - p[1]); dhi.append(p[2] - p[0])
        out["single_stage_checkpoints"].append({
            "tag": ck["tag"], "name": STAGE_NAME.get(ck["tag"], ck["tag"]), "steps": ck["steps"], "clock_h": r6(ck["clock_h_design"]),
            "success": r6(p[0]), "wilson_lo": r6(p[1]), "wilson_hi": r6(p[2]), "n": p[3], "seeds": seeds,
            "clock_source": f"steps / {direct['rate_steps_per_s']:.2f} steps/s (timesteps_used / elapsed_hours of "
                            f"experiments/paper_b/results/v32/pcv4_direct/seed_{seeds[0]}/results_summary.json and stage_state.json)",
            "cells": [cells[(s, ck["tag"], site)] for s in seeds for site in pn.SITE_ORDER if (s, ck["tag"], site) in cells],
        })
    if dxs:
        ax.errorbar(dxs, dys, yerr=[dlo, dhi], color=DIRECT_COLOR, lw=1.5, ls="--", marker="s", ms=5.0, mec="white", mew=0.6, capsize=2,
                    elinewidth=0.8, zorder=5)

    # equal clock and the difference there
    equal_h = clock.get("C4lag")
    if equal_h is not None:
        ax.axvline(equal_h, color=MUTED, lw=0.8, ls="--", zorder=2)
        d_tag = pn.CLOCK_MATCHES.get("C4lag", "D18M")
        d18, c4 = fc.pooled(num, seeds, d_tag, "all"), fc.pooled(num, seeds, "C4lag", "all")
        if d18 and c4:
            ax.annotate("", xy=(equal_h + 2.0, d18[0]), xytext=(equal_h + 2.0, c4[0]),
                        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0), zorder=4)
            ax.text(equal_h + 2.8, 0.5 * (d18[0] + c4[0]), f"{100 * (c4[0] - d18[0]):+.0f} points", ha="left", va="center", fontsize=8, color=INK)
            out["equal_clock"] = {"clock_h": r6(equal_h), "curriculum_tag": "C4lag", "single_stage_tag": d_tag,
                                  "difference_pp": r6(100 * (c4[0] - d18[0]))}

    # pattern reference lines (thin grey, one style each), below the data
    for ln in lines:
        ax.axhline(ln["p"], color=PATTERN_COLOR, lw=0.8, ls=ln["linestyle"], zorder=1.5)

    # free vertical gap above 50 % for the in-band and equal-clock texts
    levels = sorted({0.5, 1.0} | {ln["p"] for ln in lines if 0.5 <= ln["p"] <= 1.0})
    gap = max(zip(levels[:-1], levels[1:]), key=lambda ab: ab[1] - ab[0])
    gap_mid = 0.5 * (gap[0] + gap[1])
    if "S3" in clock:
        ax.text(clock["S3"] / 2, gap_mid, f"{display_code('S1')}–{display_code('S3')} nominal", rotation=90, ha="center", va="center", fontsize=8, color=MUTED, zorder=4,
                bbox=dict(boxstyle="square,pad=0.05", fc="0.92", ec="none"))
    if equal_h is not None:
        ax.text(equal_h + 0.6, gap_mid, f"equal clock\n{equal_h:.1f} h", ha="left", va="center", fontsize=8, color=MUTED, zorder=4)

    # x range: the data, then room on the right for the pattern labels clear of the last checkpoint
    xdata = max([50.0] + dxs + list(clock.values()))
    fig = ax.figure
    r = fig.canvas.get_renderer()
    pts = [(x, y - l, y + h) for x, y, l, h in zip(xs + dxs, ys + dys, lo + dlo, hi + dhi)]
    xr = xdata * 1.02
    for _ in range(40):
        ax.set_xlim(0, xr)
        fig.canvas.draw()
        boxes = []
        k = fig.dpi / 72.0
        for x, y0, y1 in pts:  # marker (2.5 pt radius) and error bar of each point, padded by 1.5 pt
            (px, py0), (_, py1) = ax.transData.transform([(x, y0), (x, y1)])
            boxes.append(Bbox([[px - 4 * k, py0 - 1.5 * k], [px + 4 * k, py1 + 1.5 * k]]))
        texts = place_pattern_labels(ax, lines, boxes)
        if all(ln["label_position"] != "above (clash)" for ln in lines):
            break
        for t in texts:
            t.remove()
        xr += 0.5
    ax.set_xticks([t for t in range(0, int(xr) + 1, 10)])
    out["xlim_h"] = [0, r6(xr)]
    for ln in lines:
        out["pattern_lines"].append({
            "ids": ln["ids"], "label": ln["label"], "success": r6(ln["p"]), "n": ln["n"], "successes": ln["successes"],
            "linestyle": str(ln["linestyle"]), "label_position": ln["label_position"],
            "members": [{k: (r6(v) if isinstance(v, float) else v) for k, v in m.items()} for m in ln["members"]],
            "source": rel(BASELINES_JSON) + ' ["baselines"][id]["groups"]["all"]',
        })

    # top axis: the Single-Stage Baseline's steps at its measured rate
    rate = direct.get("rate_steps_per_s")
    if rate and direct.get("checkpoints"):
        sec = ax.secondary_xaxis("top", functions=(lambda h, r=rate: h * 3600.0 * r / 1e6, lambda m, r=rate: m * 1e6 / (3600.0 * r)))
        sec.set_xticks([round(c["steps"] / 1e6) for c in direct["checkpoints"]])
        sec.set_xlabel("Single-Stage Baseline steps (millions)", labelpad=3)
        out["top_axis"] = {"rate_steps_per_s": r6(rate), "ticks_millions": [round(c["steps"] / 1e6) for c in direct["checkpoints"]]}
    if "S3" in clock:
        out["spherical_band_h"] = [0, r6(clock["S3"])]
    return out


# ───────────────────────────── panels (b), (c) ─────────────────────────────
def series(x, y, nd=4):
    return {"x_millions": [round(float(v), 6) for v in x], "capture_pct": [round(float(v), nd) for v in y]}


def panel_b(ax, data) -> dict:
    out: dict = {"stages": {}}
    bounds = []
    for tag, d, kind in fl.CURRICULUM:
        st = data[tag]["gate"]["state"]
        g1 = st.get("final_global_timesteps", 0)
        g0 = g1 - st.get("timesteps_used", 0)
        bounds.append((tag, kind, g0 / 1e6, g1 / 1e6))
    for tag, kind, x0, x1 in bounds:
        ax.axvspan(x0, x1, color=fl.SET_COLOR[kind], alpha=0.07, lw=0)
        ax.axvline(x0, color=MUTED, lw=0.4, alpha=0.6)
    for tag, kind, x0, x1 in bounds:
        if tag in ("S1", "S2"):
            continue
        ax.text(0.5 * (x0 + x1) + CODE_NUDGE.get(tag, 0.0), 102, display_code(tag), ha="center", va="bottom", fontsize=8, color=fl.SET_COLOR[kind], clip_on=False)
    s2_end = next(b[3] for b in bounds if b[0] == "S2")
    ax.text(0.5 * s2_end, 102, f"{display_code('S1')}, {display_code('S2')}", ha="center", va="bottom", fontsize=8, color=fl.SET_COLOR["sph"], clip_on=False)
    for tag, d, kind in fl.CURRICULUM:
        r = data[tag]["roll"]
        ax.plot(r["g"] / 1e6, r["cap"] * 100, color=fl.SET_COLOR[kind], lw=0.8)
        out["stages"][tag] = {"name": STAGE_NAME.get(tag, tag), "setting": fl.SET_LABEL[kind],
                              "start_millions": r6(next(b[2] for b in bounds if b[0] == tag)), "end_millions": r6(next(b[3] for b in bounds if b[0] == tag)),
                              "source": rel(d / "rollout_history.csv") + " (global_step, frac_positive)",
                              "bounds_source": rel(d / "stage_state.json") + " (final_global_timesteps, timesteps_used)",
                              **series(r["g"] / 1e6, r["cap"] * 100)}
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(0, max(b[3] for b in bounds) * 1.01)
    ax.set_ylabel("Training captures (%)")
    ax.set_xlabel("Cumulative training steps (millions)", labelpad=2)
    return out


def panel_c(ax, data) -> dict:
    c3_start = data["C3"]["roll"]["g"][0] - data["C3"]["roll"]["s"][0]
    rb = data["Single-Stage"]["roll"]
    out: dict = {"curriculum_from_C2": {}, "single_stage": {}}
    for tag in ("C3", "C4lag"):
        r = data[tag]["roll"]
        x = (r["g"] - c3_start) / 1e6
        ax.plot(x, r["cap"] * 100, color=fl.SET_COLOR["rd"], lw=0.8)
        d = next(dd for t, dd, _ in fl.CURRICULUM if t == tag)
        out["curriculum_from_C2"][tag] = {"name": STAGE_NAME.get(tag, tag),
                                          "source": rel(d / "rollout_history.csv") + " (global_step minus the C3 start, frac_positive)",
                                          **series(x, r["cap"] * 100)}
    ax.plot(rb["s"] / 1e6, rb["cap"] * 100, color=DIRECT_COLOR, lw=0.8)
    out["single_stage"] = {"name": "Single-Stage Baseline", "source": rel(fl.BASELINE[1] / "rollout_history.csv") + " (stage_step, frac_positive)",
                           **series(rb["s"] / 1e6, rb["cap"] * 100)}
    out["c3_start_global_step"] = float(c3_start)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(0, max(rb["s"]) / 1e6 * 1.01)
    ax.set_ylabel("Training captures (%)")
    ax.set_xlabel("Steps in the Range-dependent setting (millions)", labelpad=2)
    # direct labels: the curriculum's above its curve (max 83 %), the baseline's in the gap above its curve (max 24 %)
    ax.text(0.985, 0.975, "Curriculum, continuing from Multi-Site Flat", transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color=fl.SET_COLOR["rd"])
    ax.text(0.985, 0.275, "Single-Stage Baseline, from scratch", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=DIRECT_COLOR)
    # summary values (fl.window_mean, as pcv4_learning_numbers.json)
    rd_x = np.concatenate([(data[t]["roll"]["g"] - c3_start) for t in ("C3", "C4lag")])
    rd_c = np.concatenate([data[t]["roll"]["cap"] for t in ("C3", "C4lag")])
    summ = {}
    for m in (1, 10, 20):
        summ[f"curriculum_capture_{m}M"] = r6(fl.window_mean(rd_x, rd_c, (m - 0.5) * 1e6, (m + 0.5) * 1e6))
        summ[f"baseline_capture_{m}M"] = r6(fl.window_mean(rb["s"], rb["cap"], (m - 0.5) * 1e6, (m + 0.5) * 1e6))
    summ["baseline_capture_max_full_window"] = r6(rb["cap"][rb["full"]].max())
    summ["baseline_capture_last_1M"] = r6(fl.window_mean(rb["s"], rb["cap"], rb["s"].max() - 1e6, rb["s"].max(), rb["full"]))
    out["summary_fractions"] = summ
    return out


def ax_in(fig, l, b, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, b / H, w / W, h / H])


def main() -> None:
    apply_style()
    num = pn.build()
    seeds = fc.select_seeds(num)
    if not seeds:
        raise SystemExit("no high-fidelity cells found")
    if seeds != [fl.SEED]:
        print(f"  note: panel (a) pools seeds {seeds}; panels (b), (c) show seed {fl.SEED}'s training")
    clock = fc.stage_clock(num, seeds[0])
    direct = num["direct"].get(str(seeds[0]), {})
    lines = pattern_lines()
    data = {tag: {"gate": fl.gate(d), "roll": fl.rollouts(d), "kind": kind} for tag, d, kind in fl.CURRICULUM + [fl.BASELINE]}

    # Designed at the printed width (figure*, natural size). Inches: legend row on top; (a) left with its top step axis;
    # (b) above (c) on the right, (b) carrying the stage codes above its frame.
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, FIG_H_IN))
    ax_a = ax_in(fig, 0.44, 0.40, 3.66, 2.83)
    ax_b = ax_in(fig, 4.62, 2.12, 2.46, 1.17)
    ax_c = ax_in(fig, 4.62, 0.40, 2.46, 1.17)
    for a in (ax_b, ax_c):
        a.grid(True, alpha=0.3, lw=0.5)

    nums = {
        "figure": "pcv4_cost", "script": rel(Path(__file__)), "seeds_benchmark": seeds, "seed_training": fl.SEED,
        "benchmark": "pcv4_numbers.build(): full mode over the real seabed, 15 Hz, 190 dB, an estimate 1-90 d old observed, nine sites, "
                     "2025 held-out block, 100 episodes per site, identical episode seeds; Wilson 95 % intervals",
        "panel_a": panel_a(ax_a, num, seeds, clock, direct, lines),
        "panel_b": panel_b(ax_b, data),
        "panel_c": panel_c(ax_c, data),
        "sources": {
            "benchmark_cells": "experiments/paper_c/output/heldout/hf_s<seed>_<tag>_<site>_eval_rd_lag90.json (via pcv4_numbers.build)",
            "stage_clock": "experiments/paper_b/results/v32/pcv4_<exp>/seed_<seed>/results_summary.json elapsed_hours, summed at 1 dp; "
                           "S1-S3 nominal 3.4 h (pcv4_numbers.SPHERICAL_NOMINAL_H)",
            "patterns": rel(BASELINES_JSON),
            "training": "experiments/paper_b/results/v32/<run>/seed_44/stage_<i>_<name>/rollout_history.csv frac_positive "
                        "(fraction of the last 100 completed training episodes with positive return = capture)",
        },
    }
    nums["panel_c"]["note"] = "x: steps in the Range-dependent setting; curriculum = C3 then C4lag from the C3 start"

    # titles at a common height, (a) above its step axis; no panel letter (subfigures, 5 Nov 2026)
    W, H = fig.get_size_inches()
    title_a = fig.text(0.44 / W, 3.665 / H, "Benchmark success, nine sites (n = 900 per point)", ha="left", va="baseline",
                       fontsize=8, fontweight="bold", color=INK)
    title_b = fig.text(4.62 / W, 3.665 / H, "Training capture share, curriculum stages", ha="left", va="baseline", fontsize=8,
                       fontweight="bold", color=INK)
    title_c = fig.text(4.62 / W, 1.655 / H, "Range-dependent setting only", ha="left", va="baseline", fontsize=8,
                       fontweight="bold", color=INK)

    handles = [Line2D([], [], color=INK, marker="o", ms=4.5, lw=1.5, mec="white", label="Curriculum, end of each stage"),
               Line2D([], [], color=DIRECT_COLOR, marker="s", ms=4.5, lw=1.5, ls="--", mec="white", label="Single-Stage Baseline")]
    handles += [Line2D([], [], color=fl.SET_COLOR[k], lw=1.6, label=fl.SET_LABEL[k] + (" stages" if k == "rd" else ""))
                for k in ("sph", "ri", "rd")]
    legend = fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, frameon=False,
                        bbox_to_anchor=(0.5, 1.0), handlelength=2.2, handletextpad=0.5, columnspacing=1.2, borderaxespad=0.15)

    (OUT / "pcv4_cost_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", OUT / "pcv4_cost_numbers.json")
    for ln in lines:
        print(f"  pattern line: {ln['label']!r} ({'+'.join(ln['ids'])}; {ln['successes']}/{ln['n']}; label {ln['label_position']})")
    save(fig, "pcv4_cost", exts=("pdf", "png"))
    # one file per subfigure; the legend row serves all three panels and is a strip without a letter
    save_panels(fig, [("legend", [legend]), ("a", [ax_a, title_a]), ("b", [ax_b, title_b]), ("c", [ax_c, title_c])],
                "pcv4_cost")
    plt.close(fig)


if __name__ == "__main__":
    main()
