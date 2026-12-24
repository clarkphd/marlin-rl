"""High-fidelity success against cumulative wall-clock training hours: the PCv4 curriculum against the direct baseline.

(a) Success pooled over the nine sites at the end of each curriculum stage (S3, C1, C2, C3, C4lag), connected,
against the cumulative clock; the direct baseline's checkpoints scored in the same environment at their clock times
(whichever hf_s<seed>_D<k>M cells exist), and, as a dashed reference on a different yardstick, the direct run's own
gate success in its training environment (50 episodes). The equal-clock comparison point (the curriculum's end) is
marked. (b) The same per regime. All numbers come from experiments/paper_c/pcv4_numbers.py (build()). Re-runs
unchanged as cells appear. PCV4_SEEDS selects seeds (default: the seeds with the complete curriculum scored). Writes
figures/generated/pcv4_clock.{pdf,png} and pcv4_clock_caption.tex. Abbreviation spelled out: the equal-clock
difference reads "+39 points" (was "+39 pp").

Subfigures: the panel titles drop their (a) and (b) letters ("All nine sites", "Per regime"). Each panel is also
saved on its own by style.save_panels (pcv4_clock_a, pcv4_clock_b), for a LaTeX subfigure whose sub-caption carries
the letter, and the legend, which serves both panels, as the strip pcv4_clock_legend. The layout is unchanged.
pcv4_clock_caption.tex is still written as before (the manuscript's caption is its own).
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I
from style import CLASS_COLORS, CLASS_LABEL, DIRECT_COLOR, INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels

sys.path.insert(0, str(PAPER_C))
import pcv4_numbers as pn  # noqa: E402
from pcv4_macros import display_code  # noqa: E402  (the codes shown: P1-P7; 4 Nov 2026)

CLOCK_STAGES = ["S3", "C1", "C2", "C3", "C4lag"]
#: label offsets (points) for the curriculum stage labels (8 pt), chosen so the S3/C1/C2 cluster stays legible on a linear axis
LABEL_OFFSET = {"S3": (-5, 0, "right", "center"), "C1": (5, -6, "left", "top"), "C2": (5, 5, "left", "bottom"),
                "C3": (0, 8, "center", "bottom"), "C4lag": (-5, 5, "right", "bottom")}


def select_seeds(num: dict) -> list[int]:
    env = os.environ.get("PCV4_SEEDS")
    if env:
        return [int(s) for s in env.split(",") if s.strip()]
    have = {(c["seed"], c["tag"], c["site"]) for c in num["cells"]}
    full = [s for s in num["seeds"] if all((s, t, site) in have for t in CLOCK_STAGES for site in pn.SITE_ORDER)]
    if full:
        return full
    counts = Counter(c["seed"] for c in num["cells"])
    return [max(counts, key=counts.get)] if counts else []


def pooled(num: dict, seeds: list[int], tag: str, group: str):
    recs = [p for p in num["pooled"] if p["seed"] in seeds and p["tag"] == tag and p["group"] == group and p["complete"]]
    if not recs:
        return None
    k, n = sum(r["successes"] for r in recs), sum(r["n"] for r in recs)
    lo, hi = pn.wilson(k, n)
    return k / n, lo, hi, n


def stage_clock(num: dict, seed: int) -> dict[str, float]:
    return {s["tag"]: s["clock_end_h"] for s in num["stages"] if s["seed"] == seed and s["clock_end_h"] is not None}


def draw(ax, num, seeds, group, col, lw, ms, with_labels, direct, clock):
    """One series: curriculum points connected, direct checkpoints dashed. Returns what was drawn for the caption."""
    xs, ys, lo, hi = [], [], [], []
    for tag in CLOCK_STAGES:
        p = pooled(num, seeds, tag, group)
        if p is None or tag not in clock:
            continue
        xs.append(clock[tag]); ys.append(p[0]); lo.append(p[0] - p[1]); hi.append(p[2] - p[0])
        if with_labels:
            dx, dy, ha, va = LABEL_OFFSET[tag]
            ax.annotate(display_code(tag), (clock[tag], p[0]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8, color=INK)
    if xs:
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, lw=lw, marker="o", ms=ms, mec="white", mew=0.6, capsize=2, elinewidth=0.8, zorder=5)
    dxs, dys, dlo, dhi, dtags = [], [], [], [], []
    if direct.get("available"):
        for ck in direct["checkpoints"]:
            p = pooled(num, seeds, ck["tag"], group)
            if p is None:
                continue
            dxs.append(ck["clock_h_design"]); dys.append(p[0]); dlo.append(p[0] - p[1]); dhi.append(p[2] - p[0]); dtags.append(ck["tag"])
        if dxs:
            ax.errorbar(dxs, dys, yerr=[dlo, dhi], color=DIRECT_COLOR, lw=lw, ls="--", marker="s", ms=ms, mec="white", mew=0.6, capsize=2,
                        elinewidth=0.8, zorder=5)
    return xs, ys, dtags


def main() -> None:
    apply_style()
    num = pn.build()
    seeds = select_seeds(num)
    if not seeds:
        raise SystemExit("no high-fidelity cells found")
    seed0 = seeds[0]
    clock = stage_clock(num, seed0)
    direct = num["direct"].get(str(seed0), {})
    equal_h = clock.get("C4lag")

    # Designed at the printed width (figure*, natural size): 8 pt text, 7 pt ticks. The direct checkpoints are placed at
    # steps / measured rate, so their step counts are read off the top axis instead of per-point labels; the legend sits
    # above the panels, and in (b) the regimes are labelled at the curriculum's end.
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.35), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.05)
    rate = direct.get("rate_steps_per_s")
    for a in (ax, axb):
        a.grid(True, alpha=0.3, lw=0.5)
        a.set_ylim(0, 1.0)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); a.set_yticklabels(["0", "20", "40", "60", "80", "100"])
        a.set_xlabel("Cumulative wall-clock training time (h)")
        if "S3" in clock:  # the reused spherical stages are a nominal clock
            a.axvspan(0, clock["S3"], color="0.92", lw=0, zorder=0)
        if rate and direct.get("checkpoints"):
            sec = a.secondary_xaxis("top", functions=(lambda h, r=rate: h * 3600.0 * r / 1e6, lambda m, r=rate: m * 1e6 / (3600.0 * r)))
            sec.set_xticks([round(c["steps"] / 1e6) for c in direct["checkpoints"]])
            sec.set_xlabel("Single-Stage Baseline steps (millions)")
    # (a) all nine sites
    xs, ys, dtags = draw(ax, num, seeds, "all", INK, 1.5, 5.0, True, direct, clock)
    gate = direct.get("gate_curve") or []
    if gate:
        gx = [g["clock_h_design"] for g in gate]; gy = [g["success"] for g in gate]
        ax.plot(gx, gy, color=DIRECT_COLOR, lw=0.9, ls=":", zorder=3)
    if equal_h is not None:
        for a in (ax, axb):
            a.axvline(equal_h, color=MUTED, lw=0.8, ls="--", zorder=2)
        ax.text(equal_h + 0.6, 0.985, f"equal clock\n{equal_h:.1f} h", ha="left", va="top", fontsize=8, color=MUTED)
        d18 = pooled(num, seeds, pn.CLOCK_MATCHES.get("C4lag", "D18M"), "all")
        c4 = pooled(num, seeds, "C4lag", "all")
        if d18 and c4:
            ax.annotate("", xy=(equal_h + 2.0, d18[0]), xytext=(equal_h + 2.0, c4[0]), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
            ax.text(equal_h + 2.8, 0.5 * (d18[0] + c4[0]), f"{100 * (c4[0] - d18[0]):+.0f} points", ha="left", va="center", fontsize=8, color=INK)
    if "S3" in clock:
        ax.text(clock["S3"] / 2, 0.97, f"{display_code('S1')}–{display_code('S3')} nominal", rotation=90, ha="center", va="top", fontsize=8, color=MUTED)
    xmax = max([50.0] + [c["clock_h_design"] for c in direct.get("checkpoints", [])] + list(clock.values()))
    ax.set_xlim(0, xmax * 1.02)
    ax.set_ylabel("Benchmark success (%)")
    ax.set_title("All nine sites", loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)
    # (b) per regime, labelled at the curriculum's end
    for regime in pn.REGIMES:
        draw(axb, num, seeds, regime, CLASS_COLORS[regime], 1.2, 4.2, False, direct, clock)
    if "C4lag" in clock:
        for regime in pn.REGIMES:
            p = pooled(num, seeds, "C4lag", regime)
            if p:
                axb.annotate(CLASS_LABEL[regime], (clock["C4lag"], p[0]), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                             fontsize=8, color=CLASS_COLORS[regime], fontweight="bold")
    axb.set_xlim(0, xmax * 1.02)
    axb.set_title("Per regime", loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)
    handles = [plt.Line2D([], [], color=INK, marker="o", ms=5.0, lw=1.5, mec="white", label="Curriculum, end of each stage"),
               plt.Line2D([], [], color=DIRECT_COLOR, marker="s", ms=5.0, lw=1.5, ls="--", mec="white", label="Single-Stage Baseline, same benchmark")]
    if gate:
        handles.append(plt.Line2D([], [], color=DIRECT_COLOR, lw=0.9, ls=":", label=f"Single-Stage Baseline, own gate (n = {direct['gate_n_episodes']})"))
    legend = fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=8, frameon=False, handlelength=2.6,
                        columnspacing=2.0)

    save(fig, "pcv4_clock", exts=("pdf", "png"))
    # The legend serves both and is a strip above them.
    save_panels(fig, [("a", [ax]), ("b", [axb]), ("legend", [legend])], "pcv4_clock")
    plt.close(fig)
    write_caption(num, seeds, clock, direct, dtags)


def write_caption(num, seeds, clock, direct, dtags) -> None:
    seed0 = seeds[0]
    n_all = next((p["n"] for p in num["pooled"] if p["seed"] == seed0 and p["tag"] == "C4lag" and p["group"] == "all"), 900) * len(seeds)
    st = {s["tag"]: s for s in num["stages"] if s["seed"] == seed0}
    hours = ", ".join(f"{display_code(t)} {st[t]['hours_logged_1dp']:.1f}~h" for t in ("C1", "C2", "C3", "C4lag") if t in st)
    sph = f"{clock.get('S3', 3.4):.1f}~h"
    seed_txt = (f"Single seed ({seed0}): the intervals are Wilson 95\\,\\% over episodes only and show no seed-to-seed spread."
                if len(seeds) == 1 else f"Seeds {', '.join(map(str, seeds))} pooled; the intervals are Wilson 95\\,\\% over episodes.")
    rate = direct.get("rate_steps_per_s")
    d_txt = ""
    if direct.get("available"):
        d_txt = (f"The direct baseline is \\acs{{ppo}} from scratch in the same full-mode, four-site, aged-estimate task, "
                 f"{direct['timesteps_used'] / 1e6:.0f}M steps in {direct['elapsed_h']:.1f}~h ({rate:.0f} steps/s), so its checkpoints are placed at steps divided by that rate. ")
        if dtags:
            d_txt += (f"Red squares are its checkpoints ({', '.join(t.replace('D', '') + ' steps' for t in dtags)}) scored in the same environment (n = {n_all} each); "
                      "the dotted red line is its own gate success in its training environment (50 episodes per point), a different yardstick shown only for the trajectory. ")
        else:
            d_txt += ("Its checkpoints have not yet been scored in the high-fidelity environment; the dotted red line is its own gate success in its "
                      f"training environment (50 episodes per point, {100 * direct['gate_min_success']:.0f}--{100 * direct['gate_max_success']:.0f}\\,\\% throughout), "
                      "a different yardstick shown only for the trajectory. ")
    cap = (
        r"\caption{High-fidelity success against cumulative wall-clock training time on the study machine. "
        r"(a) Success pooled over the nine sites (n = " + str(n_all) + r" episodes per point) at the end of each curriculum stage, in the frozen high-fidelity environment "
        r"(full mode over the real seabed, 15~Hz, 190~dB, an estimate 1 to 90 days old observed, the 2025 held-out block, identical episodes for every policy). "
        f"The reused spherical stages {display_code('S1')}--{display_code('S3')} are placed at a nominal {sph} (69M steps at the idle spherical rate of 6659 steps/s plus gates; shaded) because their logged times "
        f"are contaminated by machine sharing; the later stages are as logged ({hours}). "
        + d_txt
        + (f"The dashed vertical line marks the curriculum's end at {clock['C4lag']:.1f}~h, the equal-clock comparison, where the direct run has reached 18M steps. " if "C4lag" in clock else "")
        + r"(b) The same per regime (deep, shelf, shallow; n = " + str(300 * len(seeds)) + r" per point). "
        + seed_txt
        + r"}" "\n" r"\label{fig:pcv4_clock}" "\n"
    )
    p = OUT / "pcv4_clock_caption.tex"
    p.write_text(cap)
    print("wrote", p)


if __name__ == "__main__":
    main()
