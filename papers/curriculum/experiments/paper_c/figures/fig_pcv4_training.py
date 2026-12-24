"""Training curves of seed 44's Paper C curriculum: gate success against stage steps and against cumulative wall-clock hours.

Parses the gate-evaluation lines of ``experiments/paper_b/logs/v32/pcv4_<exp>_seed44.log`` for the eight runs (C1, C2,
C2-single, C3, the three C4 arms and the direct baseline), each of which reloads the completed earlier stages and trains
only its last stage, so a log's gate lines belong to that stage alone. A gate evaluation reports the success rate over
n episodes in the stage's own environment and its Wilson lower 95 % bound; the stage promotes when the bound reaches the
60 % threshold (and the mean reward 100). The post-promotion final evaluation repeats the passing step with the same
evaluation seed and is dropped. Wall-clock is the log's own timestamps from the launch line; the idealised stages
S1-S3 are not re-timed and enter as the nominal 3.4 h. No training is run here. Run from the repository root.

Subfigures and print size: the "(a) against steps in the stage" and "(b) against the clock" labels go, since each
panel is a LaTeX subfigure whose sub-caption carries the letter (the x labels already name the axis). The panels are
included at natural size, so the figure now follows the print-size rule of the other Paper C figures: it is saved by
style.save at its designed size (it was cropped with a tight box and scaled to the text width), its notes and legend
are at 8 pt and its tick labels at 7 pt (they were 5.5 to 6.5 pt), and constrained layout places the legend inside
the page beneath the panels. Data, colours, markers, axis ranges and the positions of the notes are unchanged. Each
panel is also saved on its own by style.save_panels (pcv4_training_a, pcv4_training_b), and the legend, which serves
both, as the strip pcv4_training_legend. pcv4_training_caption.tex is still written as before.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
from style import COLORS, DIRECT_COLOR, INK, MIN_TEXT_PT, MIN_TICK_PT, MUTED, OUT, PAPER_B, TEXT_WIDTH_IN, apply_style, save, save_panels

NAME = "pcv4_training"
LOGS = PAPER_B / "logs" / "v32"
SEED = 44
THRESHOLD = 0.60
S123_HOURS = 3.4  # nominal clock of the reused idealised stages, not re-timed for this seed
FIG_H_IN = 3.6    # printed height (in): the two panels and, beneath them, the legend (5 Nov 2026)
#: exp -> (legend label, colour, line style, n episodes per gate evaluation, cap in steps, preceding stages, stops at its gate)
RUNS = {
    "c1": ("P4  ATL3, median mode, true profile", COLORS["primary"], "-", 100, 100_000_000, [], True),
    "c2": ("P5  four sites, median mode, true profile", COLORS["success"], "-", 100, 40_000_000, ["c1"], True),
    "c2single": ("P5s  ATL3 only, P5's budget", COLORS["success"], "--", 100, 40_000_000, ["c1"], False),
    "c3": ("P6  four sites, full mode, true profile", COLORS["warning"], "-", 50, 10_000_000, ["c1", "c2"], True),
    "c4lag": ("P7  estimate 1-90 d old", COLORS["secondary"], "-", 50, 10_000_000, ["c1", "c2", "c3"], True),
    "c4true": ("P7t  true profile", COLORS["secondary"], "--", 50, 10_000_000, ["c1", "c2", "c3"], False),
    "c4clim": ("P7c  training median", COLORS["secondary"], ":", 50, 10_000_000, ["c1", "c2", "c3"], False),
    "direct": ("Direct  from scratch in the P7 environment", DIRECT_COLOR, "-", 50, 28_000_000, None, False),
}
GATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) .*\[([A-Za-z0-9_]+)\] eval @ stage step (\d+): success=([\d.]+)% \(lcb95=([\d.]+)%")
LAUNCH_RE = re.compile(r"^=== launched \w+ (\d+ \w+ \d{4} \d{2}:\d{2}:\d{2})")


def parse(exp: str) -> dict:
    text = (LOGS / f"pcv4_{exp}_seed{SEED}.log").read_text().splitlines()
    launch = None
    for line in text:
        m = LAUNCH_RE.match(line)
        if m:
            launch = datetime.strptime(m.group(1), "%d %b %Y %H:%M:%S")
            break
    rows = []
    stage = None
    for line in text:
        m = GATE_RE.match(line)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            stage = m.group(2)
            rows.append((t, int(m.group(3)), float(m.group(4)) / 100.0, float(m.group(5)) / 100.0))
    # drop the post-promotion final evaluation (same step, same evaluation seed)
    dedup, seen = [], set()
    for row in rows:
        if row[1] not in seen:
            dedup.append(row)
            seen.add(row[1])
    last = datetime.strptime(text[-1][:19], "%Y-%m-%d %H:%M:%S")
    passed = [r for r in dedup if r[3] >= THRESHOLD]
    return {"stage": stage, "launch": launch, "end": last, "hours": (last - launch).total_seconds() / 3600.0,
            "steps": np.array([r[1] for r in dedup]), "success": np.array([r[2] for r in dedup]), "lcb": np.array([r[3] for r in dedup]),
            "hours_at": np.array([(r[0] - launch).total_seconds() / 3600.0 for r in dedup]),
            "gate_step": passed[0][1] if passed else None, "gate_success": passed[0][2] if passed else None, "final_step": int(dedup[-1][1])}


def main() -> None:
    apply_style()
    runs = {exp: parse(exp) for exp in RUNS}
    offsets = {}
    for exp, (_, _, _, _, _, prev, _) in RUNS.items():
        offsets[exp] = 0.0 if prev is None else S123_HOURS + sum(runs[p]["hours"] for p in prev)
    for exp, r in runs.items():
        print(f"{exp:9s} {r['stage']:28s} {r['hours']:5.2f} h, offset {offsets[exp]:5.2f} h, last step {r['final_step'] / 1e6:5.2f} M, "
              f"gate {'at %.0f M (%.0f %%)' % (r['gate_step'] / 1e6, 100 * r['gate_success']) if r['gate_step'] else 'not passed'}, "
              f"final {100 * r['success'][-1]:.0f} % (lcb {100 * r['lcb'][-1]:.0f} %), best {100 * r['success'].max():.0f} %")

    # Designed at the printed width (figure*, natural size): text at 8 pt, tick labels at 7 pt; constrained layout keeps
    # the legend beneath the panels and inside the page (5 Nov 2026).
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, FIG_H_IN), layout="constrained")
    for ax, key in ((axes[0], "steps"), (axes[1], "hours")):
        for exp, (label, col, ls, n, cap, prev, stops) in RUNS.items():
            r = runs[exp]
            x = r["steps"] / 1e6 if key == "steps" else offsets[exp] + r["hours_at"]
            y = 100 * r["success"]
            ax.plot(x, y, color=col, ls=ls, lw=1.2, marker="o" if n == 100 else "s", ms=2.4, zorder=4)
            ax.vlines(x, 100 * r["lcb"], y, color=col, lw=0.55, alpha=0.75, zorder=3)
            if r["gate_step"] is not None:
                k = int(np.flatnonzero(r["steps"] == r["gate_step"])[0])
                ax.plot([x[k]], [y[k]], marker="*", ms=8, color=col if stops else "white", mec="white" if stops else col, mew=0.5 if stops else 0.9, ls="none", zorder=6)
        ax.axhline(100 * THRESHOLD, color=INK, lw=0.8, ls="--", zorder=2)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Gate success in the stage's own environment (%)")
        ax.tick_params(labelsize=MIN_TICK_PT)
    ax = axes[0]
    ax.set_xlim(0, 29)
    ax.set_xlabel("Steps in the stage (millions)")
    ax.text(28.6, 100 * THRESHOLD + 1.5, "gate: lower 95 %\nbound $\\geq$ 60 %", ha="right", va="bottom", fontsize=MIN_TEXT_PT, color=INK)
    for xcap, txt in ((10.0, "P6, P7 cap"), (13.0, "P5s budget"), (28.0, "direct cap")):
        ax.axvline(xcap, color=MUTED, lw=0.5, ls=":", zorder=1)
        ax.text(xcap - 0.25, 99, txt, rotation=90, ha="right", va="top", fontsize=MIN_TEXT_PT, color=MUTED)
    ax = axes[1]
    ax.axvspan(0, S123_HOURS, color="0.92", lw=0, zorder=0)
    ax.text(S123_HOURS / 2, 30, "P1-P3 (nominal)", ha="center", va="center", fontsize=MIN_TEXT_PT, color=MUTED, rotation=90)
    for exp in ("c1", "c2", "c3", "c4lag"):
        x0 = offsets[exp]
        ax.axvline(x0, color=MUTED, lw=0.5, ls=":", zorder=1)
    ax.set_xlim(0, 50)
    ax.set_xlabel("Cumulative wall-clock training time (h)")
    ax.text(49.5, 100 * THRESHOLD + 1.5, "gate: lower 95 %\nbound $\\geq$ 60 %", ha="right", va="bottom", fontsize=MIN_TEXT_PT, color=INK)
    handles = [Line2D([], [], color=col, ls=ls, lw=1.2, marker="o" if n == 100 else "s", ms=2.4, label=label) for label, col, ls, n, *_ in RUNS.values()]
    handles.append(Line2D([], [], color=INK, marker="*", ms=7, ls="none", mec="white", mew=0.5, label="gate passed, stage ends"))
    handles.append(Line2D([], [], color="white", marker="*", ms=7, ls="none", mec=INK, mew=0.9, label="gate level reached, stage ran on by design"))
    handles.append(Line2D([], [], color=INK, lw=0.55, label="whisker down to the Wilson lower bound"))
    # columnspacing 1.0 (was 1.4) so that the legend at 8 pt, saved as its own strip, stays within the 7.14 in text width
    legend = fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=MIN_TEXT_PT, frameon=False, columnspacing=1.0,
                        handlelength=2.6)

    save(fig, NAME, exts=("pdf", "png"))
    # The legend serves both and is a strip beneath them.
    save_panels(fig, [("a", [axes[0]]), ("b", [axes[1]]), ("legend", [legend])], NAME)
    plt.close(fig)
    numbers = {exp: {"stage": r["stage"], "hours": r["hours"], "offset_h": offsets[exp], "n_eval": RUNS[exp][3], "steps": r["steps"].tolist(),
                     "success": r["success"].tolist(), "lcb95": r["lcb"].tolist(), "hours_at": r["hours_at"].tolist(),
                     "gate_step": r["gate_step"], "final_step": r["final_step"]} for exp, r in runs.items()}
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({"s123_hours_nominal": S123_HOURS, "runs": numbers}, indent=1))
    write_caption(runs, offsets)


def write_caption(runs: dict, offsets: dict) -> None:
    r = runs
    end_curr = round(S123_HOURS, 1) + sum(round(r[k]['hours'], 1) for k in ('c1', 'c2', 'c3', 'c4lag'))  # the design convention: one-decimal stage times summed (30.7 h), as in the clock figure and the text
    cap = rf"""\caption{{Gate success through seed {SEED}'s curriculum and the direct baseline, (a)~against steps within each stage and (b)~against cumulative wall-clock training time.
    Each point is one gate evaluation in the stage's own environment, $n = 100$ episodes for P4, P5 and P5s (circles) and $n = 50$ for the full-mode stages P6, P7, P7t and P7c and the direct run (squares), with a whisker down to the Wilson lower 95\,\% bound; a stage passes its gate when that bound reaches 60\,\% (dashed), and the star marks the pass.
    P4 passed at {r['c1']['gate_step'] / 1e6:.0f}M steps with {100 * r['c1']['gate_success']:.0f}\,\% and P5 at {r['c2']['gate_step'] / 1e6:.0f}M with {100 * r['c2']['gate_success']:.0f}\,\%; P5s, the single-site control, reached the gate level at {r['c2single']['gate_step'] / 1e6:.0f}M (open star) but by design ran on to P5's realised budget of {r['c2single']['final_step'] / 1e6:.0f}M and ended at {100 * r['c2single']['success'][-1]:.0f}\,\% (best {100 * r['c2single']['success'].max():.0f}\,\%).
    The full-mode stages ran to their 10M-step caps without passing: P6 ended at {100 * r['c3']['success'][-1]:.0f}\,\%, and the three final-stage arms P7, P7t and P7c, started from the same P6 checkpoint with equal budgets, ended at {100 * r['c4lag']['success'][-1]:.0f}\,\% (lag, best {100 * r['c4lag']['success'].max():.0f}\,\%), {100 * r['c4true']['success'][-1]:.0f}\,\% (true, best {100 * r['c4true']['success'].max():.0f}\,\%) and {100 * r['c4clim']['success'][-1]:.0f}\,\% (climatology, best {100 * r['c4clim']['success'].max():.0f}\,\%); at $n = 50$ the bound sits 12 to 14 points below the rate, so no evaluation above 60\,\% cleared it.
    The direct run trains from scratch in the P7 environment (full mode, four sites, estimate 1 to 90 days old) and stayed between {100 * r['direct']['success'].min():.0f} and {100 * r['direct']['success'].max():.0f}\,\% over 28M steps and {r['direct']['hours']:.1f}~h, while the curriculum reached P7's end at {end_curr:.1f}~h ({S123_HOURS:.1f}~h nominal for the reused P1--P3, then {r['c1']['hours']:.1f}, {r['c2']['hours']:.1f}, {r['c3']['hours']:.1f} and {r['c4lag']['hours']:.1f}~h from the logs).
    The curves of different stages are measured in different environments, so only P7 and the direct run share a yardstick; the success rates are gate evaluations, not the held-out nine-site scores.}}
  \label{{fig:pcv4_training}}
"""
    path = OUT / f"{NAME}_caption.tex"
    path.write_text(cap)
    print("wrote", path)


if __name__ == "__main__":
    main()
