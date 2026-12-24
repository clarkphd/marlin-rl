"""The reward and hyperparameter search and its fresh-seed re-evaluation (Paper C, Section VII-A; 5 Nov 2026).

(a) The search objective of every trial (mean success over the last two evaluations, one on each fixed episode set,
200 episodes) against the trial number: completed trials at 2x10^7 steps (filled), trials stopped by the Hyperband
pruner at their last reported value (open), the three fixed trials (squares), the fixed and 20 random start-up trials
(shaded) and the best completed value so far (line). Markers are explained in the caption, not a legend.
Trials still running when the search was ended are not shown.
(b) Parameter importance by PED-ANOVA (Optuna's PedAnovaImportanceEvaluator) over the completed trials, the top 30 %
of them against all completed trials (target_quantile 0.3: with few completed trials the default top 10 % would
hold only two or three).
(c) The five best configurations retrained on five fresh seeds each (reeval_worker.py): success on the evaluation
sets against environment steps, seeds thin, the interquartile mean over seeds at each evaluation bold; the selected
configuration (reeval_select.py) drawn last and labelled.

Subfigures: the titles carry no letter, the legend of (c) has no "(c)" entry and sits in two rows above the title of
(c), so that it is cropped with (c) and the three panels keep a common baseline; style.save_panels writes
cur5_hpo_{a,b,c}.{pdf,png} beside the whole figure.

Inputs: experiments/paper_c/output/hpo_atl3/prog3_hpo_atl3.journal and output/hpo_atl3/reeval_curves.json (--fetch
copies the re-evaluation curves from the cluster nodes). Writes figures/generated/cur5_hpo.{pdf,png}, the panels
cur5_hpo_{a,b,c}.{pdf,png} and cur5_hpo_numbers.json. Usage: python fig_cur5_hpo.py [--fetch]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
HPO = PAPER_C / "output" / "hpo_atl3"
JOURNAL = HPO / "prog3_hpo_atl3.journal"
REEVAL = HPO / "reeval_curves.json"
SELECTION = PAPER_C / "hex" / "reeval_specs" / "reeval_selection.json"
#: Axis labels of (b), written out in full. The label gutter of (b) is sized to the longest label, so (a) and (c) give up
#: the width. Figure audit, 11 Nov 2026: the names are exactly those of Table I of the manuscript (tab:hpo), one name per
#: quantity.
LABELS = {"one_minus_gamma": "Discount, as 1 - gamma", "learning_rate": "Learning rate", "terminal_bonus": "Capture reward R",
          "reward_scale": "Reward scale s", "step_penalty": "Time penalty p", "detection_reward": "Detection bonus d",
          "gae_lambda": "Generalised advantage estimation lambda", "ent_coef": "Entropy coefficient",
          "n_steps": "Rollout steps per environment", "batch_size": "Minibatch size", "n_epochs": "Epochs per update",
          "clip_range": "Clip range", "vf_coef": "Value-loss coefficient", "net_arch": "Hidden layers"}
TEX = {"one_minus_gamma": r"Discount, as $1-\gamma$", "gae_lambda": r"Generalised advantage estimation $\lambda$",
       "terminal_bonus": r"Capture reward $R$", "reward_scale": r"Reward scale $s$", "step_penalty": r"Time penalty $p$",
       "detection_reward": r"Detection bonus $d$"}
#: (c): a marker shape for each configuration besides its colour, so that the amber and the dark orange line are told
#: apart in grey (figure audit, 11 Nov 2026). In the order of the sorted trial numbers, as the colours.
MARKS = ["o", "s", "D", "^", "v"]


def fetch() -> None:
    sys.path.insert(0, str(PAPER_C / "hex"))
    from reeval_select import fetch_runs

    runs = fetch_runs()
    out = {f"{t}_{s}": v for (t, s), v in runs.items()}
    REEVAL.write_text(json.dumps(out, indent=1))
    print(f"wrote {REEVAL} ({len(out)} runs, {sum(v['done'] for v in out.values())} finished)")


def load_study():
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.load_study(study_name="prog3_hpo_atl3",
                             storage=JournalStorage(JournalFileBackend(str(JOURNAL), lock_obj=JournalFileOpenLock(str(JOURNAL)))))


def iqm(a: np.ndarray, axis: int = 0) -> np.ndarray:
    a = np.sort(a, axis=axis)
    n = a.shape[axis]
    k = int(0.25 * n)
    return np.take(a, range(k, n - k), axis=axis).mean(axis=axis) if n > 2 * k else a.mean(axis=axis)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        fetch()
    import matplotlib.pyplot as plt
    from optuna.importance import PedAnovaImportanceEvaluator, get_param_importances

    import style
    from style import INK, MUTED, TEXT_WIDTH_IN, apply_style, save

    study = load_study()
    trials = study.trials
    comp = [t for t in trials if t.state.name == "COMPLETE"]
    prun = [t for t in trials if t.state.name == "PRUNED"]
    imp = get_param_importances(study, evaluator=PedAnovaImportanceEvaluator(target_quantile=0.3), normalize=True)
    reeval = json.loads(REEVAL.read_text()) if REEVAL.exists() else {}
    selected = json.loads(SELECTION.read_text())["selected_trial"] if SELECTION.exists() else None

    apply_style()
    # Layout (audit 5 Nov 2026): the labels of (b) are shortened and its label gutter is sized to the longest label, so
    # (a) and (c) take the width released (2.1 in each, from 1.90 and 1.95 in; plot boxes 2 : 1 : 2, or about
    # 1.35 : 1 : 1.35 counting each panel's label gutter). Widths in inches.
    # Subfigures (5 Nov 2026): the legend of (c), a row beneath (b) and (c) until then, is two rows above the title of
    # (c), within the width of (c), so that it is cropped with (c); above rather than below, because LaTeX aligns the
    # subfigures of a row on the bottom of their images, which then stays the x label of every panel. The bottom margin
    # loses the legend row (0.58 to 0.40 in) and the top gains the legend band (LEG).
    W = TEXT_WIDTH_IN
    LM, RM = 0.47, 0.08   # left margin (y label and tick labels of (a)) and right margin
    GAP = 0.10            # (a) to the labels of (b)
    GUT_C = 0.48          # (b) to (c): the y label and tick labels of (c)
    WB = 1.05             # the bars of (b)
    YLABELPAD = 2.0
    by, bh, top = 0.40, 1.78, 0.08  # no titles in the image (figure audit, 11 Nov 2026): top was 0.20 in
    LEG = 0.30            # the legend of (c), two rows above its axes
    H = by + bh + top + LEG
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    # (a) the search (provisional positions; the final ones are set once the labels of (b) are measured)
    ax = fig.add_axes(rect(LM, by, 2.0, bh))
    # success is drawn in per cent, as in the rest of the paper (figure audit, 11 Nov 2026); the values are unchanged
    ax.scatter([t.number for t in prun], [100 * t.value for t in prun], s=12, facecolors="white", edgecolors=MUTED, linewidths=0.7,
               label="stopped by the pruner", zorder=2)
    ax.scatter([t.number for t in comp], [100 * t.value for t in comp], s=14, color=INK, label="completed", zorder=3)
    order = sorted(comp, key=lambda t: t.number)
    best = np.maximum.accumulate([t.value for t in order])
    ax.step([t.number for t in order], 100 * best, where="post", color=style.COLORS["primary"], lw=1.2, label="best completed", zorder=4)
    fixed = [trials[n] for n in (0, 1, 2)]  # the configuration of the MARLIN study and its two variants
    ax.scatter([t.number for t in fixed], [100 * t.value for t in fixed], s=30, marker="s", facecolors="none",
               edgecolors=style.COLORS["warning"], linewidths=1.0, zorder=5)
    ax.axvspan(-0.5, 22.5, color="0.93", lw=0, zorder=0)  # the fixed trials and the 20 random start-up trials
    ax.set_xlim(-2, max(t.number for t in trials) + 2)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Trial")
    ax.set_ylabel("Episodes captured (%)", labelpad=YLABELPAD)

    # (b) importance
    axb = fig.add_axes(rect(3.5, by, WB, bh))
    names = list(imp.keys())[::-1]
    axb.barh(range(len(names)), [imp[k] for k in names], color=style.COLORS["primary"], height=0.65)
    axb.set_yticks(range(len(names)))
    axb.set_yticklabels([TEX.get(k, LABELS[k]) for k in names], fontsize=7)
    axb.tick_params(axis="y", length=0, pad=2)  # the bars are labelled directly: no tick marks, a small pad
    axb.set_axisbelow(True)                     # the grid behind the bars, not through them
    axb.grid(False, axis="y")                   # no grid line through each category
    axb.set_xlabel("Importance")
    axb.set_xlim(0, max(imp.values()) * 1.15)

    # (c) the re-evaluation
    axc = fig.add_axes(rect(5.0, by, 2.0, bh))
    cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    cfgs = sorted({int(k.split("_")[0]) for k in reeval})
    nums = {"n_trials": len(trials), "n_complete": len(comp), "n_pruned": len(prun), "importance": imp, "reeval": {}}
    for i, t in enumerate(sorted(cfgs, key=lambda x: (x == selected, x))):
        col = cols[cfgs.index(t) % len(cols)]
        curves = [v["curve"] for k, v in reeval.items() if int(k.split("_")[0]) == t and v["curve"]]
        for c in curves:
            axc.plot([e["step"] / 1e6 for e in c], [100 * e["success"] for e in c], color=col, lw=0.5, alpha=0.45)
        n = min((len(c) for c in curves), default=0)
        if n:
            steps = np.array([e["step"] for e in curves[0][:n]]) / 1e6
            m = iqm(np.array([[e["success"] for e in c[:n]] for c in curves]))
            # the trial numbers are those of the re-evaluation table of the manuscript (tab:reeval, column "Trial")
            axc.plot(steps, 100 * m, color=col, lw=1.8 if t == selected else 1.1, marker=MARKS[cfgs.index(t) % len(MARKS)],
                     ms=3.6 if t == selected else 3.2, mec="white", mew=0.5, zorder=4 if t == selected else 3, clip_on=False,
                     label=f"Trial {t}" + (" (selected)" if t == selected else ""))
            nums["reeval"][str(t)] = {"n_seeds": len(curves), "evals": n, "iqm_last": float(m[-1])}
    axc.set_xlim(0, 20)
    axc.set_ylim(0, 105)
    axc.set_yticks([0, 25, 50, 75, 100])
    axc.set_xlabel("Environment steps (millions)")
    axc.set_ylabel("Episodes captured (%)", labelpad=YLABELPAD)

    # Final positions: the gutter of (b) holds its longest label; (a) and (c) share the rest equally.
    fig.draw_without_rendering()
    rend = fig.canvas.get_renderer()
    lab_b = max(t.get_window_extent(rend).width for t in axb.get_yticklabels() if t.get_text()) / fig.dpi
    gut_b = GAP + lab_b + 2.0 / 72
    wa = wc = (W - LM - RM - gut_b - GUT_C - WB) / 2
    ax.set_position(rect(LM, by, wa, bh))
    axb.set_position(rect(LM + wa + gut_b, by, WB, bh))
    axc.set_position(rect(W - RM - wc, by, wc, bh))
    print(f"  panel widths: (a) {wa:.2f} in, (b) labels {lab_b:.2f} + bars {WB:.2f} in, (c) {wc:.2f} in")
    panel_c = [axc]
    if cfgs:
        # The legend of (c): two rows (three columns, filled column by column) right-aligned with (c), 0.06 in above its
        # axes, so that it lies within the width of (c) and is cropped with it; no panel letter (5 Nov 2026), no title
        # (11 Nov 2026).
        h, lab = axc.get_legend_handles_labels()
        panel_c.append(fig.legend(h, lab, loc="lower right", bbox_to_anchor=((W - RM) / W, (by + bh + 0.06) / H),
                                  ncol=3, frameon=False, fontsize=8, handlelength=1.25, handletextpad=0.35,
                                  columnspacing=0.6, borderaxespad=0, borderpad=0))
    save(fig, "cur5_hpo", exts=("pdf", "png"))
    style.save_panels(fig, [("a", [ax]), ("b", [axb]), ("c", panel_c)], "cur5_hpo")
    (style.OUT / "cur5_hpo_numbers.json").write_text(json.dumps(nums, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
