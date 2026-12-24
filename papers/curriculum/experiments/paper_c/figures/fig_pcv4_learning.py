"""Training curves of seed 44's curriculum and of the Single-Stage Baseline (Paper C, main text; 3 Nov 2026).

Reads, for every stage, the two histories the curriculum runner writes while training:
  eval_history.csv     gate evaluations in the stage's own environment (success rate over n episodes, Wilson bound)
  rollout_history.csv  per PPO rollout: mean return, mean length and the fraction of positive-return episodes over the
                       last 100 completed training episodes (Stable-Baselines3 episode buffer)
A positive return is a capture: the reward is -1 per step, +1 per detection and +1000 on capture, so an episode that
ends on battery exhaustion has a return <= 0 and one that ends on capture within 865 steps has a return > 0.

Stages (global steps are continuous across stages; every stage warm-starts from the one before):
  S1-S3  results/v32/paperc_ladder_plainent/seed_44/stage_{0,1,2}_*   (reused by the pcv4 programme)
  C1     results/v32/pcv4_c1/seed_44/stage_3_*      C2  pcv4_c2/.../stage_4_*      C3  pcv4_c3/.../stage_5_*
  C4lag  pcv4_c4lag/.../stage_6_*;  controls C2single (stage 4), C4true and C4clim (stage 6) branch from C1 and C3
  Single-Stage Baseline: results/v32/pcv4_direct/seed_44/stage_0_D_multisite_full_lag90
Writes figures/generated/pcv4_learning.{pdf,png} and pcv4_learning_numbers.json. No training is run here.

Subfigures: the (a)-(e) panel letters are no longer drawn, and each panel heading keeps its text without the letter.
Each panel is also saved on its own by style.save_panels (pcv4_learning_a... _e), for a LaTeX subfigure whose
sub-caption carries the letter, and the legend, which serves every panel, as the strip pcv4_learning_legend. The
layout is unchanged.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style  # noqa: F401  (paths)
from style import COLORS, DIRECT_COLOR, INK, MIN_TEXT_PT, MUTED, OUT, PAPER_B, TEXT_WIDTH_IN, apply_style, save, save_panels
from pcv4_macros import display_code  # noqa: E402  (the codes shown: P1-P7; 4 Nov 2026)

R = PAPER_B / "results" / "v32"
SEED = 44
CURRICULUM = [
    ("S1", R / "paperc_ladder_plainent" / f"seed_{SEED}" / "stage_0_S1_fixed_fixed", "sph"),
    ("S2", R / "paperc_ladder_plainent" / f"seed_{SEED}" / "stage_1_S2_fixed_random", "sph"),
    ("S3", R / "paperc_ladder_plainent" / f"seed_{SEED}" / "stage_2_S3_random_random", "sph"),
    ("C1", R / "pcv4_c1" / f"seed_{SEED}" / "stage_3_C1_atl3_median_true", "ri"),
    ("C2", R / "pcv4_c2" / f"seed_{SEED}" / "stage_4_C2_multisite_median_true", "ri"),
    ("C3", R / "pcv4_c3" / f"seed_{SEED}" / "stage_5_C3_multisite_full_true", "rd"),
    ("C4lag", R / "pcv4_c4lag" / f"seed_{SEED}" / "stage_6_C4lag_multisite_full", "rd"),
]
CONTROLS = [
    ("C2single", R / "pcv4_c2single" / f"seed_{SEED}" / "stage_4_C2single_atl3_median_true", "ri"),
    ("C4true", R / "pcv4_c4true" / f"seed_{SEED}" / "stage_6_C4true_multisite_full", "rd"),
    ("C4clim", R / "pcv4_c4clim" / f"seed_{SEED}" / "stage_6_C4clim_multisite_full", "rd"),
]
BASELINE = ("Single-Stage", R / "pcv4_direct" / f"seed_{SEED}" / "stage_0_D_multisite_full_lag90", "base")
NAME = {"S1": "Spherical-Fixed", "S2": "Spherical Random-Start", "S3": "Spherical Baseline", "C1": "Single-Site Flat",
        "C2": "Multi-Site Flat", "C2single": "Single-Site Control", "C3": "Multi-Site Bathymetric", "C4lag": "Delayed-Estimate",
        "C4true": "True-Profile Control", "C4clim": "Climatological Control", "Single-Stage": "Single-Stage Baseline"}
SET_COLOR = {"sph": "#6C757D", "ri": COLORS["success"], "rd": "#2F4F4F", "base": DIRECT_COLOR}
SET_LABEL = {"sph": "Spherical", "ri": "Range-independent", "rd": "Range-dependent"}
CONTROL_STYLE = {"C2single": "--", "C4true": "--", "C4clim": ":"}
Z95 = 1.959963984540054


def panel_heading(ax, text: str, y: float) -> None:
    """The panel's bold heading at its top left, where the lettered panel label was; the letter is now the sub-caption's."""
    ax.text(0.0, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT, fontweight="bold", color=INK)


def wilson(p: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    d = 1 + Z95 * Z95 / n
    c = (p + Z95 * Z95 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def gate(stage_dir: Path) -> dict:
    """Gate evaluations: global step, stage step, success, Wilson interval; the post-promotion repeat is dropped."""
    rows = read_csv(stage_dir / "eval_history.csv")
    n = json.loads((stage_dir / "stage_state.json").read_text()) if (stage_dir / "stage_state.json").exists() else {}
    cfg_n = None
    eff = stage_dir / "env_config.effective.json"
    out, seen = [], set()
    for r in rows:
        g = int(float(r["global_step"]))
        if g in seen:  # the final evaluation repeats the passing step with the same seed
            continue
        seen.add(g)
        out.append({"g": g, "s": int(float(r["stage_step"])), "p": float(r["success_rate"]), "lcb": float(r["wilson_lcb95"])})
    # recover n from the stored lower bound (n = 100 for the spherical and Range-independent stages, 50 for Range-dependent)
    for cand in (100, 50):
        if all(abs(wilson(o["p"], cand)[0] - o["lcb"]) < 2e-3 for o in out):
            cfg_n = cand
            break
    for o in out:
        o["lo"], o["hi"] = wilson(o["p"], cfg_n or 100)
    return {"points": out, "n": cfg_n, "state": n}


def rollouts(stage_dir: Path) -> dict:
    rows = read_csv(stage_dir / "rollout_history.csv")
    g = np.array([float(r["global_step"]) for r in rows])
    s = np.array([float(r["stage_step"]) for r in rows])
    cap = np.array([float(r["frac_positive"]) for r in rows])
    ln = np.array([float(r["ep_len_mean"]) for r in rows])
    ret = np.array([float(r["ep_rew_mean"]) for r in rows])
    full = np.array([float(r["n_episodes"]) >= 100 for r in rows])  # the 100-episode window is full
    return {"g": g, "s": s, "cap": cap, "len": ln, "ret": ret, "full": full}


def window_mean(x: np.ndarray, y: np.ndarray, lo: float, hi: float, full: np.ndarray | None = None) -> float:
    """Mean of y over lo <= x <= hi, over rollouts whose 100-episode window is full; widened to the nearest three such
    rollouts when the window holds none."""
    ok = np.ones_like(x, dtype=bool) if full is None else full
    m = (x >= lo) & (x <= hi) & ok
    if not m.any():
        idx = np.where(ok)[0]
        if not len(idx):
            return float("nan")
        near = idx[np.argsort(np.abs(x[idx] - 0.5 * (lo + hi)))[:3]]
        return float(np.mean(y[near]))
    return float(np.mean(y[m]))


def main() -> None:
    apply_style()
    data = {}
    for tag, d, kind in CURRICULUM + CONTROLS + [BASELINE]:
        data[tag] = {"gate": gate(d), "roll": rollouts(d), "kind": kind}

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.0], width_ratios=[1.75, 1.0], hspace=0.62, wspace=0.34,
                          left=0.08, right=0.985, top=0.855, bottom=0.075)
    ax_g = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[1, 0], sharex=ax_g)
    ax_l = fig.add_subplot(gs[2, 0], sharex=ax_g)
    ax_rd = fig.add_subplot(gs[0:2, 1])
    ax_rl = fig.add_subplot(gs[2, 1], sharex=ax_rd)

    # stage shading and labels (global steps), on the three curriculum panels
    bounds = []
    for tag, d, kind in CURRICULUM:
        st = data[tag]["gate"]["state"]
        g0 = st.get("final_global_timesteps", 0) - st.get("timesteps_used", 0)
        g1 = st.get("final_global_timesteps", 0)
        bounds.append((tag, kind, g0 / 1e6, g1 / 1e6))
    for ax in (ax_g, ax_c, ax_l):
        for tag, kind, x0, x1 in bounds:
            ax.axvspan(x0, x1, color=SET_COLOR[kind], alpha=0.07, lw=0)
            ax.axvline(x0, color=MUTED, lw=0.4, alpha=0.6)
    for tag, kind, x0, x1 in bounds:
        if tag in ("S1", "S2"):
            continue
        ax_g.text(0.5 * (x0 + x1), 103, display_code(tag), ha="center", va="bottom", fontsize=8, color=SET_COLOR[kind], clip_on=False)
    ax_g.text(5.0, 103, f"{display_code('S1')}, {display_code('S2')}", ha="center", va="bottom", fontsize=8, color=SET_COLOR["sph"], clip_on=False)

    # (a) gate success in each stage's own environment
    for tag, d, kind in CURRICULUM:
        pts = data[tag]["gate"]["points"]
        x = np.array([p["g"] for p in pts]) / 1e6
        y = np.array([p["p"] for p in pts]) * 100
        lo = np.array([p["lo"] for p in pts]) * 100
        hi = np.array([p["hi"] for p in pts]) * 100
        col = SET_COLOR[kind]
        ax_g.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax_g.plot(x, y, color=col, lw=1.1, marker="o", ms=2.2 if len(x) > 30 else 3.0, zorder=3)
    for tag, d, kind in CONTROLS:
        pts = data[tag]["gate"]["points"]
        x = np.array([p["g"] for p in pts]) / 1e6
        y = np.array([p["p"] for p in pts]) * 100
        ax_g.plot(x, y, color=SET_COLOR[kind], lw=0.9, ls=CONTROL_STYLE[tag], marker="o", ms=2.4, mfc="white", zorder=2)
    ax_g.set_ylim(0, 100)
    ax_g.set_ylabel("Gate\nsuccess (%)")
    panel_heading(ax_g, "Gate success, each stage's own environment", y=1.16)

    # (b) training capture fraction
    for tag, d, kind in CURRICULUM:
        r = data[tag]["roll"]
        ax_c.plot(r["g"] / 1e6, r["cap"] * 100, color=SET_COLOR[kind], lw=0.9)
    for tag, d, kind in CONTROLS:
        r = data[tag]["roll"]
        ax_c.plot(r["g"] / 1e6, r["cap"] * 100, color=SET_COLOR[kind], lw=0.7, ls=CONTROL_STYLE[tag], alpha=0.9)
    ax_c.set_ylim(0, 100)
    ax_c.set_ylabel("Training episodes\ncaptured (%)")
    panel_heading(ax_c, "Training episodes ending in capture", y=1.04)

    # (c) mean training episode length
    for tag, d, kind in CURRICULUM:
        r = data[tag]["roll"]
        ax_l.plot(r["g"] / 1e6, r["len"], color=SET_COLOR[kind], lw=0.9)
    for tag, d, kind in CONTROLS:
        r = data[tag]["roll"]
        ax_l.plot(r["g"] / 1e6, r["len"], color=SET_COLOR[kind], lw=0.7, ls=CONTROL_STYLE[tag], alpha=0.9)
    ax_l.axhline(865, color=MUTED, lw=0.6, ls=":")
    ax_l.set_ylim(0, 900)
    ax_l.set_ylabel("Training episode\nlength (steps)")
    ax_l.set_xlabel("Cumulative training steps (millions)")
    ax_l.set_xlim(0, max(b[3] for b in bounds) * 1.01)
    panel_heading(ax_l, "Training episode length (dotted: 865-step battery limit)", y=1.04)
    for ax in (ax_g, ax_c):
        plt.setp(ax.get_xticklabels(), visible=False)

    # (d, e) the Range-dependent setting: curriculum (from the Multi-Site Flat policy) against the Single-Stage Baseline
    c3_start = data["C3"]["roll"]["g"][0] - data["C3"]["roll"]["s"][0]
    rb = data["Single-Stage"]["roll"]
    for key, ax in (("cap", ax_rd), ("len", ax_rl)):
        scale = 100 if key == "cap" else 1
        for tag in ("C3", "C4lag"):
            r = data[tag]["roll"]
            ax.plot((r["g"] - c3_start) / 1e6, r[key] * scale, color=SET_COLOR["rd"], lw=0.9)
        for tag in ("C4true", "C4clim"):
            r = data[tag]["roll"]
            ax.plot((r["g"] - c3_start) / 1e6, r[key] * scale, color=SET_COLOR["rd"], lw=0.7, ls=CONTROL_STYLE[tag], alpha=0.9)
        ax.plot(rb["s"] / 1e6, rb[key] * scale, color=SET_COLOR["base"], lw=0.9)
    ax_rd.set_ylim(0, 100)
    ax_rd.set_xlim(0, max(rb["s"]) / 1e6 * 1.01)
    ax_rd.set_ylabel("Training episodes captured (%)")
    ax_rd.text(1.0, 90, "Curriculum, continuing from\nthe Multi-Site Flat policy", ha="left", va="center", fontsize=8, color=SET_COLOR["rd"])
    ax_rd.text(1.0, 34, "Single-Stage Baseline,\nfrom scratch", ha="left", va="center", fontsize=8, color=SET_COLOR["base"])
    plt.setp(ax_rd.get_xticklabels(), visible=False)
    panel_heading(ax_rd, "Range-dependent setting only", y=1.02)
    ax_rl.axhline(865, color=MUTED, lw=0.6, ls=":")
    ax_rl.set_ylim(0, 900)
    ax_rl.set_ylabel("Episode length (steps)")
    ax_rl.set_xlabel("Steps in the Range-dependent\nsetting (millions)")
    panel_heading(ax_rl, "Range-dependent setting only", y=1.04)

    handles = [Line2D([], [], color=SET_COLOR[k], lw=1.6, label=SET_LABEL[k] + " stages") for k in ("sph", "ri", "rd")]
    handles += [Line2D([], [], color=SET_COLOR["base"], lw=1.6, label="Single-Stage Baseline"),
                Line2D([], [], color=INK, lw=0.9, ls="--", label="Single-Site and True-Profile Controls"),
                Line2D([], [], color=INK, lw=0.9, ls=":", label="Climatological Control")]
    legend = fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.995),
                        handlelength=1.8, columnspacing=1.4)

    # numbers for the text
    nums = {"seed": SEED, "stages": {}, "range_dependent": {}}
    for tag, d, kind in CURRICULUM + CONTROLS + [BASELINE]:
        r = data[tag]["roll"]
        pts = data[tag]["gate"]["points"]
        s_end = r["s"].max()
        nums["stages"][tag] = {
            "name": NAME[tag], "setting": kind, "gate_n": data[tag]["gate"]["n"],
            "gate_first": pts[0]["p"] if pts else None, "gate_last": pts[-1]["p"] if pts else None,
            "train_capture_first": window_mean(r["s"], r["cap"], 0, 0.05 * s_end + 1, r["full"]),
            "train_capture_last": window_mean(r["s"], r["cap"], 0.95 * s_end, s_end, r["full"]),
            "train_length_first": window_mean(r["s"], r["len"], 0, 0.05 * s_end + 1, r["full"]),
            "train_length_last": window_mean(r["s"], r["len"], 0.95 * s_end, s_end, r["full"]),
            "stage_steps": float(s_end),
        }
    rd_x = np.concatenate([(data[t]["roll"]["g"] - c3_start) for t in ("C3", "C4lag")])
    rd_c = np.concatenate([data[t]["roll"]["cap"] for t in ("C3", "C4lag")])
    for m in (1, 10, 20):
        nums["range_dependent"][f"curriculum_capture_{m}M"] = window_mean(rd_x, rd_c, (m - 0.5) * 1e6, (m + 0.5) * 1e6)
        nums["range_dependent"][f"baseline_capture_{m}M"] = window_mean(rb["s"], rb["cap"], (m - 0.5) * 1e6, (m + 0.5) * 1e6)
    nums["range_dependent"]["baseline_capture_max"] = float(rb["cap"][rb["full"]].max())
    nums["range_dependent"]["baseline_capture_last"] = window_mean(rb["s"], rb["cap"], rb["s"].max() - 1e6, rb["s"].max(), rb["full"])
    (OUT / "pcv4_learning_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", OUT / "pcv4_learning_numbers.json")
    save(fig, "pcv4_learning", exts=("pdf", "png"))
    # The legend serves all five and is a strip above them.
    save_panels(fig, [("a", [ax_g]), ("b", [ax_c]), ("c", [ax_l]), ("d", [ax_rd]), ("e", [ax_rl]), ("legend", [legend])],
                "pcv4_learning")


if __name__ == "__main__":
    main()
