"""The held-out benchmark in pictures.

(a)   Share of the 900 benchmark episodes captured within t steps, one curve per method. The height at the right
      edge is the capture success rate; the crossing of the 50 % line is the median time to capture; the dotted
      vertical line is the 200-step mark.
(b,c) Episodes captured and median time to capture against wall-clock training time. Search patterns need no
      training and sit on the strip at the left. Trained policies are added as they are benchmarked
      (output/benchmark_cur5/policy_costs.json).
The tracks of every method on one episode per regime are in fig_cur5_behaviour.py, which imports MAPS, MAP_TRACKS
and RADIUS_M from here. Only complete runs (100 episodes at each of nine sites) are drawn. Reads
output/benchmark_cur5/*__ch6.json written by benchmark_cur5.py. Writes figures/generated/cur5_benchmark.{pdf,png},
the panels cur5_benchmark_{a,b,c}, the legend strip, the table rows table_cur5_benchmark.tex in the paper folder and
output/cur5_benchmark_numbers.json. Plotting only.
Run: python experiments/paper_c/figures/fig_cur5_benchmark.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from style import INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_benchmark"
DATA = PAPER_C / "output" / "benchmark_cur5"
PAPER = OUT.parents[1]
SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
REGIME = {"deep": SITES[:3], "shelf": SITES[3:6], "shallow": SITES[6:]}
MAPS = [("atl3", "ATL3", "deep"), ("celtic_sea", "Celtic Sea", "shelf"), ("north_sea", "Southern North Sea", "shallow")]
FAIL_STEPS = 865
RADIUS_M = 3000.0

# key: (label, colour, line style, line width, marker, group)
METHODS = {
    "random":                ("Random heading", "#B8B8B8", (0, (1, 1.2)), 1.0, "v", "blind"),
    "crw":                   ("Correlated random walk", "#8A8A8A", (0, (4, 1.2, 1, 1.2)), 1.0, "^", "blind"),
    "random_search":         ("Random straight legs", "#5E5E5E", (0, (3, 1.2)), 1.0, "<", "blind"),
    "expanding_square":      ("Expanding square", "#009E73", "-", 1.3, "s", "blind"),
    "lawnmower":             ("Lawnmower", "#0072B2", "-", 1.3, "o", "blind"),
    "spiral":                ("Spiral", "#56B4E9", "-", 1.3, "D", "blind"),
    "gradient":              ("Gradient climb", "#E69F00", "-", 1.3, "P", "sonar"),
    "lawnmower_gradient":    ("Lawnmower, then gradient climb", "#D55E00", "-", 1.3, "X", "sonar"),
    "contact_investigation": ("Lawnmower, then square at detection", "#CC79A7", "-", 1.3, "p", "sonar"),
    "oracle":                ("Direct transit, source position known", INK, (0, (1, 1)), 1.1, "*", "known"),
}
# stage of policy_costs.json: (colour, marker). A stage with a "d" is trained without the earlier stages (open-style marker).
POLICY_STYLE = {"Stage 0": ("#000000", "o"),
                "S2": ("#542788", "s"), "S2d": ("#542788", "x"),
                "S3": ("#8C510A", "^"), "S3d": ("#8C510A", "1"),
                "S4a": ("#A50026", "D"), "S4b": ("#01665E", "P"),
                "Site-specific S3, classifier": ("#8C510A", "h"), "Site-specific S4b, classifier": ("#01665E", "H"),
                "Site-specific S3, own site": ("#8C510A", "*"), "Site-specific S4b, own site": ("#01665E", "*")}
LEGEND_COLS = 4


def edge(mk: str, col: str, mew: float) -> dict:
    """Marker edge: white around a filled marker, the colour itself for a line marker."""
    return {"mec": col, "mew": 1.1} if mk in ("x", "1") else {"mec": "white", "mew": mew}


# stage of policy_costs.json: name in the legend and the table
STAGE_NAME = {"S2": "Stage 2", "S2d": "Stage 2 alone", "S3": "Stage 3", "S3d": "Stage 3 alone", "S4a": "Stage 4a", "S4b": "Stage 4b",
              "Site-specific S3, classifier": "Stage 3 per site, classifier",
              "Site-specific S4b, classifier": "Stage 4b per site, classifier",
              "Site-specific S3, own site": "Stage 3 per site, site given",
              "Site-specific S4b, own site": "Stage 4b per site, site given"}


def policy_legend(stage: str, ps: list) -> str:
    """Legend text of one stage; a row of policy_costs.json with "interim": true is a checkpoint of a run still training."""
    name = STAGE_NAME.get(stage, stage)
    if "classifier" in stage or "own site" in stage:
        return name          # nine policies, one per site; the caption states that every coloured policy is interim
    name = f"{name} policy"
    return f"{name}, interim" if any(p.get("interim") for p in ps) else f"{name}, each seed"
MAP_TRACKS = ["lawnmower", "spiral", "lawnmower_gradient"]
STRIP_X = {"blind": 0.3, "sonar": 0.55, "known": 0.8}


def load(label: str):
    f = DATA / f"{label}__ch6.json"
    if not f.exists():
        return None
    eps = json.loads(f.read_text())["episodes"]
    have = {(e["site"], e["episode"]) for e in eps}
    if any((s, i) not in have for s in SITES for i in range(100)):
        print(f"  {label}: incomplete ({len(eps)} episodes), not drawn")
        return None
    return {(e["site"], e["episode"]): e for e in eps}


def steps_of(run: dict, sites=SITES) -> np.ndarray:
    return np.array([run[(s, i)]["steps"] if run[(s, i)]["success"] else np.inf for s in sites for i in range(100)])


def metrics(run: dict, sites=SITES) -> dict:
    st = steps_of(run, sites)
    capped = np.where(np.isfinite(st), st, FAIL_STEPS)
    m = {"success_pct": 100 * np.isfinite(st).mean(), "median_steps": float(np.median(capped)), "mean_steps": float(capped.mean()),
         "within200_pct": 100 * (st <= 200).mean(), "n": int(len(st))}
    for reg, ss in REGIME.items():
        m[f"success_{reg}_pct"] = 100 * np.isfinite(steps_of(run, ss)).mean()
    return m


def swept_pct(e: dict, upto: int, n: int = 88) -> float:
    """Share of the domain within the capture radius of the track over the first ``upto`` steps (%)."""
    g = (np.arange(n) + 0.5) * e["x_size"] / n
    X, Y = np.meshgrid(g, g)
    m = np.zeros_like(X, bool)
    for q in np.array(e["pos"])[:upto + 1:2, :2]:
        m |= (X - q[0]) ** 2 + (Y - q[1]) ** 2 <= RADIUS_M ** 2
    return 100 * float(m.mean())


def six_site_macros(M: dict, policies: list, sites: list) -> None:
    """numbers_benchmark_six.tex: the benchmark without the shallow sites, and what happens at the shallow sites."""
    pend = r"\pending{not benchmarked}"
    shallow = REGIME["shallow"]

    def stage_mean(stage: str, fn) -> float | None:
        v = [fn(p) for p in policies if p["stage"] == stage]
        return float(np.mean(v)) if v else None

    def eps(run: dict, ss) -> list:
        return [run[(s, i)] for s in ss for i in range(100)]

    def det_steps(run: dict, ss) -> float:
        return 100 * sum(e["n_detected"] for e in eps(run, ss)) / sum(e["steps"] for e in eps(run, ss))

    def fail_nodet(run: dict) -> float:
        fl = [e for e in eps(run, shallow) if not e["success"]]
        return 100 * float(np.mean([e["n_detected"] == 0 for e in fl])) if fl else float("nan")

    def swept(run: dict) -> float:
        return float(np.mean([swept_pct(e, 400) for e in eps(run, shallow) if e["steps"] >= 400]))

    lawn = json.loads((DATA / "lawnmower__ch6.json").read_text())["episodes"]
    lawn = {(e["site"], e["episode"]): e for e in lawn}
    S3, ENS = "S3", "Site-specific S3, classifier"
    vals = {
        "SixLawn": (M["lawnmower"]["success_pct"], 1), "SixSpiral": (M["spiral"]["success_pct"], 1),
        "SixMedLawn": (M["lawnmower"]["median_steps"], 0), "SixMedSpiral": (M["spiral"]["median_steps"], 0),
        "SixSthree": (stage_mean(S3, lambda p: p["m"]["success_pct"]), 1), "SixMedSthree": (stage_mean(S3, lambda p: p["m"]["median_steps"]), 0),
        "SixEns": (stage_mean(ENS, lambda p: p["m"]["success_pct"]), 1), "SixMedEns": (stage_mean(ENS, lambda p: p["m"]["median_steps"]), 0),
        "ShalLawn": (M["lawnmower"]["success_shallow_pct"], 1), "ShalSthree": (stage_mean(S3, lambda p: p["m"]["success_shallow_pct"]), 1),
        "ShalEns": (stage_mean(ENS, lambda p: p["m"]["success_shallow_pct"]), 1),
        "ShalDetSteps": (stage_mean(S3, lambda p: det_steps(p["run"], shallow)), 1), "SixDetSteps": (stage_mean(S3, lambda p: det_steps(p["run"], sites)), 0),
        "ShalFailNoDet": (stage_mean(S3, lambda p: fail_nodet(p["run"])), 0),
        "ShalSweptSthree": (stage_mean(S3, lambda p: swept(p["run"])), 0), "ShalSweptEns": (stage_mean(ENS, lambda p: swept(p["run"])), 0),
        "ShalSweptLawn": (swept(lawn), 0),
    }
    lines = ["% generated by experiments/paper_c/figures/fig_cur5_benchmark.py; do not edit",
             "% held-out benchmark over the six deep and shelf sites (Six...) and at the three shallow sites (Shal...)"]
    for k, (v, nd) in vals.items():
        body = pend if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
        lines.append(f"\\newcommand{{\\bm{k}}}{{{body}\\xspace}}")
        print(f"  bm{k} = {body}")
    tmp = PAPER / "numbers_benchmark_six.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(PAPER / "numbers_benchmark_six.tex")


def main(name: str = NAME, sites: list = SITES) -> int:
    apply_style()
    runs = {k: r for k in METHODS if (r := load(k)) is not None}
    costs = json.loads((DATA / "policy_costs.json").read_text()) if (DATA / "policy_costs.json").exists() else []
    policies = [dict(c, run=r) for c in costs if (r := load(c["label"])) is not None]
    M = {k: metrics(r, sites) for k, r in runs.items()}
    for p in policies:
        p["m"] = metrics(p["run"], sites)

    # the legend strip grows by one row for every LEGEND_COLS entries (three rows: 0.62 in)
    n_leg = len(runs) + len({p["stage"] for p in policies})
    leg_in = 0.14 + 0.16 * math.ceil(n_leg / LEGEND_COLS)
    W, H = TEXT_WIDTH_IN, 2.0 + leg_in
    fig = plt.figure(figsize=(W, H))
    gb = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=1 - leg_in / H, bottom=0.42 / H, wspace=0.34, width_ratios=[1.25, 1, 1])

    # ------------------------------------------------------------------ (a) share captured within t steps
    ax_d = fig.add_subplot(gb[0, 0])
    t = np.arange(0, FAIL_STEPS + 1)
    for n, (k, r) in enumerate(runs.items()):
        lab, col, ls, lw, mk, _ = METHODS[k]
        st = steps_of(r, sites)
        # the legend markers on the curves, staggered so that neighbouring curves stay apart
        ax_d.plot(t, [100 * (st <= v).mean() for v in t], color=col, ls=ls, lw=lw, marker=mk, ms=4.2 if mk != "*" else 6.0, mfc=col,
                  mec="white", mew=0.4, markevery=(60 + 14 * n, 150), zorder=3 if lw > 1.05 else 2)
    for n, p in enumerate(policies):
        col, mk = POLICY_STYLE[p["stage"]]
        st = steps_of(p["run"], sites)
        ax_d.plot(t, [100 * (st <= v).mean() for v in t], color=col, lw=1.0, alpha=0.8, marker=mk, ms=3.6, mfc=col, **edge(mk, col, 0.4),
                  markevery=(110 + 50 * n, 150), zorder=4)
    ax_d.axvline(200, color=MUTED, ls=":", lw=0.8, zorder=1)
    ax_d.axhline(50, color=MUTED, ls=":", lw=0.8, zorder=1)
    ax_d.set_xlim(0, FAIL_STEPS); ax_d.set_ylim(0, 101)
    ax_d.set_xticks([0, 200, 400, 600, 865]); ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Steps"); ax_d.set_ylabel("Episodes captured (%)")

    # ------------------------------------------------------------------ (b,c) against training time
    ax_e, ax_f = fig.add_subplot(gb[0, 1]), fig.add_subplot(gb[0, 2])
    X0, X1 = 0.5, 1000.0           # hours, log axis; the strip left of X0 holds the patterns
    strip_lo = X0 / 6.0

    def strip(xfrac: float) -> float:
        return strip_lo * (X0 / strip_lo) ** xfrac

    for ax, key in ((ax_e, "success_pct"), (ax_f, "median_steps")):
        ax.set_xscale("log")
        ax.axvspan(strip_lo, X0, color="#EFEFEF", lw=0, zorder=0)
        for k in runs:
            lab, col, _, _, mk, grp = METHODS[k]
            ax.plot(strip(STRIP_X[grp]), M[k][key], ls="none", marker=mk, ms=5.2 if mk != "*" else 7.5, mfc=col, mec="white", mew=0.5, zorder=3, clip_on=False)
        for p in policies:
            col, mk = POLICY_STYLE[p["stage"]]
            ax.plot(p["hours"], p["m"][key], ls="none", marker=mk, ms=5.0, mfc=col, **edge(mk, col, 0.5), zorder=4)
        ax.set_xlim(strip_lo, X1)
        ax.set_xticks([math.sqrt(strip_lo * X0), 1, 10, 100, 1000]); ax.set_xticklabels(["none", "1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("Training time (h)")
    ax_e.set_ylim(0, 103); ax_e.set_yticks([0, 25, 50, 75, 100]); ax_e.set_ylabel("Episodes captured (%)")
    ax_f.set_ylim(0, 900); ax_f.set_yticks([0, 200, 400, 600, 865]); ax_f.set_ylabel("Median steps to capture")

    # ------------------------------------------------------------------ legend strip
    hs = [Line2D([], [], color=c, ls=ls, lw=1.6, marker=mk, ms=5.5 if mk != "*" else 7.5, mfc=c, mec="white", mew=0.5, label=lab)
          for k, (lab, c, ls, lw, mk, _) in METHODS.items() if k in runs]
    for stage in dict.fromkeys(p["stage"] for p in policies):
        c, mk = POLICY_STYLE[stage]
        hs.append(Line2D([], [], color=c, lw=1.6, marker=mk, ms=5.5, mfc=c, mec="white" if mk not in ("x", "1") else c, mew=0.5 if mk not in ("x", "1") else 1.2,
                         label=policy_legend(stage, [p for p in policies if p["stage"] == stage])))
    leg = fig.legend(handles=hs, loc="upper center", ncol=LEGEND_COLS, frameon=False, bbox_to_anchor=(0.5, 1 - 0.02 / H), handlelength=2.3,
                     columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25)

    save(fig, name, exts=("pdf", "png"))
    save_panels(fig, [("legend", [leg]), ("a", [ax_d]), ("b", [ax_e]), ("c", [ax_f])], name)
    if name != NAME:           # the figure without the shallow sites: its numbers only
        six_site_macros(M, policies, sites)
        return 0

    # ------------------------------------------------------------------ numbers and table rows
    nums = {"patterns": M, "policies": [{k: v for k, v in p.items() if k != "run"} for p in policies]}
    (PAPER_C / "output" / "cur5_benchmark_numbers.json").write_text(json.dumps(nums, indent=1))
    rows, last = [], None
    head = {"blind": "No sonar", "sonar": "Sonar", "known": "Source position known"}
    for k in METHODS:
        if k not in M:
            continue
        m, grp = M[k], METHODS[k][5]
        if grp != last:
            rows.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{head[grp]}}}}}\\")
            last = grp
        rows.append(f"{METHODS[k][0]} & {m['success_deep_pct']:.0f} & {m['success_shelf_pct']:.0f} & {m['success_shallow_pct']:.0f} & "
                    f"{m['success_pct']:.1f} & {m['median_steps']:.0f} & {m['mean_steps']:.0f} & {m['within200_pct']:.0f}\\\\")
    by_stage: dict = {}
    for p in policies:
        by_stage.setdefault(p["stage"], []).append(p)
    if by_stage:
        rows.append(r"\multicolumn{8}{l}{\emph{Trained policy, mean over benchmarked seeds}}\\")
    for stage, ps in by_stage.items():
        a = {q: float(np.mean([p["m"][q] for p in ps])) for q in ps[0]["m"]}
        nm = STAGE_NAME.get(stage, stage)
        what = f"{nm}, interim, {len(ps)} seed{'s' if len(ps) > 1 else ''}" if any(p.get("interim") for p in ps) else f"{nm}, {len(ps)} seeds"
        rows.append(f"{what} & {a['success_deep_pct']:.0f} & {a['success_shelf_pct']:.0f} & {a['success_shallow_pct']:.0f} & "
                    f"{a['success_pct']:.1f} & {a['median_steps']:.0f} & {a['mean_steps']:.0f} & {a['within200_pct']:.0f}\\\\")
    (PAPER / "table_cur5_benchmark.tex").write_text("% generated by experiments/paper_c/figures/fig_cur5_benchmark.py; do not edit\n"
                                                    "\\def\\benchmarkrows{%\n" + "\n".join(rows) + "\n}\n")
    missing = [METHODS[k][0] for k in METHODS if k not in M]
    print("  drawn:", list(M), "| policies:", [p["label"] for p in policies], "| missing:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or main(NAME + "_six", SITES[:6]))
