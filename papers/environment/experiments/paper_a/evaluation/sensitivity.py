"""How far the source frequency or the sound-speed profile can move before the
ATL3 policies fail: the sensitivity table and figure of the paper.

The ten final Range-independent policies are scored on 20 test episodes
(seeds 7000-7019) in the Range-independent setting of the training scenario
(flat 4924 m seabed, one profile per episode), which the paper shows gives
the same success as the Range-dependent setting at ATL3:

  frequency sweep   the source frequency alone is changed from the 15 Hz of
                    training (10 to 50 Hz); the field is re-solved at each
                    frequency and the detection footprint reported;
  profile sweep     each episode's profile is the median of the training
                    profiles plus alpha times a sampled day's anomaly, alpha
                    from 0 (training) to 8 (eight times the natural
                    day-to-day variability of the site); the root-mean-square
                    (RMS) change of the profile over the water column is
                    reported alongside success.

  task values       (``--task-values``) four values of the search task are
                    changed at test time, each alone: the source level
                    (180 to 200 dB), the source depth (100 to 1000 m), the
                    platform start depth (50 to 400 m) and the arrival radius
                    (1 to 3 km). The horizontal positions of every episode
                    are those of the unchanged task.

Reads the ten training runs. Writes, under ``atl3_sensitivity`` in the output
directory, ``sensitivity.json``, ``sensitivity_rows.tex`` and the two panels
``frequency.pdf`` and ``profile.pdf``; with ``--task-values``,
``task_values.json`` and ``task_value_rows.tex`` instead.

Heavy: 3 600 policy rollouts and one field solution per frequency
(``--task-values``: 2 800 rollouts, about ten minutes).
``--figure-only`` redraws the two panels from ``sensitivity.json`` in seconds.

    python -m experiments.paper_a run eval-sensitivity [--figure-only | --task-values]
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from ..numerics import converged
from ..runs import RESULTS, STAGE, seed_dirs, stored_env_config
from ..stats import wilson
from ..style import COLORS, TEXT_WIDTH_IN, apply_style, save_panel
from .strategies import field_statistics, run_episodes

GROUP = "atl3_sensitivity"
OUT = paths.OUTPUT / GROUP
FREQS = [10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 40.0, 50.0]
ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
SEEDS = [7000 + i for i in range(20)]
_SEABED_M = 4924.0  # the flat seabed of the training scenario
# Test-time sweeps of task values: (heading of the table group, config path,
# values, the value of training, label format, divisor of the printed value).
TASK_VALUES = [
    (
        "Source level",
        ("source", "source_level_db"),
        [180.0, 185.0, 190.0, 195.0, 200.0],
        190.0,
        "{:g}~dB",
        1.0,
    ),
    (
        "Source depth",
        ("source", "random_depth_m"),
        [100.0, 250.0, 500.0, 750.0, 1000.0],
        500.0,
        "{:g}~m",
        1.0,
    ),
    (
        "Platform start depth",
        ("platform", "random_depth_m"),
        [50.0, 100.0, 200.0, 400.0],
        100.0,
        "{:g}~m",
        1.0,
    ),
    (
        "Arrival radius",
        ("termination", "min_range_m"),
        [1000.0, 2000.0, 3000.0],
        3000.0,
        "{:g}~km",
        1000.0,
    ),
]


def _env(eff: dict, frequency: float | None = None, alpha: float | None = None):
    """The training environment at the converged depth step, with the source
    frequency or the scale of the profile anomaly changed."""
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    cfg = converged(json.loads(json.dumps(eff)))
    if frequency is not None:
        cfg["source"]["frequency_hz"] = float(frequency)
    if alpha is not None:
        cfg["ocean"]["ssp_mismatch"]["mismatch_scale"] = float(min(alpha, 1.0))
    env = MarlinEnv(load_config(cfg))
    if alpha is not None and alpha > 1.0:
        env.ocean._mismatch_scale = float(
            alpha
        )  # blend_profile scales the anomaly; the schema caps the config at 1
    return env


def _task_env(eff: dict, path: tuple[str, str], value: float):
    """The training environment at the converged depth step with one task value changed."""
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    cfg = converged(json.loads(json.dumps(eff)))
    cfg[path[0]][path[1]] = float(value)
    return MarlinEnv(load_config(cfg))


def _task_values(eff: dict, policies: dict) -> None:
    """Score the policies with one task value changed at a time; write the JSON and the table rows."""
    res: dict = {"seeds": SEEDS, "n_policies": len(policies), "sweeps": []}
    rows: list[str] = []
    for heading, path, values, trained, fmt, div in TASK_VALUES:
        sweep = {"heading": heading, "key": ".".join(path), "trained": trained, "cases": []}
        # The first heading is written in the supplement itself: a file read by
        # \input cannot begin with \multicolumn.
        if rows:
            rows.append(f"    \\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{heading}}}}} \\\\")
        for v in values:
            env = _task_env(eff, path, v)
            sc = _score(env, policies, SEEDS)
            env.close()
            sc["value"] = v
            sweep["cases"].append(sc)
            label = fmt.format(v / div) + (", as trained" if v == trained else "")
            med = sc["median_steps"] if sc["median_steps"] is not None else float("nan")
            rows.append(
                f"    {label} & {sc['success']:.2f} ({sc['wilson95'][0]:.2f}--{sc['wilson95'][1]:.2f}) & "
                f"{med:g} ({sc['k']}) \\\\"
            )
            print(
                f"  {heading} {fmt.format(v / div)}: success {sc['success']:.2f} "
                f"({sc['wilson95'][0]:.2f}-{sc['wilson95'][1]:.2f}), median steps {sc['median_steps']}",
                flush=True,
            )
        rows.append("    \\hline")
        res["sweeps"].append(sweep)
        (OUT / "task_values.json").write_text(json.dumps(res, indent=2))
    paths.write_table_rows(OUT, "task_value_rows.tex", "\n".join(rows) + "\n")
    print("  wrote task_values.json and task_value_rows.tex", flush=True)


def _score(env, policies: dict, seeds: list[int]) -> dict:
    """Success of all policies on the episodes; failures count as the longest episode run."""
    recs = []
    for pname, pol in policies.items():
        for r in run_episodes(
            env, lambda o, p=pol: p.predict(o, deterministic=True)[0], lambda: None, seeds
        ):
            r["policy"] = pname
            recs.append(r)
    k = sum(r["success"] for r in recs)
    arr = [r["steps"] for r in recs if r["success"]]
    cap = max(r["steps"] for r in recs)
    per_seed = {
        p: float(np.mean([r["success"] for r in recs if r["policy"] == p])) for p in policies
    }
    return {
        "n": len(recs),
        "k": k,
        "success": k / len(recs),
        "wilson95": list(wilson(k, len(recs))),
        "median_steps": float(np.median(arr)) if arr else None,
        "mean_steps_censored": float(np.mean([r["steps"] if r["success"] else cap for r in recs])),
        "per_seed": per_seed,
    }


def _profile_change(env, seeds: list[int]) -> dict:
    """RMS change of the effective profile from the median, over the water column and 0-1000 m."""
    med = env.ocean.get_median_ssp()
    z = env.ocean.z_vals
    water, top = z <= _SEABED_M, z <= 1000.0
    rms_w, rms_t, mx = [], [], []
    for s in seeds:
        env.reset(seed=s)
        c = env.ocean._range_independent_profile
        d = c - med
        rms_w.append(float(np.sqrt(np.mean(d[water] ** 2))))
        rms_t.append(float(np.sqrt(np.mean(d[top] ** 2))))
        mx.append(float(np.max(np.abs(d[water]))))
    return {
        "rms_column_ms": float(np.mean(rms_w)),
        "rms_0_1000_ms": float(np.mean(rms_t)),
        "max_abs_ms": float(np.mean(mx)),
        "rms_column_max_ms": float(np.max(rms_w)),
    }


def _figure(res: dict) -> None:
    """The two panels: success against frequency and against profile change."""
    apply_style()
    # frequency panel
    fig = plt.figure(figsize=(0.48 * TEXT_WIDTH_IN, 1.9))
    ax = fig.add_axes([0.14, 0.24, 0.83, 0.72])
    f = np.array([r["frequency_hz"] for r in res["frequency"]])
    p = np.array([r["success"] for r in res["frequency"]])
    lo = np.array([r["wilson95"][0] for r in res["frequency"]])
    hi = np.array([r["wilson95"][1] for r in res["frequency"]])
    ax.errorbar(
        f,
        p,
        yerr=[np.maximum(p - lo, 0.0), np.maximum(hi - p, 0.0)],
        color=COLORS["primary"],
        marker="o",
        ms=3.5,
        lw=1.4,
        capsize=2,
    )
    ax.axvline(15.0, color="0.5", lw=0.7, ls=":")
    ax.set_xlabel("Source frequency (Hz)")
    ax.set_ylabel("Success")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(8, 52)
    ax.grid(lw=0.3, alpha=0.4)
    save_panel(fig, GROUP, "frequency")
    plt.close(fig)
    # profile panel
    fig = plt.figure(figsize=(0.48 * TEXT_WIDTH_IN, 1.9))
    ax = fig.add_axes([0.14, 0.24, 0.83, 0.72])
    x = np.array([r["profile_change"]["rms_column_ms"] for r in res["profile"]])
    p = np.array([r["success"] for r in res["profile"]])
    lo = np.array([r["wilson95"][0] for r in res["profile"]])
    hi = np.array([r["wilson95"][1] for r in res["profile"]])
    ax.errorbar(
        x,
        p,
        yerr=[np.maximum(p - lo, 0.0), np.maximum(hi - p, 0.0)],
        color=COLORS["primary"],
        marker="o",
        ms=3.5,
        lw=1.4,
        capsize=2,
    )
    for r, xi, pi in zip(res["profile"], x, p, strict=True):
        if r["alpha"] not in (1.0, 2.0, 4.0, 6.0, 8.0):
            continue
        ax.annotate(
            f"$\\alpha$ = {r['alpha']:g}",
            (xi, pi),
            textcoords="offset points",
            xytext=(0, -11),
            fontsize=6.5,
            ha="center",
        )
    ax.set_xlabel("RMS change of the profile over the water column (m/s)")
    ax.set_ylabel("Success")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.2, 9.2)
    ax.grid(lw=0.3, alpha=0.4)
    save_panel(fig, GROUP, "profile")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run eval-sensitivity",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--figure-only", action="store_true", help="redraw the panels from sensitivity.json"
    )
    parser.add_argument(
        "--task-values",
        action="store_true",
        help="sweep the source level, source depth, start depth and arrival radius instead",
    )
    args = parser.parse_args(argv)
    if args.figure_only:
        path = paths.require(
            OUT / "sensitivity.json", "Run: python -m experiments.paper_a run eval-sensitivity"
        )
        _figure(json.loads(path.read_text()))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    import logging

    logging.disable(logging.WARNING)
    from stable_baselines3 import PPO

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    eff = stored_env_config(dirs[0], STAGE)
    policies = {d.name: PPO.load(str(d / STAGE / "model.zip"), device="cpu") for d in dirs}
    if args.task_values:
        _task_values(eff, policies)
        return
    res = {"seeds": SEEDS, "n_policies": len(policies), "frequency": [], "profile": []}

    for f in FREQS:
        env = _env(eff, frequency=f)
        sources = []
        for s in SEEDS:
            env.reset(seed=s)
            sources.append(env.source.position[:2].copy())
        field = field_statistics(env, sources, SEEDS)
        sc = _score(env, policies, SEEDS)
        sc.update({"frequency_hz": f, "field": field})
        res["frequency"].append(sc)
        print(
            f"  {f:5.1f} Hz: success {sc['success']:.2f} ({sc['wilson95'][0]:.2f}-{sc['wilson95'][1]:.2f}), median steps {sc['median_steps']}, "
            f"domain fraction in contact {field.get('domain_fraction_in_contact_median', float('nan')):.3f}",
            flush=True,
        )
        env.close()
        (OUT / "sensitivity.json").write_text(json.dumps(res, indent=2))

    for a in ALPHAS:
        env = _env(eff, alpha=a)
        change = _profile_change(env, SEEDS)
        sc = _score(env, policies, SEEDS)
        sc.update({"alpha": a, "profile_change": change})
        res["profile"].append(sc)
        print(
            f"  alpha {a:3.1f}: profile RMS {change['rms_column_ms']:.2f} m/s (0-1000 m {change['rms_0_1000_ms']:.2f}, max |dc| {change['max_abs_ms']:.1f}); "
            f"success {sc['success']:.2f} ({sc['wilson95'][0]:.2f}-{sc['wilson95'][1]:.2f}), median steps {sc['median_steps']}",
            flush=True,
        )
        env.close()
        (OUT / "sensitivity.json").write_text(json.dumps(res, indent=2))

    rows = []
    for r in res["frequency"]:
        rows.append(
            f"    {r['frequency_hz']:g}~Hz & -- & {r['success']:.2f} ({r['wilson95'][0]:.2f}--{r['wilson95'][1]:.2f}) & "
            f"{(r['median_steps'] if r['median_steps'] is not None else float('nan')):.0f} ({r['k']}) \\\\"
        )
    for r in res["profile"]:
        rows.append(
            f"    15~Hz, $\\alpha = {r['alpha']:g}$ & {r['profile_change']['rms_column_ms']:.1f} & {r['success']:.2f} ({r['wilson95'][0]:.2f}--{r['wilson95'][1]:.2f}) & "
            f"{(r['median_steps'] if r['median_steps'] is not None else float('nan')):.0f} ({r['k']}) \\\\"
        )
    paths.write_table_rows(OUT, "sensitivity_rows.tex", "\n".join(rows) + "\n    \\hline\n")
    _figure(res)
    print("  wrote sensitivity.json, sensitivity_rows.tex and the panels", flush=True)


if __name__ == "__main__":
    main()
