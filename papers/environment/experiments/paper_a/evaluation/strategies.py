"""The trained Range-independent policies against search strategies on shared
held-out episodes at ATL3: the strategy comparison table of the paper.

Every strategy runs the same 100 episodes (seeds 7000-7099: start position
and source position drawn from the training distributions; none used
in training or its periodic evaluation) in the ATL3 task environment the
policies were trained in, rebuilt from the stored training record at the
converged depth step of the parabolic-equation solver.

Strategies (registry names in ``marlin.baselines``):
  lawnmower, spiral            sensor-blind coverage patterns (area forms)
  contact_investigation        lawnmower until first contact, then an IAMSAR
                               expanding square about the contact point
  bayes_myopic                 set-elimination belief on a source grid, myopic
                               maximum-expected-detection move (Stone 2004)
  random_search                Koopman random search: 20 km straight legs
  random, gradient, transit    trivial and reactive baselines
  oracle                       full-information reference

Trained policies: the ten seeds' final models, each on all 100 episodes, and
the same policies with the signal-to-noise ratio (SNR) entries of the
observation zeroed at inference (the "deaf" ablation), which tests whether
the policy uses the acoustic contact.

Per episode: success, steps, path length, termination reason, whether the
platform is in contact on its first step, detecting steps before arrival,
first-detection step, steps held at the boundary.

Per strategy: success with its Wilson 95 % interval; per-seed rates and the
interquartile mean over seeds with a percentile bootstrap (B = 10 000) for
the trained policy; steps to arrival as the conditional median (with n), the
median over all episodes with failures at the battery cap, and the mean with
failures censored at the cap; the cumulative fraction arrived against step;
paired comparisons against the trained policy on the shared episodes.

Field statistics at the task's operating point: fraction of episodes in
contact at the first step, fraction of the domain in contact for each
episode's source at the platform depth, and the definite-range sweep width
2 R_max(z) at 100 m and at the depth of greatest detection coverage.

With ``--setting range_dependent`` the same episodes are stepped over the
GEBCO seabed of the ATL3 box, one parabolic-equation solution per step (the
supplement's Range-dependent comparison); the output files then carry the
suffix ``_rd``.

Reads the ten training runs (``runs.RESULTS``) and, for the Range-dependent
setting, the GEBCO subset of ATL3. Writes, under ``atl3_strategies`` in the
output directory:
  strategies.json        everything above, plus per-episode records
  strategies_rows.tex    the rows of the comparison table
  strategies_numbers.txt the numbers quoted in the text

Heavy: 2 000 policy rollouts and 900 strategy rollouts in the default
setting; in the Range-dependent setting every step of every rollout is one
parabolic-equation solution.

    python -m experiments.paper_a run eval-strategies [--n-episodes 100] [--seed 7]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import paths
from ..runs import MAX_STEPS, RESULTS, STAGE, evaluation_cfg, seed_dirs
from ..stats import B_BOOT, bootstrap_ci, iqm, success_bootstrap, wilson

OUT_DIR = paths.OUTPUT / "atl3_strategies"
CAP_STEPS = 865  # the battery ends an otherwise-unterminated episode on this step

# Track spacing: the definite-range sweep width for ARRIVAL is twice the
# horizontal arrival radius at the platform depth, 2*sqrt(3000^2 - 400^2) =
# 5.95 km; the lawnmower uses the widest spacing that divides the 44 km domain
# into whole lanes within that width, 44/8 = 5.5 km, and the spiral the same pitch.
TRACK_SPACING_M = 5_500.0
# (registry name, table label, information used, constructor params)
SUITE = [
    (
        "lawnmower",
        "Lawnmower (coverage)",
        "position",
        {
            "track_spacing_m": TRACK_SPACING_M,
            "sweep_axis": "y",
            "margin_m": 0.0,
            "corner_start": True,
        },
    ),
    (
        "spiral",
        "Archimedean spiral (coverage)",
        "position",
        {"track_spacing_m": TRACK_SPACING_M, "centre_on_domain": True, "margin_m": 0.0},
    ),
    (
        "contact_investigation",
        "Contact investigation",
        "position, detection indicator",
        {"track_spacing_m": TRACK_SPACING_M},
    ),
    ("bayes_myopic", "Bayesian myopic", "position, detection indicator, field", {}),
    ("random_search", "Random search (Koopman)", "position", {"leg_m": 20_000.0}),
    ("random", "Random action", "none", {}),
    ("gradient", "SNR-gradient ascent", "position, SNR", {"three_d": True}),
    ("transit", "Straight-line transit", "heading", {}),
    ("oracle", "Oracle (non-realisable)", "source position", {}),
]
RD_POLICY_LABEL = "Trained policy, Range-dependent (1 seed)"
SEEDED = {"random", "random_search", "gradient"}  # strategies that draw random numbers
_TRAINED_INFO = "position, SNR"
# Flat 51-vector: location 3, orientation 1, velocity 1, bounds 5, battery 1,
# then ten (x, y, z, snr) history entries: the SNR entries sit at 14, 18, ..., 50.
SNR_OBS_INDICES = [11 + 4 * k + 3 for k in range(10)]


def environment(seed_dir: Path, range_dependent: bool = False):
    """The environment the seed was trained in, at the converged depth step.

    With ``range_dependent`` the same task is stepped in the Range-dependent
    setting: one parabolic-equation solution per step over the GEBCO seabed.
    """
    from marlin.env.marlin_env import MarlinEnv

    return MarlinEnv(evaluation_cfg(seed_dir, STAGE, range_dependent))


def run_episodes(env, act, reset_hook, seeds: list[int], max_steps: int = MAX_STEPS) -> list[dict]:
    """Run one episode per seed; ``act(obs)`` returns the action and
    ``reset_hook()`` is called after each reset. One record per episode."""
    lx, ly = float(env.ocean.x_size), float(env.ocean.y_size)
    records = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        reset_hook()
        pos = env.platform.position.copy()
        path_m, steps, info = 0.0, 0, {}
        n_det, first_det, boundary, contact0 = 0, None, 0, False
        for _ in range(max_steps):
            obs, _r, term, trunc, info = env.step(act(obs))
            new = env.platform.position
            path_m += float(np.linalg.norm(new - pos))
            pos = new.copy()
            steps += 1
            if info.get("detected", False):
                n_det += 1
                if first_det is None:
                    first_det = steps
                if steps == 1:
                    contact0 = True
            if min(pos[0], lx - pos[0]) <= 1.0 or min(pos[1], ly - pos[1]) <= 1.0:
                boundary += 1
            if term or trunc:
                break
        records.append(
            {
                "seed": s,
                "success": info.get("reason") == "reached_source",
                "steps": steps,
                "path_km": path_m / 1000.0,
                "reason": info.get("reason", "unknown"),
                "contact_at_start": contact0,
                "detecting_steps": n_det,
                "first_detection_step": first_det,
                "boundary_steps": boundary,
            }
        )
    return records


def _cumulative(records: list[dict]) -> dict:
    """Fraction of episodes arrived by each step (steps 1..CAP, every fifth)."""
    steps = np.array([r["steps"] for r in records if r["success"]], dtype=int)
    grid = np.arange(1, CAP_STEPS + 1)
    frac = np.searchsorted(np.sort(steps), grid, side="right") / len(records)
    keep = np.r_[np.arange(0, len(grid), 5), len(grid) - 1]
    return {"step": grid[keep].tolist(), "fraction": frac[keep].round(4).tolist()}


def summarise(label: str, records: list[dict], info: str) -> dict:
    """The statistics of one strategy over its episode records (one table row)."""
    n = len(records)
    k = sum(r["success"] for r in records)
    lo, hi = wilson(k, n)
    ok = [r for r in records if r["success"]]
    ok_steps = [r["steps"] for r in ok]
    ok_path = [r["path_km"] for r in ok]
    censored = np.array([r["steps"] if r["success"] else CAP_STEPS for r in records], dtype=float)
    fd = [
        r["steps"] - r["first_detection_step"] for r in ok if r["first_detection_step"] is not None
    ]
    return {
        "label": label,
        "information": info,
        "n": n,
        "successes": k,
        "success_rate": k / n,
        "wilson95": [lo, hi],
        "median_steps_to_arrival": float(np.median(ok_steps)) if ok_steps else None,
        "n_arrivals": len(ok_steps),
        "median_path_km": float(np.median(ok_path)) if ok_path else None,
        "median_steps_all": float(np.median(censored)),
        "mean_steps_censored": float(censored.mean()),
        "contact_at_start": float(np.mean([r["contact_at_start"] for r in records])),
        "arrivals_without_detection": int(sum(1 for r in ok if r["detecting_steps"] == 0)),
        "median_detecting_steps_before_arrival": float(
            np.median([r["detecting_steps"] for r in ok])
        )
        if ok
        else None,
        "median_steps_first_detection_to_arrival": float(np.median(fd)) if fd else None,
        "median_boundary_steps_failures": float(
            np.median([r["boundary_steps"] for r in records if not r["success"]])
        )
        if k < n
        else None,
        "reasons": {
            r_: sum(1 for r in records if r["reason"] == r_)
            for r_ in {r["reason"] for r in records}
        },
        "cumulative_arrival": _cumulative(records),
    }


def paired(policy_by_episode: dict, records: list[dict], label: str, seed: int = 1) -> dict:
    """Paired comparison on the shared episodes: the trained policy (median over
    seeds of its censored steps; per-episode success as the fraction of seeds
    arriving) against one strategy."""
    rng = np.random.default_rng(seed)
    eps = [r["seed"] for r in records]
    pol_steps = np.array([policy_by_episode[e]["steps_median"] for e in eps])
    pol_succ = np.array([policy_by_episode[e]["success_fraction"] for e in eps])
    st_steps = np.array([r["steps"] if r["success"] else CAP_STEPS for r in records], dtype=float)
    st_succ = np.array([float(r["success"]) for r in records])
    d_steps = pol_steps - st_steps
    d_succ = pol_succ - st_succ
    n = len(eps)
    bs = np.array([d_steps[rng.integers(0, n, n)].mean() for _ in range(B_BOOT)])
    bsu = np.array([d_succ[rng.integers(0, n, n)].mean() for _ in range(B_BOOT)])
    return {
        "strategy": label,
        "mean_diff_censored_steps": float(d_steps.mean()),
        "ci95_diff_steps": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "episodes_policy_faster": int((d_steps < 0).sum()),
        "episodes_policy_slower": int((d_steps > 0).sum()),
        "mean_diff_success": float(d_succ.mean()),
        "ci95_diff_success": [float(np.percentile(bsu, 2.5)), float(np.percentile(bsu, 97.5))],
    }


def field_statistics(
    env, source_positions: list[np.ndarray], seeds: list[int] | None = None
) -> dict:
    """Detection coverage and sweep width from the environment's own cached field.

    Each episode's field is solved only to that episode's longest range, so
    the statistics use the longest field among the episodes (the convergence
    zone at 47 km is cut off by a shorter one)."""
    res = env._cached_prop._active.result
    if seeds:
        for s_ in seeds:
            env.reset(seed=s_)
            cand = env._cached_prop._active.result
            if cand.ranges[-1] > res.ranges[-1]:
                res = cand
    pl = np.asarray(res.pl_grid, dtype=float)  # (n_r, n_z)
    r = np.asarray(res.ranges, dtype=float)
    z = np.asarray(res.depths, dtype=float)
    snr = env.cfg.source.source_level_db - pl - env.cfg.noise.level_db
    det = snr >= env.cfg.platform.sensor.threshold_db
    iz100 = int(np.argmin(np.abs(z - 100.0)))
    cover = det.mean(axis=0)
    iz_best = int(np.argmax(cover))

    def r_max(iz):
        hits = np.flatnonzero(det[:, iz])
        return float(r[hits[-1]]) if len(hits) else 0.0

    lx, ly = float(env.ocean.x_size), float(env.ocean.y_size)
    gx, gy = np.meshgrid(np.arange(250.0, lx, 500.0), np.arange(250.0, ly, 500.0), indexing="ij")
    fracs = []
    for src in source_positions:
        rr = np.hypot(gx - src[0], gy - src[1]).ravel()
        ir = np.clip(np.searchsorted(r, rr), 0, len(r) - 1)
        fracs.append(float((det[ir, iz100] & (rr <= r[-1])).mean()))
    hits = np.flatnonzero(det[:, iz100])
    segs = np.split(hits, np.where(np.diff(hits) > 1)[0] + 1) if len(hits) else []
    return {
        "field_extent_km": float(r[-1]) / 1000.0,
        "detecting_intervals_100m_km": [
            (float(r[s_[0]]) / 1000.0, float(r[s_[-1]]) / 1000.0) for s_ in segs
        ],
        "platform_depth_m": float(z[iz100]),
        "r_max_100m_km": r_max(iz100) / 1000.0,
        "sweep_width_100m_km": 2 * r_max(iz100) / 1000.0,
        "coverage_fraction_100m": float(cover[iz100]),
        "best_depth_m": float(z[iz_best]),
        "coverage_fraction_best": float(cover[iz_best]),
        "sweep_width_best_km": 2 * r_max(iz_best) / 1000.0,
        "domain_fraction_in_contact_median": float(np.median(fracs)),
        "domain_fraction_in_contact_range": [float(np.min(fracs)), float(np.max(fracs))],
    }


def add_success_intervals(data: dict) -> dict:
    """Add ``success_boot95`` to every summary: one bootstrap over the test
    episodes for every strategy, and over episodes and policies together for
    the trained policies (see :func:`experiments.paper_a.stats.success_bootstrap`)."""
    n = int(data["n_episodes"])
    for s in data["summaries"]:
        recs = data["episodes"].get(s["label"])
        if not recs:
            continue
        succ = np.array([r["success"] for r in recs], dtype=float)
        if succ.size > n and succ.size % n == 0:
            succ = succ.reshape(-1, n)  # every seed's episodes, seed after seed
        s["success_boot95"] = list(success_bootstrap(succ))
    return data


def table_rows(summaries: list[dict]) -> str:
    """The rows of the comparison table, one per summary in the order given
    (the SNR-zeroed ablation is reported in the text, not in the table)."""
    rows = []
    for s in summaries:
        if s["label"].startswith("Trained policy, SNR zeroed"):
            continue
        lo, hi = s.get("success_boot95", s["wilson95"])
        if s["label"].startswith("Oracle"):
            succ = f"{s['success_rate']:.2f}"
        else:
            succ = f"{s['success_rate']:.2f} ({lo:.2f}--{hi:.2f})"
        med = (
            f"{s['median_steps_to_arrival']:.0f} ({s['n_arrivals']})"
            if s["median_steps_to_arrival"] is not None
            else "-- (0)"
        )
        rows.append(
            f"    {s['label']} & {s['information']} & {succ} & {med} & {s['mean_steps_censored']:.0f} \\\\"
        )
    return "\n".join(rows) + "\n    \\hline\n"


def trained_by_episode(records_per_seed: list[list[dict]], seeds: list[int]) -> dict:
    """Per episode, the trained policy over its seeds: median censored steps
    and the fraction of seeds that arrive (the reference of :func:`paired`)."""
    by_ep = {}
    for i, e in enumerate(seeds):
        recs = [per_seed[i] for per_seed in records_per_seed]
        by_ep[e] = {
            "steps_median": float(
                np.median([r["steps"] if r["success"] else CAP_STEPS for r in recs])
            ),
            "success_fraction": float(np.mean([r["success"] for r in recs])),
        }
    return by_ep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run eval-strategies",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--n-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7, help="episode i uses seed*1000+i")
    parser.add_argument(
        "--setting",
        choices=["range_independent", "range_dependent"],
        default="range_independent",
        help="propagation setting the episodes are stepped in (Range-dependent = over the GEBCO seabed)",
    )
    parser.add_argument(
        "--names", nargs="*", default=None, help="subset of registry names to score"
    )
    parser.add_argument(
        "--skip-ablation", action="store_true", help="do not run the SNR-zeroed policies"
    )
    parser.add_argument(
        "--rd-policy",
        type=Path,
        default=None,
        help="checkpoint of the Range-dependent-trained policy to score as a single-seed row",
    )
    parser.add_argument("--rd-policy-label", default=RD_POLICY_LABEL)
    parser.add_argument(
        "--only-rd-policy",
        action="store_true",
        help="score only --rd-policy and merge it into the existing strategies{suffix}.json",
    )
    args = parser.parse_args(argv)
    seeds = [args.seed * 1000 + i for i in range(args.n_episodes)]
    rd = args.setting == "range_dependent"
    suffix = "_rd" if rd else ""

    from stable_baselines3 import PPO

    from marlin.baselines import create_baseline

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    print(f"  {len(dirs)} trained seeds with a final model")
    field_env = environment(dirs[0])  # Range-independent: holds the field
    env = environment(dirs[0], range_dependent=True) if rd else field_env
    print(f"  stepping in the {args.setting.replace('_', '-')} setting")
    summaries, episodes, per_seed_records = [], {}, {}

    if args.only_rd_policy:
        _score_rd_policy_into_existing(args, suffix, env, seeds)
        env.close()
        if field_env is not env:
            field_env.close()
        return

    sources = []
    for s in seeds:
        field_env.reset(seed=s)
        sources.append(field_env.source.position[:2].copy())

    variants = [("Trained policy", False)] + (
        [] if args.skip_ablation else [("Trained policy, SNR zeroed", True)]
    )
    for variant, mask in variants:
        all_records, per_seed = [], {}  # every seed's episodes in seed order, and by seed
        for d in dirs:
            policy = PPO.load(str(d / STAGE / "model.zip"), device="cpu")

            def act(o, p=policy, m=mask):
                if m:
                    o = o.copy()
                    o[SNR_OBS_INDICES] = 0.0
                return p.predict(o, deterministic=True)[0]

            recs = run_episodes(env, act, lambda: None, seeds)
            per_seed[d.name] = recs
            all_records.extend(recs)
            print(f"    {variant}: {d.name} success {np.mean([r['success'] for r in recs]):.2f}")
        rates = np.array([np.mean([r["success"] for r in recs]) for recs in per_seed.values()])
        s = summarise(f"{variant} ({len(dirs)} seeds)", all_records, _TRAINED_INFO)
        s["per_seed_success"] = {
            k: float(np.mean([r["success"] for r in v])) for k, v in per_seed.items()
        }
        s["per_seed_wilson95"] = {
            k: list(wilson(int(sum(r["success"] for r in v)), len(v))) for k, v in per_seed.items()
        }
        s["iqm_over_seeds"] = iqm(rates)
        s["iqm_ci95_over_seeds"] = list(bootstrap_ci(rates, iqm))
        s["bootstrap_B"] = B_BOOT
        summaries.append(s)
        episodes[s["label"]] = all_records
        per_seed_records[variant] = per_seed
        print(
            f"  {variant}: all seeds {s['success_rate']:.3f}, IQM over seeds {s['iqm_over_seeds']:.3f} "
            f"[{s['iqm_ci95_over_seeds'][0]:.3f}, {s['iqm_ci95_over_seeds'][1]:.3f}], "
            f"censored mean steps {s['mean_steps_censored']:.0f}, contact at start {s['contact_at_start']:.2f}"
        )

    if args.rd_policy is not None:
        s_rd, recs_rd = _score_rd_policy(args, env, seeds)
        summaries.append(s_rd)
        episodes[s_rd["label"]] = recs_rd

    by_ep = trained_by_episode(list(per_seed_records["Trained policy"].values()), seeds)

    paired_rows = []
    if args.rd_policy is not None:
        paired_rows.append(paired(by_ep, episodes[args.rd_policy_label], args.rd_policy_label))
    for name, label, info, params in SUITE:
        if args.names is not None and name not in args.names:
            continue
        if name == "transit":
            policy = create_baseline("transit", env)
        elif name in SEEDED:
            policy = create_baseline(name, env, seed=args.seed, **params)
        elif name == "bayes_myopic":
            policy = create_baseline(name, env, field_env=field_env, **params)
        else:
            policy = create_baseline(name, env, **params)
        recs = run_episodes(env, policy.act, policy.reset, seeds)
        s = summarise(label, recs, info)
        summaries.append(s)
        episodes[label] = recs
        paired_rows.append(paired(by_ep, recs, label))
        print(
            f"  {label}: {s['success_rate']:.2f} (Wilson {s['wilson95'][0]:.2f}-{s['wilson95'][1]:.2f}), "
            f"median steps {s['median_steps_to_arrival']} (n={s['n_arrivals']}), censored mean {s['mean_steps_censored']:.0f}, "
            f"contact at start {s['contact_at_start']:.2f}"
        )
    field = field_statistics(field_env, sources, seeds)
    env.close()
    if field_env is not env:
        field_env.close()
    print("  field:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in field.items()})

    _write_outputs(args, suffix, summaries, paired_rows, field, episodes)


def _write_outputs(
    args, suffix: str, summaries: list, paired_rows: list, field: dict, episodes: dict
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    add_success_intervals({"n_episodes": args.n_episodes, "summaries": summaries, "episodes": episodes})
    (OUT_DIR / f"strategies{suffix}.json").write_text(
        json.dumps(
            {
                "n_episodes": args.n_episodes,
                "seed_base": args.seed,
                "cap_steps": CAP_STEPS,
                "setting": args.setting,
                "track_spacing_m": TRACK_SPACING_M,
                "bootstrap_B": B_BOOT,
                "summaries": summaries,
                "paired_vs_trained": paired_rows,
                "field": field,
                "episodes": episodes,
            },
            indent=2,
        )
    )
    paths.write_table_rows(OUT_DIR, f"strategies_rows{suffix}.tex", table_rows(summaries))
    lines = [f"cap steps {CAP_STEPS}; track spacing {TRACK_SPACING_M / 1000:.1f} km; B {B_BOOT}"]
    for s in summaries:
        lines.append(
            f"{s['label']}: success {s['success_rate']:.3f} Wilson {s['wilson95']}; "
            + (
                f"IQM {s['iqm_over_seeds']:.3f} {s['iqm_ci95_over_seeds']}; per-seed {s['per_seed_success']}; "
                if "iqm_over_seeds" in s
                else ""
            )
            + f"median steps {s['median_steps_to_arrival']} (n {s['n_arrivals']}); median all {s['median_steps_all']}; censored mean {s['mean_steps_censored']:.1f}; "
            + f"contact at start {s['contact_at_start']:.2f}; arrivals without detection {s['arrivals_without_detection']}; "
            + f"median detecting steps before arrival {s['median_detecting_steps_before_arrival']}; median steps first detection to arrival {s['median_steps_first_detection_to_arrival']}; "
            + f"median boundary steps in failures {s['median_boundary_steps_failures']}; reasons {s['reasons']}"
        )
    for p in paired_rows:
        lines.append(
            f"paired vs {p['strategy']}: mean diff censored steps {p['mean_diff_censored_steps']:.1f} CI {p['ci95_diff_steps']}; "
            f"policy faster on {p['episodes_policy_faster']}, slower on {p['episodes_policy_slower']}; "
            f"mean diff success {p['mean_diff_success']:.3f} CI {p['ci95_diff_success']}"
        )
    lines.append(f"field: {field}")
    (OUT_DIR / f"strategies_numbers{suffix}.txt").write_text("\n".join(lines) + "\n")
    print(
        f"  wrote {OUT_DIR / f'strategies{suffix}.json'}, strategies_rows{suffix}.tex, strategies_numbers{suffix}.txt"
    )


def _score_rd_policy(args, env, seeds: list[int]) -> tuple[dict, list[dict]]:
    """Score the Range-dependent-trained checkpoint as a single-seed row."""
    from stable_baselines3 import PPO

    policy = PPO.load(str(args.rd_policy), device="cpu")
    recs = run_episodes(
        env, lambda o: policy.predict(o, deterministic=True)[0], lambda: None, seeds
    )
    s = summarise(args.rd_policy_label, recs, _TRAINED_INFO)
    # Recorded relative to the results directory where it lies inside it, so the
    # figure step finds the same policy on another machine.
    checkpoint = args.rd_policy.resolve()
    if checkpoint.is_relative_to(paths.RESULTS_ROOT.resolve()):
        checkpoint = checkpoint.relative_to(paths.RESULTS_ROOT.resolve())
    s["checkpoint"] = str(checkpoint)
    s["per_seed_success"] = {"seed_42": float(np.mean([r["success"] for r in recs]))}
    print(
        f"  {args.rd_policy_label}: {s['success_rate']:.2f} (Wilson {s['wilson95'][0]:.2f}-{s['wilson95'][1]:.2f}), "
        f"median steps {s['median_steps_to_arrival']} (n={s['n_arrivals']}), censored mean {s['mean_steps_censored']:.0f}"
    )
    return s, recs


def _score_rd_policy_into_existing(args, suffix: str, env, seeds: list[int]) -> None:
    """Add (or replace) the Range-dependent policy row in an existing evaluation."""
    path = paths.require(
        OUT_DIR / f"strategies{suffix}.json",
        "Run the full comparison first: python -m experiments.paper_a run eval-strategies",
    )
    data = json.loads(path.read_text())
    assert data["n_episodes"] == args.n_episodes and data["seed_base"] == args.seed, (
        "episode set differs"
    )
    s_rd, recs_rd = _score_rd_policy(args, env, seeds)
    summaries = [x for x in data["summaries"] if x["label"] != args.rd_policy_label]
    k = max(i for i, x in enumerate(summaries) if x["label"].startswith("Trained policy")) + 1
    summaries.insert(k, s_rd)
    episodes = data["episodes"]
    episodes[args.rd_policy_label] = recs_rd
    trained_label = next(
        x["label"] for x in summaries if x["label"].startswith("Trained policy (")
    )
    trained = episodes[trained_label]  # every seed's episodes, seed after seed
    n_seeds = len(trained) // args.n_episodes
    by_ep = trained_by_episode(
        [trained[j * args.n_episodes : (j + 1) * args.n_episodes] for j in range(n_seeds)], seeds
    )
    paired_rows = [p for p in data["paired_vs_trained"] if p["strategy"] != args.rd_policy_label]
    paired_rows.insert(0, paired(by_ep, recs_rd, args.rd_policy_label))
    _write_outputs(args, suffix, summaries, paired_rows, data["field"], episodes)


if __name__ == "__main__":
    main()
