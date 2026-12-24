"""The search patterns of the strategy comparison run at the operating depth
an operator would choose from the propagation-loss map: the depth of greatest
detection coverage (about 1060 m at ATL3 for the 500 m source), reached first
by the steepest dive.

The five position-holding strategies (lawnmower, spiral, contact
investigation, Bayesian myopic, random search) run the same episodes as the
strategy comparison, in the Range-independent setting. The results are merged
into the comparison's ``strategies.json`` under labels suffixed
"at <depth> m" (summaries, per-episode records and the paired comparison
against the trained policy), and the table rows are rewritten in suite order
with each depth variant after its base row: the "at <depth> m" rows of the
strategy comparison table.

Reads ``atl3_strategies/strategies.json`` (the ``eval-strategies`` step) and
the first training run, for the environment. Rewrites
``atl3_strategies/strategies.json`` and ``strategies_rows.tex``.

Moderate: 500 strategy rollouts, none with a parabolic-equation solution per
step.

    python -m experiments.paper_a run eval-strategies-depth [--depth 1062.5]
"""

from __future__ import annotations

import argparse
import json

from .. import paths
from ..runs import RESULTS, STAGE, seed_dirs
from .strategies import (
    OUT_DIR,
    SEEDED,
    SUITE,
    environment,
    paired,
    run_episodes,
    summarise,
    table_rows,
    trained_by_episode,
)

# The strategies that hold a search pattern and so can be given an operating depth.
_DEPTH_SUITE = SUITE[:5]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run eval-strategies-depth",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--depth",
        type=float,
        default=None,
        help="operating depth (m); default: the field's best-coverage depth",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--names", nargs="*", default=None, help="subset of registry names to run")
    parser.add_argument(
        "--no-depth", action="store_true", help="run at the start depth and replace the base rows"
    )
    args = parser.parse_args(argv)
    from marlin.baselines import create_baseline

    path = paths.require(
        OUT_DIR / "strategies.json", "Run: python -m experiments.paper_a run eval-strategies"
    )
    data = json.loads(path.read_text())
    depth = args.depth if args.depth is not None else float(data["field"]["best_depth_m"])
    n = data["n_episodes"]
    seeds = [data["seed_base"] * 1000 + i for i in range(n)]
    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    env = environment(dirs[0])
    trained = next(s for s in data["summaries"] if s["label"].startswith("Trained policy ("))
    records = data["episodes"][trained["label"]]  # every seed's episodes, seed after seed
    by_ep = trained_by_episode(
        [records[j * n : (j + 1) * n] for j in range(len(records) // n)], seeds
    )
    tag = "" if args.no_depth else f" at {depth:.0f} m"
    for name, label, info, params in _DEPTH_SUITE:
        if args.names and name not in args.names:
            continue
        kw = dict(params) if args.no_depth else dict(params, target_depth_m=depth)
        pol = (
            create_baseline(name, env, seed=args.seed, **kw)
            if name in SEEDED
            else create_baseline(name, env, **kw)
        )
        recs = run_episodes(env, pol.act, pol.reset, seeds)
        s = summarise(
            label + tag, recs, info + ("" if args.no_depth else f", depth {depth:.0f} m")
        )
        data["summaries"] = [x for x in data["summaries"] if x["label"] != s["label"]] + [s]
        data["episodes"][s["label"]] = recs
        p = paired(by_ep, recs, label + tag)
        data["paired_vs_trained"] = [
            x for x in data["paired_vs_trained"] if x["strategy"] != p["strategy"]
        ] + [p]
        print(
            f"  {label}{tag}: {s['success_rate']:.2f} (Wilson {s['wilson95'][0]:.2f}-{s['wilson95'][1]:.2f}), "
            f"median steps {s['median_steps_to_arrival']} (n={s['n_arrivals']}), censored mean {s['mean_steps_censored']:.0f}; "
            f"paired diff steps {p['mean_diff_censored_steps']:.0f} {p['ci95_diff_steps']}, faster on {p['episodes_policy_faster']}",
            flush=True,
        )
    env.close()
    (OUT_DIR / "strategies.json").write_text(json.dumps(data, indent=2))
    # Rewrite the rows file from the summaries, in suite order then depth variants.
    order = [lb for _, lb, _, _ in _DEPTH_SUITE]

    def key(x):
        base = x["label"].split(" at ")[0]
        return (
            0
            if x["label"].startswith("Trained policy (")
            else 1 + (order.index(base) if base in order else 50),
            " at " in x["label"],
            x["label"],
        )

    paths.write_table_rows(
        OUT_DIR, "strategies_rows.tex", table_rows(sorted(data["summaries"], key=key))
    )
    print("  merged into strategies.json and strategies_rows.tex")


if __name__ == "__main__":
    main()
