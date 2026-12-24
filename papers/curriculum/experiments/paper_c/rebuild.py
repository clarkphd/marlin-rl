#!/usr/bin/env python
"""Rebuild every macro file, generated table and figure of Paper C from the stored records.

Runs the producer scripts in dependency order. Each writes into build/paper/ (paths.PAPER): the macro files
numbers_*.tex at the top, the figures, panel files and *_numbers.json under figures/generated/. Nothing is trained
and no episode is run: the scripts read the benchmark records, the training record and the caches of the data
archive (README.md). Then run verify.py to compare the result with the submitted paper (reference/paper/).

  python rebuild.py                 every step, in order
  python rebuild.py --list          the steps, with what each writes
  python rebuild.py --only paper_bench paper_extra_bench
  python rebuild.py --from paper_justify

A failed step is reported and the rest continue; the exit status is the number of failed steps. The log of each
step is build/logs/<step>.log.

Upstream numbers. A few macro scripts read *_numbers.json files written by figure scripts of the earlier programme
whose figures are not in this paper (figures/fig_pcv4_*.py, fig_cur5_*.py). Some of those scripts need the
simulator and hours of acoustic computation. The rebuild copies these files from reference/paper/ first
(UPSTREAM below), so the macros that depend on them are recomputed from the same inputs the paper used. Their
scripts are in figures/ and can be rerun separately.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

# figure-script numbers read by macro scripts; copied from reference/paper/figures/generated before the steps run
UPSTREAM = [
    "baselines_numbers.json", "typology_numbers.json", "cur5_numbers.json", "cur5_estimate_origin_numbers.json",
    "pcv4_numbers.json", "pcv4_mismatch_numbers.json", "pcv4_mismatch_summary_numbers.json",
    "pcv4_significance_numbers.json", "pcv4_training_numbers.json", "pcv4_sites_pl_numbers.json",
    "pcv4_ssp_sampling_numbers.json", "pcv4_behaviour_numbers.json", "pcv4_learning_numbers.json",
    "pcv4_paths_numbers.json", "pcv4_ssp_fit_numbers.json",
]

# (script, arguments, what it writes into build/paper). Order: scripts that read another step's output come after it.
STEPS: list[tuple[str, list[str], str]] = [
    # --- sites, training and budgets
    ("paper_sites.py", ["--from-json"], "numbers_paper_sites.tex"),
    ("paper_sites_bystage.py", [], "numbers_paper_sites_bystage.tex"),
    ("paper_design.py", [], "numbers_paper_design.tex"),
    ("paper_budget.py", [], "numbers_paper_budget.tex"),
    ("paper_nodecost.py", [], "numbers_paper_nodecost.tex"),
    ("paper_sediment.py", [], "numbers_paper_sediment.tex"),
    ("paper_sitecurves.py", [], "numbers_paper_sitecurves.tex"),
    ("analysis_4b4a/s4b_vs_s4a_macros.py", [], "numbers_paper_s4b4a.tex"),
    ("paper_s4d_bench.py", [], "numbers_paper_s4d_bench.tex"),
    # --- profile sets, estimate error and the forecast check
    ("spacetime_macros.py", [], "numbers_spacetime.tex"),
    ("volume_macros.py", [], "numbers_volume.tex"),
    ("refgap_macros.py", [], "numbers_refgap.tex"),
    ("grid_macros.py", [], "numbers_grid.tex"),
    ("review8_macros.py", [], "numbers_paper_review8_grid.tex"),
    ("paper_estgrid.py", [], "numbers_paper_estgrid.tex"),
    ("paper_forecastcheck.py", [], "numbers_paper_forecastcheck.tex"),
    ("prog3_macros.py", [], "numbers_prog3.tex"),
    ("pcv4_macros.py", [], "numbers_pcv4.tex"),
    ("pl_summary_groups.py", [], "numbers_pl_summary_groups.tex"),
    ("cur5_macros.py", [], "numbers_cur5.tex"),
    ("behaviour_macros.py", [], "numbers_behaviour.tex"),
    # --- benchmark
    ("paper_bench.py", [], "numbers_paper_bench.tex, figures/generated/paper_bench_table_proposal.tex"),
    ("paper_extra_bench.py", [], "numbers_paper_extra_bench.tex, figures/generated/paper_bench_table_extra.tex"),
    ("paper_physicscheck.py", [], "numbers_paper_physicscheck.tex"),
    ("paper_sitespec.py", [], "numbers_paper_sitespec.tex"),
    ("paper_matchedwalk.py", [], "numbers_paper_matchedwalk.tex"),
    ("paper_clsinputs.py", [], "numbers_paper_clsinputs.tex"),
    ("analysis_4b4a/r3_extra_macros.py", [], "numbers_paper_r3extra.tex"),
    ("paper_tracks.py", [], "numbers_paper_tracks.tex"),
    # --- sound speed mismatch
    ("paper_mismatch.py", [], "numbers_paper_mismatch.tex"),
    ("paper_justify.py", [], "numbers_paper_justify.tex"),
    ("paper_uncertainty.py", [], "numbers_paper_uncertainty.tex"),
    # --- figures (and the macros they write)
    ("figures/fig_paper_sites.py", [], "figures/generated/paper_sites_*"),
    ("figures/fig_paper_regimes.py", [], "numbers_paper_figregimes.tex, figures/generated/paper_regimes_*"),
    ("figures/fig_paper_regimetracks.py", [], "numbers_paper_figregimetracks.tex, figures/generated/paper_regimetracks_*"),
    ("figures/fig_paper_actionobs.py", [], "numbers_paper_figactionobs.tex, figures/generated/paper_actionobs_*"),
    ("figures/fig_paper_sampling.py", [], "numbers_paper_figsampling.tex, figures/generated/paper_sampling_*"),
    ("paper_esterror.py", [], "numbers_paper_esterror.tex"),
    ("figures/fig_paper_sampling2.py", ["--main"], "figures/generated/paper_sampling_main_*"),
    ("figures/fig_paper_forecastcheck.py", [], "figures/generated/paper_forecastcheck_*"),
    ("figures/fig_paper_pmm_inputs.py", [], "figures/generated/paper_pmm_inputs_*"),
    ("figures/fig_paper_sitespec_groups.py", [], "figures/generated/paper_sitespec_groups_*"),
    ("figures/fig_paper_bench.py", [], "figures/generated/paper_bench_*"),
    ("figures/fig_paper_budget.py", [], "figures/generated/paper_budget_*"),
    ("figures/fig_paper_compute.py", [], "numbers_paper_figcompute.tex, output/paper_compute.json"),
    ("paper_s4d_interim.py", ["--json"], "numbers_paper_s4d.tex, the S4-ablation arm, figures/generated/paper_compute_*"),
    ("figures/fig_cur5_losschange.py", [], "numbers_losschange.tex, figures/generated/cur5_losschange*"),
    ("figures/fig_cur5_dcloss.py", [], "figures/generated/cur5_dcloss_*"),
    ("figures/fig_cur5_design.py", [], "figures/generated/cur5_design*"),
    ("figures/fig_cur5_water_estimate.py", [], "numbers_water.tex, figures/generated/cur5_water_estimate*"),
    ("paper_single_values.py", [], "numbers_paper_single.tex"),
    # --- last: reads the macro files of several steps above
    ("paper_revision_macros.py", [], "numbers_paper_revision.tex"),
]


# These read the sediment class of every cell, which is not redistributed (papers/DATA.md).
NEEDS_SEDIMENT = {"paper_sites_bystage", "fig_paper_actionobs"}


def sediment_here() -> bool:
    folder = os.environ.get("MARLIN_SEDIMENT_DIR") or paths.SIM / "src" / "marlin" / "data" / "assets"
    return (Path(folder).expanduser() / "stitched_data.npy").exists()


def name(script: str) -> str:
    return Path(script).stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the steps and stop")
    ap.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps (script stems)")
    ap.add_argument("--from", dest="start", metavar="STEP", help="run from this step to the end")
    ap.add_argument("--no-upstream", action="store_true", help="do not copy the upstream numbers files")
    a = ap.parse_args()

    if a.list:
        for i, (s, args, writes) in enumerate(STEPS, 1):
            print(f"{i:2d}  {s} {' '.join(args)}\n      -> {writes}")
        return 0

    steps = STEPS
    if a.only:
        steps = [st for st in STEPS if name(st[0]) in a.only]
        unknown = set(a.only) - {name(st[0]) for st in steps}
        if unknown:
            ap.error(f"unknown steps: {sorted(unknown)}")
    if a.start:
        idx = [name(st[0]) for st in STEPS].index(a.start)
        steps = STEPS[idx:]

    gen = paths.FIG_OUT
    gen.mkdir(parents=True, exist_ok=True)
    (paths.PAPER / "sections_new").mkdir(exist_ok=True)   # text fragments some scripts write beside the macros
    logs = HERE / "build" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not a.no_upstream:
        for f in UPSTREAM:
            src = paths.REFERENCE / "figures" / "generated" / f
            if src.exists() and not (gen / f).exists():
                shutil.copy2(src, gen / f)

    env = dict(os.environ, PAPERC_PAPER=str(paths.PAPER), MPLBACKEND="Agg")
    failed, skipped = [], []
    for i, (script, args, _) in enumerate(steps, 1):
        path = HERE / script
        if name(script) in NEEDS_SEDIMENT and not sediment_here():
            print(f"[{i:2d}/{len(steps)}] {script:42s}      -    skipped: needs the sediment classes (MARLIN_SEDIMENT_DIR; see papers/DATA.md)", flush=True)
            skipped.append(script)
            continue
        t0 = time.time()
        with open(logs / f"{name(script)}.log", "w") as log:
            r = subprocess.run([paths.PYTHON, path.name, *args], cwd=path.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        status = "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode}; see build/logs/{name(script)}.log)"
        print(f"[{i:2d}/{len(steps)}] {script:42s} {dt:6.0f} s  {status}", flush=True)
        if r.returncode:
            failed.append(script)
    print(f"\n{len(steps) - len(failed) - len(skipped)} of {len(steps)} steps ran; output in {paths.PAPER}")
    if failed:
        print("failed: " + ", ".join(failed))
    if steps is STEPS:
        # reproduce.py looks for this file, so that a rebuild with a failed step is not repeated before every figure
        (HERE / "build" / "rebuilt.txt").write_text(f"failed: {failed}\nskipped: {skipped}\n")
    print("next: python verify.py")
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())
