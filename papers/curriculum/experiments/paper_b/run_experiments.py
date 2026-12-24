#!/usr/bin/env python
"""Paper B — master experiment launcher.

Arms
----
Replication (original reward, legacy promotion protocol; reproduces the
April 2026 spatial study on the v3.1 code with the corrected 112-action
space):

  A1) curriculum            Full spatial curriculum S1->S2->S3      — 5 seeds
  A2) no_curriculum         Baseline (train directly on S3)         — 5 seeds
  A3) skip_s2               Ablation: S1->S3 directly               — 5 seeds

Improved protocol (minimum-time reward = step_penalty -1.0 closing the
loiter exploit, Wilson-LCB promotion at 100 eval episodes, target-task
tracking, retention audit):

  B)  mintime_curriculum    S1->S2->S3->S4->S7a ramp (0.33/0.66/1.0) — 5 seeds
  C)  mintime_no_curriculum Baseline on S3, min-time reward          — 5 seeds
  D)  mintime_s7a_fixed     Ramp-vs-fixed mismatch ablation: reuses
                            B's S1-S4 stage checkpoints per seed, then
                            trains S7a at fixed lambda=1.0 for the same
                            200M mismatch budget                     — 5 seeds

Usage
-----
    # Run one experiment, one seed:
    python experiments/paper_b/run_experiments.py -e mintime_curriculum --seed 42

    # Dry-run (check configs):
    python experiments/paper_b/run_experiments.py --dry-run

    # List experiments:
    python experiments/paper_b/run_experiments.py --list

Outputs land in ``results/<results-root>/<experiment>/seed_<N>/`` with
per-stage ``model.zip``, ``best_model.zip``, ``eval_history.csv``,
``retention.json`` and ``stage_state.json``; completed stages are
skipped on re-invocation, so crashed runs resume by re-running the same
command.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("paper_b.experiments")

HERE = Path(__file__).resolve().parent
CONFIGS_DIR = HERE / "configs"
RESULTS_DIR = HERE / "results"

# ── Experiment registry ──────────────────────────────────────────────

EXPERIMENTS = {
    # — Replication arms (original reward, April 2026 protocol) —
    "curriculum": {
        "config": "spatial_curriculum_s1s2s3.json",
        "env_config": "env_config.json",
        "description": "Replication: spatial curriculum S1->S2->S3 (original reward)",
        "est_hours_per_seed": 4,
    },
    "no_curriculum": {
        "config": "spatial_no_curriculum.json",
        "env_config": "env_config.json",
        "description": "Replication: no-curriculum baseline (original reward)",
        "est_hours_per_seed": 12,
    },
    "skip_s2": {
        "config": "spatial_ablation_skip_s2.json",
        "env_config": "env_config.json",
        "description": "Replication ablation: skip S2 (original reward)",
        "est_hours_per_seed": 4,
    },
    # — Improved arms (minimum-time reward, statistical promotion) —
    "mintime_curriculum": {
        "config": "mintime_curriculum_pipeline.json",
        "env_config": "env_config_mintime.json",
        "description": "Improved pipeline: S1-S4 + S7a severity ramp (min-time reward)",
        "est_hours_per_seed": 30,
        # Target task is the S7a mismatch env (~1.9 s/reset PE re-solve):
        # thin its evaluations so target tracking doesn't dominate the
        # cheap spatial stages' wall-clock.
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "mintime_no_curriculum": {
        "config": "mintime_no_curriculum.json",
        "env_config": "env_config_mintime.json",
        "description": "Improved baseline: direct S3 (min-time reward)",
        "est_hours_per_seed": 12,
    },
    "mintime_s7a_fixed": {
        "config": "mintime_s7a_fixed.json",
        "env_config": "env_config_mintime.json",
        "description": "Ablation: fixed-severity S7a vs ramp (reuses B's S1-S4)",
        "est_hours_per_seed": 14,
        "reuse": {"from": "mintime_curriculum", "n_stages": 4},
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "mintime_atl3_curriculum": {
        "config": "mintime_atl3_pipeline.json",
        "env_config": "env_config_mintime.json",
        "description": "ATL3-region mismatch curriculum: reuses B's S1-S4, then "
                       "S4b bridge (real GEBCO + fixed median) -> severity ramp",
        "est_hours_per_seed": 35,
        "reuse": {"from": "mintime_curriculum", "n_stages": 4},
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "mintime_atl3_combined": {
        "config": "mintime_atl3_combined.json",
        "env_config": "env_config_mintime.json",
        "description": "Ablation: ATL3 world change + lambda=0.33 in ONE stage "
                       "(no bridge) — controlled contrast for the bridge finding",
        "est_hours_per_seed": 8,
        "reuse": {"from": "mintime_curriculum", "n_stages": 4},
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    # — Full-length baselines (Paper A headline +
    #    merged Paper B's opening motivation) —
    "pe_baseline_full": {
        "config": "mintime_pe_baseline_full.json",
        "env_config": "env_config_mintime.json",
        "description": "Full 200M direct cached-PE training, no early stop (Paper A)",
        "est_hours_per_seed": 16,
    },
    "spherical_baseline_full": {
        "config": "mintime_spherical_baseline_full.json",
        "env_config": "env_config_mintime.json",
        "description": "Full 500M direct spherical training, no early stop (Paper A)",
        "est_hours_per_seed": 18,
    },
    "pe_perstep_full": {
        "config": "mintime_pe_perstep_full.json",
        "env_config": "env_config_mintime.json",
        "description": (
            "Full 50M direct PER-STEP (uncached) PE training, no early stop "
            "(Paper A highest-fidelity demonstration). Measured ~42 steps/s "
            "over 8 envs, so budget ~2 weeks; resumable from checkpoints."
        ),
        "est_hours_per_seed": 330,
    },
    "atl3_perstep_full": {
        "config": "mintime_atl3_perstep_full.json",
        "env_config": "env_config_mintime.json",
        "description": (
            "Full 10M direct PER-STEP PE training in the REAL ATL3 "
            "environment (GEBCO bathymetry + per-episode CMEMS profiles "
            "at full natural variability), no early stop. Replaces the "
            "idealised per-step arm as Paper A's highest-fidelity "
            "demonstration; throughput measured by the run itself."
        ),
        "est_hours_per_seed": 999,
    },
    # ── v32 (2026-09-02): ATL3 target environment, CONSTANT-DEPTH start
    #    randomisation (env_config_atl3.json). Paper A's first training
    #    example is atl3_cached_direct; Paper B's curriculum, baselines and
    #    ablations are rebuilt on the same environment. Configs are generated
    #    by configs/build_v32_configs.py. Results root: v32.
    "atl3_cached_direct": {
        "config": "atl3_cached_direct.json",
        "env_config": "env_config_atl3.json",
        "description": (
            "PAPER A first training example / Paper B direct cached-PE "
            "baseline: ATL3 patch, flat seabed at the 4924 m box median, "
            "CMEMS median profile, random x,y at constant depth, 200M "
            "steps, no early stop"
        ),
        "est_hours_per_seed": 50,
    },
    "atl3_spherical_rate": {
        "config": "atl3_spherical_rate.json",
        "env_config": "env_config_atl3.json",
        "description": (
            "Paper A Table 8: training rate of the Spherical setting on the "
            "atl3_cached_direct task, 3M steps (24 Sep 2026)"
        ),
        "est_hours_per_seed": 1,
    },
    "atl3_perstep_direct": {
        "config": "atl3_perstep_direct.json",
        "env_config": "env_config_atl3.json",
        "description": (
            "Paper A cost measurement: atl3_cached_direct with the PE "
            "re-solved every step over the same flat seabed (~200 steps/s "
            "after the 3 Sep 2026 profile-collapse fix). The schema now "
            "requires the GEBCO seabed for a per-step solve on real data, so "
            "this config no longer validates; see atl3_perstep_gebco"
        ),
        "est_hours_per_seed": 140,
    },
    "atl3_perstep_gebco": {
        "config": "atl3_perstep_gebco.json",
        "env_config": "env_config_atl3.json",
        "description": (
            "Paper A Range-dependent run over the real GEBCO seabed of the "
            "ATL3 patch (14 Sep 2026); the flat atl3_perstep_direct run is "
            "kept as the cost measurement only"
        ),
        "est_hours_per_seed": 240,
    },
    "atl3_curriculum": {
        "config": "atl3_curriculum.json",
        "env_config": "env_config_atl3.json",
        "description": "Paper B v32 curriculum: S1-S4 -> S4b ATL3 bridge -> ramp R1-R3",
        "est_hours_per_seed": 60,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "atl3_curriculum_m1": {
        "config": "atl3_curriculum_m1.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C ladder: v32 curriculum (R3 to 40M), M1 multi-site (four training sites), "
                       "M2 Range-dependent shelf; 83-component observation with environmental features",
        "est_hours_per_seed": 25,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_ladder_plainent": {
        "config": "paperc_ladder_plainent.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C ladder with the MARLIN entropy coefficient in every stage (no S1-S2 warm-up): the hedge "
                       "on seeds 43 and 44 while seed 42 trains with the warm-up (16 Oct 2026)",
        "est_hours_per_seed": 28,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_ladder": {
        "config": "paperc_ladder.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C ladder (14 Oct 2026): spatial -> real environment -> random day observed -> dated "
                       "estimates at lags 7/30/90 d -> four sites -> Range-dependent shelf; 83-D observation",
        "est_hours_per_seed": 28,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_ladder_obs51": {
        "config": "paperc_ladder.json",
        "env_config": "env_config_atl3.json",
        "description": "Observation ablation of the Paper C ladder: the same stages with the 51-D MARLIN observation",
        "est_hours_per_seed": 28,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_nomismatch": {
        "config": "paperc_nomismatch.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Mismatch ablation: reuses the ladder's S1-S5, then the day's profile observed for the ramp's realised budget",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder", "n_stages": 5},
        "budget_match": {"from": "paperc_ladder", "stage": 5, "sum_stages": [5, 6, 7]},
    },
    "paperc_ladder_obs51_plainent": {
        "config": "paperc_ladder_obs51_plainent.json",
        "env_config": "env_config_atl3.json",
        "description": "Observation ablation of the plain-coefficient ladder: the same ten stages with the 51-D MARLIN observation "
                       "(no seabed section, no conditioning profile), for H7 against paperc_ladder_plainent on the same seed",
        "est_hours_per_seed": 28,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_direct_m1": {
        "config": "paperc_direct_m1.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C direct baseline: the M1 task from scratch (four sites, RI, lag 90), 150M steps",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_direct_m2": {
        "config": "paperc_direct_m2.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C direct baseline: the M2 task from scratch (two shelf sites, RD, lag 90), 30M steps",
        "est_hours_per_seed": 16,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_direct_r3": {
        "config": "paperc_direct_r3.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C direct baseline: the R3 task from scratch (ATL3, RI, lag 90), 150M steps",
        "est_hours_per_seed": 11,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "paperc_ladder_devlog": {
        "config": "paperc_ladder_devlog.json",
        "env_config": "env_config_atl3_envobs_v2.json",
        "description": "Paper C ladder with the legible (log seabed, asinh profile) encoding; reuses the plain ladder's "
                       "S1-S3 per seed, whose environmental components are zero under either encoding (19 Oct 2026)",
        "est_hours_per_seed": 30,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_plainent", "n_stages": 3},
    },
    "paperc_atl3cont": {
        "config": "paperc_atl3cont.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Paper C control: the plain ladder's S1-R3 reused, then ATL3 alone (lag 90) for M1's 40M budget",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_plainent", "n_stages": 8},
    },
    "paperc_shelf_true": {
        "config": "paperc_shelf_true.json",
        "env_config": "env_config_atl3_envobs_v2.json",
        "description": "Paper C shelf robustness branch: the legible ladder's S1-M1 reused, then the two shelf sites RI at the significant regime with the day's profile observed",
        "est_hours_per_seed": 6,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_devlog", "n_stages": 9},
    },
    "paperc_shelf_lagged": {
        "config": "paperc_shelf_lagged.json",
        "env_config": "env_config_atl3_envobs_v2.json",
        "description": "Paper C shelf robustness branch: the legible ladder's S1-M1 reused, then the two shelf sites RI at the significant regime with a dated estimate up to 90 d old",
        "est_hours_per_seed": 6,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_devlog", "n_stages": 9},
    },
    "paperc_shelf_lambda": {
        "config": "paperc_shelf_lambda.json",
        "env_config": "env_config_atl3_envobs_v2.json",
        "description": "Paper C shelf robustness branch: the legible ladder's S1-M1 reused, then the two shelf sites RI at the significant regime with the lambda blend about the median",
        "est_hours_per_seed": 6,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_devlog", "n_stages": 9},
    },
    "paperc_nomismatch_plainent": {
        "config": "paperc_nomismatch_plainent.json",
        "env_config": "env_config_atl3_envobs.json",
        "description": "Mismatch ablation for the plain-coefficient ladder: reuses paperc_ladder_plainent's S1-S5, then the day's "
                       "profile observed for the ramp's realised budget",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_plainent", "n_stages": 5},
        "budget_match": {"from": "paperc_ladder_plainent", "stage": 5, "sum_stages": [5, 6, 7]},
    },
    "atl3_curriculum_m1_obs51": {
        "config": "atl3_curriculum_m1.json",
        "env_config": "env_config_atl3.json",
        "description": "Observation ablation of the Paper C ladder: same stages with the 51-component "
                       "observation of the MARLIN direct policies (no environmental features)",
        "est_hours_per_seed": 25,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "atl3_no_curriculum": {
        "config": "atl3_no_curriculum.json",
        "env_config": "env_config_atl3.json",
        "description": "Paper B v32 spatial baseline: direct S3 (spherical) to the gate",
        "est_hours_per_seed": 4,
    },
    "atl3_skip_s2": {
        "config": "atl3_skip_s2.json",
        "env_config": "env_config_atl3.json",
        "description": "Paper B v32 ordering ablation: S1 -> S3",
        "est_hours_per_seed": 6,
    },
    "atl3_combined": {
        "config": "atl3_combined.json",
        "env_config": "env_config_atl3.json",
        "description": "Paper B v32 bridge ablation: world change + lambda=0.33 in one stage",
        "est_hours_per_seed": 12,
        "reuse": {"from": "atl3_curriculum", "n_stages": 4},
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "atl3_ramp_fixed": {
        "config": "atl3_ramp_fixed.json",
        "env_config": "env_config_atl3.json",
        "description": (
            "Paper B v32 ramp-vs-fixed ablation: reuses S1-S4b, fixed lambda=1.0 "
            "for the ramp's realised R1+R2+R3 budget (budget_match)"
        ),
        "est_hours_per_seed": 60,
        "reuse": {"from": "atl3_curriculum", "n_stages": 5},
        # Stage index 5 (R_fixed_r100) gets max_timesteps = sum of the
        # sibling seed's realised steps over its stage indices 5, 6, 7.
        "budget_match": {"from": "atl3_curriculum", "stage": 5, "sum_stages": [5, 6, 7]},
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    # ── Paper C programme of 24 Oct 2026 ──
    "pcv4_c1": {
        "config": "pcv4_c1.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C1 (24 Oct 2026): the plain ladder's S1-S3 reused per seed, then median-mode ATL3 "
                       "at 15 Hz and 190 dB with the day's profile observed, split profile encoding",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "paperc_ladder_plainent", "n_stages": 3},
    },
    "pcv4_c2": {
        "config": "pcv4_c2.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C2 (24 Oct 2026): pcv4_c1's S1-S3 + C1 reused per seed, then median-mode PE across "
                       "the four training sites at 15 Hz and 190 dB with the day's profile observed (gate episodes stratified "
                       "by site, day drawn independently of the site), split profile encoding",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv4_c1", "n_stages": 4},
    },
    "pcv4_c2single": {
        "config": "pcv4_c2single.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C2 single-site control (24 Oct 2026): pcv4_c1's S1-S3 + C1 reused per seed, then "
                       "C1's ATL3 stage continued for the steps pcv4_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv4_c1", "n_stages": 4},
        # Stage index 4 (C2single_atl3_median_true) gets max_timesteps = the sibling
        # pcv4_c2 seed's realised steps at its stage index 4 (C2_multisite_median_true).
        "budget_match": {"from": "pcv4_c2", "stage": 4, "sum_stages": [4]},
    },
    "pcv4_c3": {
        "config": "pcv4_c3.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C3 (26 Oct 2026): pcv4_c2's S1-S3, C1 and C2 reused per seed, then full mode "
                       "(every-step PE over the real seabed) across the four training sites, true profile observed",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv4_c2", "n_stages": 5},
    },
    "pcv4_c4lag": {
        "config": "pcv4_c4lag.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C4 lag (26 Oct 2026): pcv4_c3's six stages reused, then full mode across the four "
                       "sites with an estimate 1-90 d old observed (the curriculum's final stage)",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv4_c3", "n_stages": 6},
    },
    "pcv4_c4true": {
        "config": "pcv4_c4true.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C4 true (26 Oct 2026): as C4 lag but the true day observed, budget-matched to C4 lag",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv4_c3", "n_stages": 6},
        "budget_match": {"from": "pcv4_c4lag", "stage": 6, "sum_stages": [6]},
    },
    "pcv4_c4clim": {
        "config": "pcv4_c4clim.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme C4 clim (26 Oct 2026): as C4 lag but the site's training median observed (blind to the "
                       "day), budget-matched to C4 lag",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv4_c3", "n_stages": 6},
        "budget_match": {"from": "pcv4_c4lag", "stage": 6, "sum_stages": [6]},
    },
    "pcv4_direct": {
        "config": "pcv4_direct.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme direct baseline (26 Oct 2026): from scratch, full mode with an estimate 1-90 d old "
                       "observed across the four training sites; checkpoints every 1M for wall-clock-matched scoring",
        "est_hours_per_seed": 36,
    },
    "pcv4_direct_ri": {
        "config": "pcv4_direct_ri.json",
        "env_config": "env_config_atl3_envobs_v3.json",
        "description": "Paper C programme direct Range-independent baseline (31 Oct 2026): from scratch, median-mode PE "
                       "across the four training sites (C2's site blocks) with an estimate 1-90 d old observed, split "
                       "profile encoding; no spherical or single-site stages; gate recorded only, checkpoints every 5M, "
                       "100M cap (PCV_DIRECT_RI_CAP)",
        "est_hours_per_seed": 6,
    },
    # ── Paper C programme under the fixed profile encoding. The Munk column is non-zero under this encoding, so S1-S3
    # are retrained (pcv5_s123) instead of reused from the deviation-encoded ladders; the rest is the pcv4 chain. ──
    "pcv5_s123": {
        "config": "pcv5_s123.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 S1-S3 (31 Oct 2026): the plain ladder's spherical stages with the S1/S2 "
                       "entropy warm-up, trained under the fixed profile encoding (c at 24 fixed depths against c0 = 1500 m/s, "
                       "coarse plus fine sin/cos channels, 139-D observation)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "pcv5_c1": {
        "config": "pcv5_c1.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C1 (31 Oct 2026): pcv5_s123's S1-S3 reused per seed, then median-mode ATL3 "
                       "at 15 Hz and 190 dB with the day's profile observed, fixed profile encoding",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_s123", "n_stages": 3},
    },
    "pcv5_c2": {
        "config": "pcv5_c2.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused per seed, then median-mode PE across "
                       "the four training sites at 15 Hz and 190 dB with the day's profile observed (gate episodes stratified "
                       "by site, day drawn independently of the site), fixed profile encoding",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
    },
    "pcv5_c2single": {
        "config": "pcv5_c2single.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 single-site control (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused per seed, then "
                       "C1's ATL3 stage continued for the steps pcv5_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
        # Stage index 4 (C2single_atl3_median_true) gets max_timesteps = the sibling
        # pcv5_c2 seed's realised steps at its stage index 4 (C2_multisite_median_true).
        "budget_match": {"from": "pcv5_c2", "stage": 4, "sum_stages": [4]},
    },
    # Single-site C2 controls at the other three training sites and two "dose" arms with a pair of sites
    # (31 Oct 2026): C2's task restricted to 1 or 2 sites from C1's checkpoint, each for the steps pcv5_c2's
    # C2 realised on the same seed, so generalisation can be read against 1, 2 and 4 training sites.
    "pcv5_c2single_nepac": {
        "config": "pcv5_c2single_nepac.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 single-site control at NE Pacific (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused "
                       "per seed, then C2's NE Pacific block alone for the steps pcv5_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
        "budget_match": {"from": "pcv5_c2", "stage": 4, "sum_stages": [4]},
    },
    "pcv5_c2single_celtic": {
        "config": "pcv5_c2single_celtic.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 single-site control at the Celtic Sea (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused "
                       "per seed, then C2's Celtic Sea block alone for the steps pcv5_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
        "budget_match": {"from": "pcv5_c2", "stage": 4, "sum_stages": [4]},
    },
    "pcv5_c2single_nwaus": {
        "config": "pcv5_c2single_nwaus.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 single-site control at NW Australia (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused "
                       "per seed, then C2's NW Australia block alone for the steps pcv5_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
        "budget_match": {"from": "pcv5_c2", "stage": 4, "sum_stages": [4]},
    },
    "pcv5_c2dose_deep2": {
        "config": "pcv5_c2dose_deep2.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 dose arm deep2 (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused per seed, then C2 "
                       "restricted to ATL3 + NE Pacific (stratified gate episodes, day independent of the site) for the steps "
                       "pcv5_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
        "budget_match": {"from": "pcv5_c2", "stage": 4, "sum_stages": [4]},
    },
    "pcv5_c2dose_mixed2": {
        "config": "pcv5_c2dose_mixed2.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C2 dose arm mixed2 (31 Oct 2026): pcv5_c1's S1-S3 + C1 reused per seed, then C2 "
                       "restricted to ATL3 + Celtic Sea (stratified gate episodes, day independent of the site) for the steps "
                       "pcv5_c2's C2 realised on the same seed (budget_match)",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c1", "n_stages": 4},
        "budget_match": {"from": "pcv5_c2", "stage": 4, "sum_stages": [4]},
    },
    "pcv5_c3": {
        "config": "pcv5_c3.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C3 (31 Oct 2026): pcv5_c2's S1-S3, C1 and C2 reused per seed, then full mode "
                       "(every-step PE over the real seabed) across the four training sites, true profile observed",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c2", "n_stages": 5},
    },
    "pcv5_c4lag": {
        "config": "pcv5_c4lag.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C4 lag (31 Oct 2026): pcv5_c3's six stages reused, then full mode across the four "
                       "sites with an estimate 1-90 d old observed (the curriculum's final stage)",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c3", "n_stages": 6},
    },
    # The deployment condition of the pcv5 chain is the CMEMS forecast error (31 Oct 2026): C4 sel is the curriculum's
    # final stage (observed_profile "selected", thesis chapter 6's selection-based estimate: an unmodified real pool
    # state matched to the site's sigma_target, per site block from experiments/paper_c/output/sigma_target_sites.json;
    # selection_alpha 2.0, selection_k 20). The true, clim and fc arms (fc: the scaled-anomaly "forecast" estimate, a
    # realisation check) are budget-matched to it, and both direct runs observe the same selection-based estimate.
    "pcv5_c4sel": {
        "config": "pcv5_c4sel.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C4 sel (31 Oct 2026): pcv5_c3's six stages reused, then full mode across the four "
                       "sites with the selection-based estimate observed (an unmodified real pool state matched to the site's "
                       "sigma_target; the curriculum's final stage)",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c3", "n_stages": 6},
    },
    "pcv5_c4fc": {
        "config": "pcv5_c4fc.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C4 fc (31 Oct 2026): as C4 sel but the scaled-anomaly forecast estimate observed "
                       "(the truth moved towards a random other training day to the site's sigma_target), a realisation check, "
                       "budget-matched to C4 sel",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c3", "n_stages": 6},
        "budget_match": {"from": "pcv5_c4sel", "stage": 6, "sum_stages": [6]},
    },
    "pcv5_c4true": {
        "config": "pcv5_c4true.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C4 true (31 Oct 2026): as C4 sel but the true day observed, budget-matched to C4 sel",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c3", "n_stages": 6},
        "budget_match": {"from": "pcv5_c4sel", "stage": 6, "sum_stages": [6]},
    },
    "pcv5_c4clim": {
        "config": "pcv5_c4clim.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 C4 clim (31 Oct 2026): as C4 sel but the site's training median observed (blind to "
                       "the day), budget-matched to C4 sel",
        "est_hours_per_seed": 12,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
        "reuse": {"from": "pcv5_c3", "n_stages": 6},
        "budget_match": {"from": "pcv5_c4sel", "stage": 6, "sum_stages": [6]},
    },
    "pcv5_direct": {
        "config": "pcv5_direct.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 direct baseline (31 Oct 2026): from scratch, full mode with the selection-based "
                       "estimate observed (the deployment condition, an unmodified real pool state matched to the site's "
                       "sigma_target) across the four training sites, fixed profile encoding; checkpoints every 1M for "
                       "wall-clock-matched scoring",
        "est_hours_per_seed": 36,
    },
    "pcv5_direct_ri": {
        "config": "pcv5_direct_ri.json",
        "env_config": "env_config_atl3_envobs_v4.json",
        "description": "Paper C programme pcv5 direct Range-independent baseline (31 Oct 2026): from scratch, median-mode PE "
                       "across the four training sites (C2's site blocks) with the selection-based estimate observed "
                       "(sigma_target per site), fixed profile encoding; no spherical or single-site stages; gate recorded only, "
                       "checkpoints every 5M, 100M cap (PCV_DIRECT_RI_CAP)",
        "est_hours_per_seed": 6,
    },
    # ── prog-v2: Paper C revised programme (3 Nov 2026; PaperC_CurriculumSimToReal/PLAN_revised_programme_2026-11-03.md
    # sections 2-4). Configs from configs/build_prog2_configs.py; env_config_prog_v2.json is the 143-value observation
    # (the 51 MARLIN values, the 16-value seabed section, the 72-value fixed profile encoding, 4 date-time values).
    # Every stage: gate lcb95 >= 0.70 and mean return >= 200 at two consecutive evaluations on alternating disjoint
    # 100-episode sets A and B; the E1 and E2 stages train past the gate to a plateau (5 evaluations without a new best
    # lower bound once 20 have run) or their cap, keeping the gate checkpoint (gate_model.zip). A reuse with
    # require_promoted refuses to start from a stage that is missing, unfinished or not promoted. ──
    "prog2_e0a": {
        "config": "prog2_e0a.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E0a (Stage 1): Range-independent ATL3 from scratch, the MARLIN task and "
                       "hyperparameters with the 143-value observation, the day's true profile observed; to the gate, 200M cap",
        "est_hours_per_seed": 6,
    },
    "prog2_e0b": {
        "config": "prog2_e0b.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E0b: spherical S3 (random start and source) from scratch to its gate, then Stage 1 "
                       "(Range-independent ATL3) to its gate",
        "est_hours_per_seed": 8,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "prog2_e0c": {
        "config": "prog2_e0c.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E0c: the spherical ladder S1 (fixed/fixed) -> S2 (fixed/random) -> S3, then Stage 1, "
                       "each to its gate",
        "est_hours_per_seed": 9,
        "target_eval_episodes": 30,
        "target_eval_every": 4,
    },
    "prog2_e1a": {
        "config": "prog2_e1a.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E1-A: from E0a's gate checkpoint, Range-independent PE over all nine sites (training "
                       "block) to the plateau, 200M cap; the nine-site gate checkpoint is kept",
        "est_hours_per_seed": 12,
        "reuse": {"from": "prog2_e0a", "n_stages": 1, "require_promoted": True, "gate_model": True},
    },
    "prog2_e1b": {
        "config": "prog2_e1b.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E1-B: Range-independent PE over all nine sites from scratch to the plateau, 200M cap; "
                       "the nine-site gate checkpoint is kept",
        "est_hours_per_seed": 12,
    },
    "prog2_e2a": {
        "config": "prog2_e2a.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E2-A: from E1-A's nine-site gate checkpoint, Range-dependent PE over the real seabed "
                       "at all nine sites to the plateau, 30M cap, evaluation every 1M",
        "est_hours_per_seed": 45,
        "reuse": {"from": "prog2_e1a", "n_stages": 2, "require_promoted": True, "gate_model": True},
    },
    "prog2_e2b": {
        "config": "prog2_e2b.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E2-B: from E1-B's nine-site gate checkpoint, Range-dependent PE over the real seabed "
                       "at all nine sites to the plateau, 30M cap, evaluation every 1M",
        "est_hours_per_seed": 45,
        "reuse": {"from": "prog2_e1b", "n_stages": 1, "require_promoted": True, "gate_model": True},
    },
    "prog2_e2c": {
        "config": "prog2_e2c.json",
        "env_config": "env_config_prog_v2.json",
        "description": "Paper C prog-v2 E2-C: Range-dependent PE over the real seabed at all nine sites from scratch, to the "
                       "plateau or the 30M cap (the single-stage baseline)",
        "est_hours_per_seed": 45,
    },
}

DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def _config_seeds(experiment_names: list[str]) -> list[int] | None:
    """The ``training.seeds`` list of the selected experiment's config, when one is set."""
    if len(experiment_names) != 1:
        return None
    cfg_path = CONFIGS_DIR / EXPERIMENTS[experiment_names[0]]["config"]
    try:
        seeds = json.loads(cfg_path.read_text()).get("training", {}).get("seeds")
    except (OSError, ValueError):
        return None
    return [int(s) for s in seeds] if seeds else None
DEFAULT_RESULTS_ROOT = "v31"


def _reuse_completed_stages(
    exp: dict, experiment_name: str, seed: int, results_root: Path, save_dir: Path
) -> None:
    """Copy completed stage dirs from a sibling arm so the runner skips them.

    Only ``model.zip`` and ``stage_state.json`` are copied (the runner's
    skip check needs ``model.zip``); evaluation artifacts stay with the
    originating arm.

    prog-v2 (3 Nov 2026) options of ``exp["reuse"]``, both off by default:
    ``require_promoted`` refuses (raises) unless every reused stage exists,
    is completed and says ``promoted`` in its stage_state.json, instead of
    warning and letting a missing stage train from scratch; ``gate_model``
    copies the LAST reused stage's ``gate_model.zip`` (the checkpoint saved
    when its gate first passed) as that stage's ``model.zip``, so the next
    stage starts from the gate checkpoint of a stage that trained on to its
    plateau. The copy is recorded in ``reused_from.json``.
    """
    reuse = exp.get("reuse")
    if not reuse:
        return
    strict = bool(reuse.get("require_promoted", False))
    use_gate = bool(reuse.get("gate_model", False))
    src_root = results_root / reuse["from"] / f"seed_{seed}"
    if strict:
        _check_reuse_sources(reuse, experiment_name, seed, src_root)
    for i in range(reuse["n_stages"]):
        matches = sorted(src_root.glob(f"stage_{i}_*"))
        if not matches:
            logger.warning(
                "[reuse] %s seed %d: source stage %d missing under %s — "
                "stage will train from scratch.",
                experiment_name,
                seed,
                i,
                src_root,
            )
            continue
        src = matches[0]
        dst = save_dir / src.name
        if (dst / "model.zip").exists():
            continue
        model_file = "gate_model.zip" if (use_gate and i == reuse["n_stages"] - 1) else "model.zip"
        if not (src / model_file).exists():
            logger.warning(
                "[reuse] %s incomplete (no %s) — skipping copy.", src, model_file
            )
            continue
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / model_file, dst / "model.zip")
        if (src / "stage_state.json").exists():
            shutil.copy2(src / "stage_state.json", dst / "stage_state.json")
        if strict or use_gate:
            (dst / "reused_from.json").write_text(json.dumps(
                {"source": str(src / model_file), "experiment": reuse["from"], "seed": seed, "stage_index": i,
                 "copied_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
        logger.info("[reuse] copied %s -> %s", src / model_file, dst / "model.zip")


def _check_reuse_sources(reuse: dict, experiment_name: str, seed: int, src_root: Path) -> None:
    """prog-v2: refuse to start unless every reused stage is complete and promoted (and has its gate model)."""
    problems = []
    for i in range(reuse["n_stages"]):
        matches = sorted(p for p in src_root.glob(f"stage_{i}_*") if p.is_dir())
        if not matches:
            problems.append(f"stage {i}: missing under {src_root}")
            continue
        state_path = matches[0] / "stage_state.json"
        try:
            state = json.loads(state_path.read_text())
        except (OSError, ValueError):
            problems.append(f"{matches[0].name}: no readable stage_state.json")
            continue
        if not state.get("completed") or not state.get("promoted"):
            problems.append(f"{matches[0].name}: completed={state.get('completed')}, promoted={state.get('promoted')}")
        last = i == reuse["n_stages"] - 1
        need = "gate_model.zip" if (last and reuse.get("gate_model")) else "model.zip"
        if not (matches[0] / need).exists():
            problems.append(f"{matches[0].name}: no {need}")
    if problems:
        raise RuntimeError(
            f"[reuse] {experiment_name} seed {seed} needs every reused stage of {reuse['from']} completed and promoted: "
            + "; ".join(problems)
        )


def _match_budget(
    exp: dict, experiment_name: str, seed: int, results_root: Path, stages: list
) -> None:
    """Set one stage's ceiling to a sibling experiment's realised step count.

    ``exp["budget_match"] = {"from", "stage", "sum_stages"}``: the stage at
    index ``stage`` gets ``max_timesteps`` equal to the sum of
    ``timesteps_used`` over the sibling's ``stage_state.json`` files at
    ``sum_stages`` (same seed). Used by the ramp-vs-fixed ablation so the
    fixed-severity stage trains for exactly the budget the ramp realised
    (EXPERIMENT_PLAN.md amendment 3, 10 Jul 2026). If any sibling stage is
    missing or incomplete the config ceiling is kept and a warning logged.
    """
    spec = exp.get("budget_match")
    if not spec:
        return
    src_root = results_root / spec["from"] / f"seed_{seed}"
    total = 0
    for i in spec["sum_stages"]:
        matches = sorted(src_root.glob(f"stage_{i}_*/stage_state.json"))
        state = None
        if matches:
            with open(matches[0], encoding="utf-8") as f:
                state = json.load(f)
        if not state or not state.get("completed"):
            logger.warning(
                "[budget_match] %s seed %d: sibling stage %d under %s is missing or "
                "incomplete — keeping the config ceiling (%d steps).",
                experiment_name, seed, i, src_root,
                stages[spec["stage"]].max_timesteps,
            )
            return
        total += int(state["timesteps_used"])
    target = stages[spec["stage"]]
    logger.info(
        "[budget_match] %s seed %d: stage %d '%s' ceiling %d -> %d (realised %s of %s)",
        experiment_name, seed, spec["stage"], target.name, target.max_timesteps,
        total, spec["sum_stages"], spec["from"],
    )
    target.max_timesteps = total
    target.min_timesteps = min(target.min_timesteps, total)


def run_single(
    experiment_name: str,
    seed: int,
    dry_run: bool = False,
    optuna_trials: int = 0,
    optuna_budget: int = 500_000,
    results_root: str = DEFAULT_RESULTS_ROOT,
    disable_wandb: bool = False,
) -> None:
    """Run one experiment for one seed."""
    from marlin.config.loader import load_config, load_training_config
    from marlin.training.curriculum import CurriculumRunner, CurriculumStage

    exp = EXPERIMENTS[experiment_name]
    config_path = CONFIGS_DIR / exp["config"]
    env_config_path = HERE / exp.get("env_config", "env_config.json")
    # 2 Nov 2026: the fixed-encoding programme may point every pcv5 experiment at another env config (the same file for
    # training and, through hf_queue5*.sh, for scoring) without editing the registry: PCV5_ENV_CONFIG=<file name>.
    # The effective config is recorded per stage in env_config.effective.json whichever file is used.
    if experiment_name.startswith("pcv5_") and os.environ.get("PCV5_ENV_CONFIG"):
        env_config_path = HERE / os.environ["PCV5_ENV_CONFIG"]
        logger.info("PCV5_ENV_CONFIG set: %s uses %s", experiment_name, env_config_path.name)

    cfg = load_config(env_config_path)
    t_cfg = load_training_config(config_path)
    if disable_wandb and t_cfg.wandb is not None:
        t_cfg.wandb.enabled = False

    root = RESULTS_DIR / results_root
    save_dir = root / experiment_name / f"seed_{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "═══ Experiment: %s | seed %d | %d stages | env=%s ═══",
        experiment_name,
        seed,
        len(t_cfg.curriculum.stages),
        env_config_path.name,
    )

    # Build stage list from config
    stages = []
    for i, s in enumerate(t_cfg.curriculum.stages):
        trials = 0
        budget = optuna_budget
        if i > 0:
            trials = optuna_trials if optuna_trials > 0 else s.optuna_trials
            budget = optuna_budget if optuna_trials > 0 else getattr(s, "optuna_budget", 500_000)

        stages.append(
            CurriculumStage(
                name=s.name,
                config_overrides=s.env_overrides,
                success_threshold=s.success_threshold,
                min_timesteps=s.min_timesteps,
                max_timesteps=s.timesteps,
                eval_episodes=s.n_eval_episodes,
                eval_freq=s.eval_freq,
                min_reward=s.min_reward,
                promotion_rule=s.promotion_rule,
                required_consecutive=s.required_consecutive,
                early_stop=s.early_stop,
                ent_coef=s.ent_coef,
                zero_untrained_env_inputs=getattr(s, "zero_untrained_env_inputs", False),
                # prog-v2 (3 Nov 2026): alternating gate sets, plateau stop, gate checkpoint (legacy defaults)
                gate_alternate_sets=getattr(s, "gate_alternate_sets", False),
                gate_set_b_offset=getattr(s, "gate_set_b_offset", 500),
                eval_seed_offset=getattr(s, "eval_seed_offset", None),
                plateau_patience=getattr(s, "plateau_patience", None),
                plateau_min_evals=getattr(s, "plateau_min_evals", 20),
                plateau_window=getattr(s, "plateau_window", 1),
                plateau_after_gate=getattr(s, "plateau_after_gate", False),
                save_gate_model=getattr(s, "save_gate_model", False),
                checkpoint_freq=t_cfg.checkpoint.save_freq if t_cfg.checkpoint else 5_000_000,
                optuna_trials=trials,
                optuna_budget=budget,
                optuna_eval_episodes=getattr(s, "optuna_eval_episodes", 30),
            )
        )

    # Target task for tracking: the named stage's overrides
    target_overrides = None
    if t_cfg.curriculum.target_stage:
        named = [s for s in stages if s.name == t_cfg.curriculum.target_stage]
        if not named:
            raise ValueError(
                f"target_stage '{t_cfg.curriculum.target_stage}' not found in stages"
            )
        target_overrides = named[0].config_overrides

    if dry_run:
        for i, s in enumerate(stages):
            logger.info(
                "  Stage %d: %-22s steps=%11d thr=%.0f%% rule=%-5s early_stop=%s",
                i + 1,
                s.name,
                s.max_timesteps,
                s.success_threshold * 100,
                s.promotion_rule,
                s.early_stop,
            )
        if target_overrides is not None:
            logger.info("  Target task: %s", t_cfg.curriculum.target_stage)
        if t_cfg.curriculum.consolidate_to_total:
            logger.info(
                "  Consolidation to %d cumulative steps",
                t_cfg.curriculum.consolidate_to_total,
            )
        if exp.get("reuse"):
            logger.info(
                "  Reuses first %d stages from '%s'",
                exp["reuse"]["n_stages"],
                exp["reuse"]["from"],
            )
        if exp.get("budget_match"):
            _match_budget(exp, experiment_name, seed, root, stages)
        logger.info("DRY RUN — would save to %s", save_dir)
        return

    _reuse_completed_stages(exp, experiment_name, seed, root, save_dir)
    _match_budget(exp, experiment_name, seed, root, stages)

    # Set W&B run name
    if t_cfg.wandb is not None:
        t_cfg.wandb.run_name = f"{results_root}_{experiment_name}_seed{seed}"

    runner = CurriculumRunner(
        base_config=cfg,
        stages=stages,
        training_config=t_cfg,
        seed=seed,
        save_dir=str(save_dir),
        stop_on_failure=t_cfg.curriculum.stop_on_failure,
        target_overrides=target_overrides,
        target_eval_episodes=exp.get("target_eval_episodes", 50),
        target_eval_every=exp.get("target_eval_every", 1),
        consolidate_to_total=t_cfg.curriculum.consolidate_to_total,
        retention=True,
    )

    t0 = time.time()
    results = runner.run()
    elapsed = time.time() - t0

    # Save results summary
    summary = {
        "experiment": experiment_name,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "elapsed_hours": elapsed / 3600,
        "stages": [],
    }
    for r in results:
        status = "PROMOTED" if r.promoted else "STOPPED"
        summary["stages"].append({
            "name": r.stage_name,
            "success_rate": r.success_rate,
            "best_success_rate": r.best_success_rate,
            "mean_reward": r.mean_reward,
            "timesteps_used": r.timesteps_used,
            "promoted": r.promoted,
            "stop_reason": r.stop_reason,
            "gate_stage_step": r.gate_stage_step,
        })
        logger.info(
            "  %s: success=%.1f%% (best=%.1f%%) reward=%.1f steps=%d -> %s",
            r.stage_name,
            r.success_rate * 100,
            r.best_success_rate * 100,
            r.mean_reward,
            r.timesteps_used,
            status,
        )

    summary_path = save_dir / "results_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results saved to %s (%.1f hours)", summary_path, elapsed / 3600)


def main():
    parser = argparse.ArgumentParser(
        description="Paper B: run curriculum experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--experiment", "-e",
        choices=list(EXPERIMENTS.keys()),
        default=None,
        help="Run a specific experiment (default: all)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Single seed")
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Seeds to run (default: 42..46)",
    )
    parser.add_argument(
        "--results-root", default=DEFAULT_RESULTS_ROOT,
        help=f"Subdirectory of results/ for outputs (default: {DEFAULT_RESULTS_ROOT})",
    )
    parser.add_argument(
        "--disable-wandb", action="store_true",
        help="Disable W&B logging (recommended for unattended queue runs).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print config only")
    parser.add_argument("--list", action="store_true", help="List experiments")
    parser.add_argument(
        "--optuna-trials", type=int, default=0,
        help="Optuna trials per stage transition",
    )
    parser.add_argument(
        "--optuna-budget", type=int, default=500_000,
        help="Timesteps per Optuna trial",
    )
    args = parser.parse_args()

    if args.list:
        print("\nPaper B experiments")
        print("=" * 72)
        for name, exp in EXPERIMENTS.items():
            print(f"  {name:24s}  {exp['description']}")
            print(f"  {'':24s}  ~{exp['est_hours_per_seed']}h/seed, config: {exp['config']}")
        return

    experiments = [args.experiment] if args.experiment else list(EXPERIMENTS.keys())
    seeds = (
        [args.seed] if args.seed is not None
        else args.seeds if args.seeds is not None
        else _config_seeds(experiments) or DEFAULT_SEEDS
    )

    total_runs = len(experiments) * len(seeds)
    logger.info(
        "Paper B: %d experiment(s) x %d seed(s) = %d runs",
        len(experiments),
        len(seeds),
        total_runs,
    )

    failed = 0
    for exp_name in experiments:
        for seed in seeds:
            try:
                run_single(
                    exp_name,
                    seed,
                    dry_run=args.dry_run,
                    optuna_trials=args.optuna_trials,
                    optuna_budget=args.optuna_budget,
                    results_root=args.results_root,
                    disable_wandb=args.disable_wandb,
                )
            except Exception:
                logger.exception(
                    "FAILED: experiment=%s seed=%d", exp_name, seed
                )
                # Continue with other runs
                failed += 1
                continue

    if failed:
        raise SystemExit(f"{failed} of {total_runs} runs failed; the log above says why")
    logger.info("All experiments complete.")


if __name__ == "__main__":
    main()
