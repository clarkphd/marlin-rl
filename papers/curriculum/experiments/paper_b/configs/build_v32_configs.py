#!/usr/bin/env python
"""Generate the v32 (ATL3, constant-depth) experiment configs.

Run from anywhere: ``python experiments/paper_b/configs/build_v32_configs.py``.
Every v32 config shares one hyperparameter block, one ATL3 ocean block and
one stage ladder, so they are generated rather than hand-copied. Edit this
file, re-run it, and commit the JSON it writes.

Design: Paper A's first training example is direct cached-PE training in the ATL3 patch with the ensemble-median
profile and per-episode random source/platform positions in x and y only (constant depth). Paper B's curriculum,
baselines and ablations are rebuilt on the same environment so its direct-PE baseline IS the Paper A run.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

HYPERPARAMS = {
    "learning_rate": 3.29e-4,
    "ppo_n_steps": 4096,
    "batch_size": 256,
    "ppo_n_epochs": 5,
    "gamma": 0.95,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.00184,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "net_arch": [256, 256],
}

ATL3_FLAT_DEPTH_M = 4924.0
ATL3_OCEAN = {
    "type": "mismatch",
    "region": {"lat_min": -0.2, "lat_max": 0.2, "lon_min": -10.2, "lon_max": -9.8},
    "time": {"year": 2025, "month": 6, "day": 15},
    "gebco_path": None,
    "bathymetry": {"type": "flat", "depth_m": ATL3_FLAT_DEPTH_M},
    "ssp_mismatch": {
        "enabled": True,
        "sigma_target": None,
        "n_profiles": 250,
        "profile_cache": "experiments/paper_b/cache/atl3_train_tb.npz",
        "mismatch_scale": 0.0,
    },
    "resolution": {"horizontal_m": 1000.0},
}

FIXED_SOURCE = [30000.0, 30000.0, 500.0]
FIXED_PLATFORM = [5000.0, 5000.0, 100.0]


def atl3_ocean(scale: float) -> dict:
    o = json.loads(json.dumps(ATL3_OCEAN))
    o["ssp_mismatch"]["mismatch_scale"] = scale
    return o


def spherical(source_pos, platform_pos) -> dict:
    return {
        "propagation": {"model": "spherical"},
        "source": {"frequency_hz": 100.0, "position_m": source_pos},
        "platform": {"position_m": platform_pos},
    }


def cached_pe(ocean: dict | None = None, mode: str = "median", freq_hz: float = 15.0, source_level_db: float | None = None) -> dict:
    src = {"frequency_hz": float(freq_hz), "position_m": "random"}
    if source_level_db is not None:
        src["source_level_db"] = float(source_level_db)
    ov = {
        "propagation": {"model": "pyram", "mode": mode},
        "source": src,
        "platform": {"position_m": "random"},
    }
    if ocean is not None:
        ov["ocean"] = ocean
    return ov


def stage(name, overrides, timesteps, threshold, min_reward, min_timesteps,
          eval_freq=1_000_000, n_eval=100, early_stop=None, description=None, ent_coef=None):
    s = {"name": name}
    if description:
        s["_description"] = description
    s.update({
        "env_overrides": overrides,
        "timesteps": timesteps,
        "success_threshold": threshold,
        "min_reward": min_reward,
        "min_timesteps": min_timesteps,
        "eval_freq": eval_freq,
        "n_eval_episodes": n_eval,
        "promotion_rule": "lcb95",
        "optuna_trials": 0,
    })
    if early_stop is not None:
        s["early_stop"] = early_stop
    if ent_coef is not None:
        s["ent_coef"] = ent_coef
    return s


# ── The ladder ──────────────────────────────────────────────────────
S1 = stage("S1_fixed_fixed", spherical(FIXED_SOURCE, FIXED_PLATFORM),
           10_000_000, 0.7, 200, 1_000_000, eval_freq=500_000,
           description="S1: fixed source + platform, spherical 100 Hz.")
S2 = stage("S2_fixed_random", spherical(FIXED_SOURCE, "random"),
           20_000_000, 0.7, 200, 1_000_000, eval_freq=500_000,
           description="S2: random platform start (x,y; depth pinned at 100 m), fixed source.")
S3 = stage("S3_random_random", spherical("random", "random"),
           200_000_000, 0.7, 200, 1_000_000, eval_freq=500_000,
           description="S3: both randomised in x,y at constant depth, spherical. "
                       "Full spatial task.")
S4 = stage("S4_interp_pe", cached_pe(),
           100_000_000, 0.7, 200, 5_000_000,
           description="S4: cached median-SSP PyRAM at 15 Hz on the idealised Munk "
                       "ocean (acoustic transfer).")
S4B = stage("S4b_atl3_bridge", cached_pe(atl3_ocean(0.0)),
            40_000_000, 0.6, 100, 2_000_000,
            description="S4b bridge: ATL3 ocean (CMEMS ensemble-median profile, flat seabed "
                        "at the patch's median GEBCO depth), lambda=0. This is the Paper A "
                        "first-example environment; the bridge absorbs the world change with zero "
                        "SSP variability.")
R1 = stage("R1_atl3_r033", cached_pe(atl3_ocean(0.33)), 40_000_000, 0.6, 100, 5_000_000,
           description="Severity ramp 1/3: lambda=0.33 of the training-ensemble spread.")
R2 = stage("R2_atl3_r066", cached_pe(atl3_ocean(0.66)), 40_000_000, 0.6, 100, 5_000_000,
           description="Severity ramp 2/3: lambda=0.66.")
R3 = stage("R3_atl3_r100", cached_pe(atl3_ocean(1.0)), 40_000_000, 0.6, 100, 5_000_000,
           early_stop=False,
           description="Severity ramp 3/3: full severity; early_stop=false so the deployed "
                       "checkpoint trains to budget (robustness-eval policy). Ceiling 40M "
                       "(was 120M until 5 Oct 2026, Paper C RUN_PLAN: the v31 seed-42 120M run "
                       "is reported as a single-seed asymptote).")


# ── Second site and the multi-site stage (Paper C, Section V.D) ─────────
# NATL: 36.3-36.7 N, 39.75-39.25 W, the same 44 km ground size as ATL3 (a degree
# of longitude at 36.5 N is 0.80 of a degree of latitude, so the patch is 0.4 x
# 0.5 deg). Pool, split and flat seabed depth come from
# experiments/paper_c/build_site_ensemble.py --site natl (its site report holds
# the GEBCO median depth). The M1 stage draws the site at every reset and then a
# profile from that site's training ensemble at full severity.
# Redesign of 12 Oct 2026 (Paper C RUN_PLAN Section 6): the site set is the nine
# sites of the system paper's transfer test. Training sites: ATL3 and the
# North-east Pacific (deep), the Celtic Sea and North-west Australia (shelf).
# M1 draws one of the four per episode in the Range-independent setting; M2
# trains Range-dependent on the two shelf sites over their real GEBCO seabeds.
TRAIN_SITES = ["atl3", "ne_pacific", "celtic_sea", "nw_australia"]
SHELF_TRAIN_SITES = ["celtic_sea", "nw_australia"]


def site_ocean(site: str, scale: float, range_dependent: bool = False, observed: str = "median",
               lag_days_max: float | None = None, real_seabed: bool = False) -> dict:
    """A site's mismatch-ocean block. ATL3 without a real seabed is the Paper A block itself."""
    if site == "atl3" and not range_dependent and not real_seabed and observed == "median":
        return atl3_ocean(scale)
    import sys
    sys.path.insert(0, str(HERE.parents[1] / "paper_c"))
    from sites import ocean_block  # noqa: E402
    return ocean_block(site, scale, range_dependent=range_dependent, observed=observed,
                       lag_days_max=lag_days_max, real_seabed=real_seabed)


def multisite_ocean(sites_: list[str], scale: float = 1.0, range_dependent: bool = False, observed: str = "median",
                    lag_days_max: float | None = None, real_seabed: bool = False) -> dict:
    return {"type": "multisite", "sites": [site_ocean(s, scale, range_dependent, observed, lag_days_max, real_seabed) for s in sites_]}


def m1_stage():
    return stage("M1_multisite_r100", cached_pe(multisite_ocean(TRAIN_SITES, 1.0)), 40_000_000, 0.6, 100, 5_000_000,
                 early_stop=False,
                 description="Multi-site stage: one of the four training sites (ATL3, NE Pacific, Celtic "
                             "Sea, NW Australia) drawn uniformly per episode, each at lambda=1 of its own "
                             "training ensemble, Range-independent over a flat seabed at the site's median "
                             "depth; early_stop=false so the policy trains to the 40M ceiling after its gate.")


def m2_stage():
    return stage("M2_shelf_rd_r100", cached_pe(multisite_ocean(SHELF_TRAIN_SITES, 1.0, range_dependent=True), mode="full"),
                 10_000_000, 0.6, 100, 2_000_000, eval_freq=1_000_000, n_eval=50, early_stop=False,
                 description="Range-dependent shelf stage: Celtic Sea or NW Australia drawn per episode, "
                             "PE solved every step over the real GEBCO seabed, lambda=1; 10M ceiling "
                             "(about 13 h at 222 steps/s), early_stop=false.")


# Paper C ladder hyperparameters: the MARLIN values with the entropy coefficient raised from
# 0.00184 to 0.01. On the first seed (14 Oct 2026) the 83-component policy's entropy fell from
# -4.3 to -1.3 across the S1 -> S2 transition and to zero by 8M steps, after which the KL and clip
# fraction were zero and S2 never left the S1 behaviour (17 % success). The Optuna value was tuned
# on a single-stage run; a curriculum of warm starts needs the stochastic policy kept alive at
# every transition. The direct MARLIN baselines keep their own value.
# The ladder keeps the MARLIN hyperparameters at the training level. Four attempts of the 83-D ladder on seed 42
# failed at or after the S1 -> S2 transition while the 51-D control passed: attempts 1, 3 (target_kl 0.03) and 4
# (deviation-encoded observation) collapsed the policy entropy within 1M steps of S2; attempt 2 (ent_coef 0.01
# throughout) passed S2 at 3M but plateaued in S3. The deviation encoding is kept (env_config_atl3_envobs.json), and
# S1 and S2 train with the raised coefficient only (per-stage ent_coef), reverting to the MARLIN value from S3.
# paperc_ladder_plainent is the same ladder without the warm-up, run on further seeds as the control.
PAPERC_HYPERPARAMS = dict(HYPERPARAMS)
ENT_COEF_WARMUP = 0.01
S1_WARM = {**S1, "ent_coef": ENT_COEF_WARMUP}
S2_WARM = {**S2, "ent_coef": ENT_COEF_WARMUP}


def training_config(description, stages, target_stage=None, stop_on_failure=True,
                    eval_freq=1_000_000, n_eval=100, ckpt_freq=5_000_000, tags=(), hyperparams=None):
    return {
        "_description": description,
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "total_timesteps": sum(s["timesteps"] for s in stages),
        "n_envs": 8,
        "seed": 42,
        "device": "auto",
        "hyperparams": dict(hyperparams or HYPERPARAMS),
        "eval": {"eval_freq": eval_freq, "n_eval_episodes": n_eval,
                 "deterministic": True, "gif_freq": 0},
        "checkpoint": {"save_freq": ckpt_freq, "save_dir": "checkpoints/paper_b/"},
        "wandb": {"enabled": True, "project": "marlin-paper-b-v32", "entity": None,
                  "run_name": None, "tags": ["paper-b", "v32", "atl3", "constant-depth", *tags]},
        "curriculum": {
            "enabled": True,
            "stop_on_failure": stop_on_failure,
            "target_stage": target_stage,
            "consolidate_to_total": None,
            "stages": stages,
        },
        "seeds": [42, 43, 44, 45, 46],  # Paper A runs use 42-51 (run_queue.py)
    }


CONFIGS = {
    # Paper A first training example == Paper B direct cached-PE baseline.
    "atl3_cached_direct.json": training_config(
        "PAPER A FIRST TRAINING EXAMPLE (2026-09-02) / Paper B direct cached-PE baseline: "
        "PPO from scratch on the S4b environment — cached PyRAM (one PE solve per episode "
        "reset) at 15 Hz in the ATL3 patch (FLAT seabed at the patch's median GEBCO depth, "
        "4924 m, so the single cached radial is exact at every bearing; the ensemble-MEDIAN "
        "sound-speed profile of the 179-day CMEMS training block, the same real "
        "depth-varying profile at every horizontal position, lambda=0), source and "
        "platform redrawn in x,y every episode at constant depth (500 m / 100 m). 200M "
        "steps (100M -> 150M on 5 Sep, -> 200M on 10 Sep 2026, not yet converged; "
        "the 100M and 150M checkpoints are kept by the 5M cadence), no early stop: the "
        "full curve and plateau are on "
        "record. Throughput after "
        "the 3 Sep 2026 fixes: ~8k steps/s aggregate at 8 envs (240-step episodes) -> "
        "~3.5 h. Attempt 1 (2-3 Sep, 40M steps, 75 %) ran the dated CMEMS June-2025 "
        "snapshot field by mistake and is archived under "
        "_atl3_cached_direct_attempt1_snapshot_field_seed42.",
        [stage("atl3_cached_direct", cached_pe(atl3_ocean(0.0)), 200_000_000, 0.7, 200,
               1_000_000, early_stop=False,
               description="Direct cached-PE training to the full budget; promotion recorded "
                           "(lcb95 at 100 episodes) but never stops training.")],
        stop_on_failure=False, tags=["paper-a", "cached-direct"]),
    # Same task, PE re-solved every step, same 100M budget (equal steps).
    "atl3_perstep_direct.json": training_config(
        "Paper A per-step counterpart of atl3_cached_direct (2026-09-02): identical "
        "environment and learner, propagation mode 'full' (parabolic equation re-solved at "
        "every environment step over the flat seabed and the ensemble-median profile — the "
        "same field the Cached setting holds, so this run measures cost at equal physics), SAME "
        "100M budget so the two runs compare at equal steps. Throughput after the 3 Sep 2026 "
        "profile-collapse fix: ~200 steps/s aggregate at 8 envs (was 5.4) -> ~6 days/seed. "
        "Checkpointed every 250k steps (~20 min) so the curve accumulates across restarts; "
        "evaluations thinned to 25 episodes every 2M steps.",
        [stage("atl3_perstep_direct", cached_pe(atl3_ocean(0.0), mode="full"), 100_000_000,
               0.7, 200, 1_000_000, eval_freq=2_000_000, n_eval=25, early_stop=False,
               description="Direct per-step-PE training to the full budget; never stops early.")],
        stop_on_failure=False, eval_freq=2_000_000, n_eval=25, ckpt_freq=250_000,
        tags=["paper-a", "perstep-direct"]),
    # Curriculum paper.
    "atl3_curriculum.json": training_config(
        "Paper B v32 curriculum (2026-09-02): S1-S3 spatial (spherical) -> S4 cached PE "
        "(idealised Munk) -> S4b ATL3 bridge (real ocean, median profile, lambda=0) -> "
        "severity ramp R1-R3 (lambda 0.33/0.66/1.0 of the time-blocked training ensemble). "
        "All random stages draw x,y only at constant depth, matching Paper A's "
        "atl3_cached_direct so the direct baseline and the curriculum share one target "
        "environment. Wilson-LCB promotion at 100 paired episodes; target task R3 tracked.",
        [S1, S2, S3, S4, S4B, R1, R2, R3], target_stage="R3_atl3_r100",
        tags=["curriculum", "s7-ramp"]),
    "atl3_no_curriculum.json": training_config(
        "Paper B v32 spatial baseline: direct PPO on the S3 task (spherical, random x,y at "
        "constant depth) to the promotion gate (time-to-threshold), min-time reward.",
        [stage("no_curriculum_S3", spherical("random", "random"), 200_000_000, 0.7, 200,
               1_000_000, eval_freq=500_000)],
        tags=["no-curriculum"]),
    "atl3_skip_s2.json": training_config(
        "Paper B v32 stage-ordering ablation: S1 -> S3 without the intermediate S2.",
        [S1, stage("S3_random_random", spherical("random", "random"), 200_000_000, 0.7,
                   200, 1_000_000, eval_freq=500_000)],
        tags=["skip-s2"]),
    "atl3_combined.json": training_config(
        "Paper B v32 bridge ablation: reuses the curriculum's S1-S4 per seed, then ONE stage "
        "that changes the world (ATL3 + GEBCO) and enables variability (lambda=0.33) together "
        "— the controlled contrast for the bridge finding.",
        [S1, S2, S3, S4,
         stage("S5atl3_combined", cached_pe(atl3_ocean(0.33)), 40_000_000, 0.6, 100,
               5_000_000, description="Combined world change + lambda=0.33, no bridge.")],
        target_stage="S5atl3_combined", tags=["combined-ablation"]),
    "atl3_ramp_fixed.json": training_config(
        "Paper B v32 ramp-vs-fixed ablation: reuses the curriculum's S1-S4b per seed, then "
        "trains at FIXED full severity (lambda=1.0). Its budget is matched at launch to the "
        "ramp's REALISED R1+R2+R3 step count for the same seed (run_experiments.py "
        "budget_match; EXPERIMENT_PLAN amendment 3, 10 Jul 2026). The 200M ceiling here is "
        "a fallback used only when the sibling ramp is incomplete.",
        [S1, S2, S3, S4, S4B,
         stage("R_fixed_r100", cached_pe(atl3_ocean(1.0)), 200_000_000, 0.6, 100, 5_000_000,
               early_stop=False, description="Fixed lambda=1.0 for the ramp's realised budget.")],
        target_stage="R_fixed_r100", tags=["ramp-fixed-ablation"]),
}


SITE_REPORTS = [HERE.parents[1] / "paper_c" / "cache" / f"{s}_site_report.json" for s in TRAIN_SITES]

# ── The Paper C ladder of 14 Oct 2026: spatial stages in the idealised ocean, then the real environment (real seabed,
# median profile, the same profile observed), then a random day with the day's profile both in the water and in the
# observation (no mismatch), then training with a dated estimate observed at a growing lag (the realistic mismatch,
# drawn from the same site's record), then the multi-site stages. Lag windows follow the measured growth at ATL3: about
# 0.7 m/s over the column at a week, the ensemble spread at a month and the reanalysis error at about ten weeks
# (manuscript Section IV.C).
LAG_WINDOWS_DAYS = {"R1": 7.0, "R2": 30.0, "R3": 90.0}
LAG_MIN_DAYS = 1.0


def lagged_stage(name, sites_, lag_max, timesteps, range_dependent=False, early_stop=None, description=None,
                 eval_freq=1_000_000, n_eval=100, min_timesteps=5_000_000):
    if len(sites_) == 1:
        ocean = site_ocean(sites_[0], 1.0, range_dependent, "lagged", lag_max, real_seabed=True)
    else:
        ocean = multisite_ocean(sites_, 1.0, range_dependent, "lagged", lag_max, real_seabed=True)
    return stage(name, cached_pe(ocean, mode="full" if range_dependent else "median"), timesteps, 0.6, 100, min_timesteps,
                 eval_freq=eval_freq, n_eval=n_eval, early_stop=early_stop, description=description)


S4_REAL = stage("S4_atl3_real", cached_pe(site_ocean("atl3", 0.0, observed="median", real_seabed=True)),
                100_000_000, 0.6, 100, 5_000_000,  # gate 0.6 lcb like every real-environment stage (16 Oct 2026)
                description="The real environment: ATL3 with its GEBCO seabed (platform clamp and seabed observation) "
                            "and the training-median profile, which is also the profile observed; Range-independent PE at "
                            "15 Hz over the flat median depth. Acoustic fidelity and the real world arrive together.")
S5_DAY = stage("S5_atl3_day", cached_pe(site_ocean("atl3", 1.0, observed="true", real_seabed=True)),
               40_000_000, 0.6, 100, 5_000_000,
               description="A random day: every episode draws a real profile of the training record as the true profile "
                           "and observes the same profile (no mismatch); the policy learns to read the profile.")
R1_LAG = lagged_stage("R1_atl3_lag7", ["atl3"], LAG_WINDOWS_DAYS["R1"], 40_000_000,
                      description="Realistic mismatch, estimate 1 to 7 days old (about 0.7 m/s over the column at ATL3).")
R2_LAG = lagged_stage("R2_atl3_lag30", ["atl3"], LAG_WINDOWS_DAYS["R2"], 40_000_000,
                      description="Estimate 1 to 30 days old (reaches the ensemble spread at ATL3).")
R3_LAG = lagged_stage("R3_atl3_lag90", ["atl3"], LAG_WINDOWS_DAYS["R3"], 40_000_000, early_stop=False,
                      description="Estimate 1 to 90 days old (reaches the reanalysis error); trains to its ceiling.")
M1_LAG = lagged_stage("M1_multisite_lag90", TRAIN_SITES, LAG_WINDOWS_DAYS["R3"], 40_000_000, early_stop=False,
                      description="Multi-site: one of the four training sites per episode, estimate 1 to 90 days old, "
                                  "real seabeds for the platform, Range-independent field; trains to its ceiling.")
M2_LAG = lagged_stage("M2_shelf_rd_lag90", SHELF_TRAIN_SITES, LAG_WINDOWS_DAYS["R3"], 10_000_000, range_dependent=True,
                      early_stop=False, eval_freq=1_000_000, n_eval=50, min_timesteps=2_000_000,
                      description="Range-dependent shelf stage: Celtic Sea or NW Australia per episode, PE solved every "
                                  "step over the real seabed, estimate 1 to 90 days old; 10M ceiling.")


def paperc_ladder_config() -> dict:
    return training_config(
        "Paper C ladder (14 Oct 2026): S1-S3 spatial (spherical, idealised) -> S4 real environment (ATL3, "
        "GEBCO seabed, median profile observed) -> S5 random day with the day's profile observed (no mismatch) "
        "-> R1-R3 dated estimates observed at lags of up to 7, 30 and 90 days (the realistic mismatch) -> "
        "M1 four sites -> M2 Range-dependent shelf. 83-component observation. Target task tracked: R3.",
        [S1_WARM, S2_WARM, S3, S4_REAL, S5_DAY, R1_LAG, R2_LAG, R3_LAG, M1_LAG, M2_LAG], target_stage="R3_atl3_lag90",
        tags=["paper-c", "ladder", "lagged-estimate", "multisite", "range-dependent"], hyperparams=PAPERC_HYPERPARAMS)


def paperc_ladder_plainent_config() -> dict:
    import copy
    cfg = copy.deepcopy(paperc_ladder_config())  # the stage dicts are shared module objects: never pop in place
    for key in ("description", "_description", "name"):
        if isinstance(cfg.get(key), str):
            cfg[key] = cfg[key].replace("Paper C ladder", "Paper C ladder, MARLIN entropy coefficient in every stage (no S1-S2 warm-up)")
    for st in cfg["curriculum"]["stages"]:
        st.pop("ent_coef", None)
    return cfg


def paperc_nomismatch_config() -> dict:
    return training_config(
        "Paper C mismatch ablation: reuses the ladder's S1-S5 per seed, then continues with the day's profile "
        "observed (no mismatch) for the budget the ramp R1-R3 realised (budget_match), so the mismatch-trained R3 "
        "policy and this one are compared at equal budget under realistic mismatch.",
        [S1_WARM, S2_WARM, S3, S4_REAL, S5_DAY,
         stage("R_nomismatch", cached_pe(site_ocean("atl3", 1.0, observed="true", real_seabed=True)), 200_000_000, 0.6, 100,
               5_000_000, early_stop=False, description="Day's profile observed, no mismatch, for the ramp's realised budget.")],
        target_stage="R_nomismatch", tags=["paper-c", "no-mismatch-ablation"], hyperparams=PAPERC_HYPERPARAMS)


def paperc_ladder_obs51_plainent_config() -> dict:
    """The observation ablation's ladder: plain coefficients, and it continues past a failed gate so that every stage's
    policy exists for the comparison on the same seed (the stages still record their gates)."""
    cfg = paperc_ladder_plainent_config()
    cfg["_description"] = cfg["_description"].replace("Paper C ladder", "Paper C ladder for the 51-D observation ablation")
    cfg["curriculum"]["stop_on_failure"] = False
    return cfg


def paperc_nomismatch_plainent_config() -> dict:
    """The mismatch ablation for the plain-coefficient ladder (seeds 43, 44, ...): same stages without the warm-up."""
    import copy
    cfg = copy.deepcopy(paperc_nomismatch_config())
    cfg["_description"] = cfg["_description"].replace("Paper C mismatch ablation", "Paper C mismatch ablation for the plain-coefficient ladder")
    for st in cfg["curriculum"]["stages"]:
        st.pop("ent_coef", None)
    return cfg


# ── Direct baselines for the Paper C claim that the curriculum beats doing each thing alone (19 Oct 2026) ──
# PPO from scratch, 83-D observation (deviation encoding), MARLIN hyperparameters, on the task of a late ladder
# stage. Each trains to a fixed budget with its gate recorded (early_stop False) and checkpoints every 5M steps,
# so the curriculum policy can be set against the direct one at the matched budget from the checkpoint.
DIRECT_BUDGET_RI = 150_000_000   # about the ladder's PE-stage budget to M1 (S4 50M + S5 6M + R 50M + M1 40M)
DIRECT_BUDGET_RD = 30_000_000    # three times the ladder's M2 budget, with the 10M checkpoint as the matched point


def paperc_direct_m1_config() -> dict:
    """Mismatch and multi-site alone: from scratch on the M1 task (four training sites, Range-independent, estimates up to 90 d)."""
    return training_config(
        "Paper C direct baseline (19 Oct 2026): PPO from scratch on the M1 task, four training sites drawn per episode, "
        "Range-independent over the real seabed, estimate up to 90 days old observed, 83-D observation, 150M steps with "
        "the gate recorded and checkpoints every 5M.",
        [lagged_stage("direct_M1_multisite_lag90", TRAIN_SITES, 90.0, DIRECT_BUDGET_RI, early_stop=False,
                      description="Direct: the M1 task from scratch.")],
        target_stage="direct_M1_multisite_lag90", tags=["paper-c", "direct", "multisite"], hyperparams=PAPERC_HYPERPARAMS)


def paperc_direct_m2_config() -> dict:
    """The shelf alone: from scratch on the M2 task (two shelf training sites, Range-dependent, estimates up to 90 d)."""
    return training_config(
        "Paper C direct baseline (19 Oct 2026): PPO from scratch on the M2 task, the two shelf training sites, "
        "Range-dependent over the real seabed, estimate up to 90 days old observed, 83-D observation, 30M steps with the "
        "gate recorded and checkpoints every 5M (the 10M checkpoint matches the ladder's M2 budget).",
        [lagged_stage("direct_M2_shelf_rd_lag90", SHELF_TRAIN_SITES, 90.0, DIRECT_BUDGET_RD, range_dependent=True,
                      early_stop=False, min_timesteps=2_000_000, description="Direct: the M2 task from scratch.")],
        target_stage="direct_M2_shelf_rd_lag90", tags=["paper-c", "direct", "range-dependent"], hyperparams=PAPERC_HYPERPARAMS)


def paperc_direct_r3_config() -> dict:
    """Mismatch alone at one site: from scratch on the R3 task (ATL3, Range-independent, estimates up to 90 d)."""
    return training_config(
        "Paper C direct baseline (19 Oct 2026): PPO from scratch on the R3 task, ATL3 over the real seabed, "
        "Range-independent, estimate up to 90 days old observed, 83-D observation, 150M steps with the gate recorded "
        "and checkpoints every 5M.",
        [lagged_stage("direct_R3_atl3_lag90", ["atl3"], 90.0, DIRECT_BUDGET_RI, early_stop=False,
                      description="Direct: the R3 task from scratch.")],
        target_stage="direct_R3_atl3_lag90", tags=["paper-c", "direct", "lagged-estimate"], hyperparams=PAPERC_HYPERPARAMS)


# ── The shelf robustness branches (goal a): from the legible ladder's M1 checkpoint, the two shelf training sites in the
# Range-independent setting at the frequency and source level at which the site's own variability changes the field
# (the calibration grid of 19 Oct 2026: 50 Hz and above; the source level shrinks the detection margin). Three sampling
# schemes for the same budget: the day's profile observed (no mismatch), a dated estimate up to 90 d old, and the
# lambda blend about the median with the median observed (the archived protocol's scheme).
ROBUST_FREQ_HZ = 50.0
ROBUST_SL_DB = 170.0  # grid of 19 Oct 2026: at 50 Hz the shelf training sites are 73-84 % detectable and detection flips over 15-29 % of the field between two states
ROBUST_BUDGET = 40_000_000


def _robust_stage(name: str, observed: str, scale: float = 1.0, lag_days_max: float | None = None, description: str = "") -> dict:
    ocean = multisite_ocean(SHELF_TRAIN_SITES, scale, False, observed, lag_days_max, real_seabed=True)
    return stage(name, cached_pe(ocean, mode="median", freq_hz=ROBUST_FREQ_HZ, source_level_db=ROBUST_SL_DB), ROBUST_BUDGET, 0.6, 100,
                 5_000_000, early_stop=False, description=description)


def _robust_config(tail: list[dict], what: str) -> dict:
    cfg = paperc_ladder_plainent_config()
    stages = cfg["curriculum"]["stages"][:9] + tail  # S1..M1 reused from the legible ladder, then the branch
    cfg["curriculum"]["stages"] = stages
    cfg["curriculum"]["target_stage"] = tail[-1]["name"]
    cfg["curriculum"]["stop_on_failure"] = False
    cfg["total_timesteps"] = sum(st["timesteps"] for st in stages)
    cfg["_description"] = f"Paper C shelf robustness branch (19 Oct 2026), {ROBUST_FREQ_HZ:g} Hz, {ROBUST_SL_DB:g} dB: the legible ladder's S1-M1 reused, then {what}."
    return cfg


def paperc_shelf_true_config() -> dict:
    return _robust_config([_robust_stage("SH_true", "true", description="Shelf, day's profile observed, no mismatch.")], "the day's profile observed (no mismatch)")


def paperc_shelf_lagged_config() -> dict:
    return _robust_config([_robust_stage("SH_lag90", "lagged", lag_days_max=90.0, description="Shelf, estimate up to 90 d old observed.")], "a dated estimate up to 90 d old observed")


def paperc_shelf_lambda_config() -> dict:
    per = ROBUST_BUDGET // 3
    tail = [dict(_robust_stage(f"SH_lam{int(l * 100):03d}", "median", scale=l, description=f"Shelf, median observed, lambda {l}."), timesteps=per) for l in (0.33, 0.66, 1.0)]
    return _robust_config(tail, "the lambda blend about the median with the median observed, 0.33, 0.66 and 1.0")


def paperc_ladder_devlog_config() -> dict:
    """The legible-encoding ladder (20 Oct 2026): the plain ladder, but R3 and M1 stop at their gates instead of training
    to their full budgets, because this run's job is to reach M1 as the starting point of the shelf robustness branches;
    M2 keeps its full budget. S1-S3 are reused from the plain ladder (zero environmental components under either encoding)."""
    import copy
    cfg = copy.deepcopy(paperc_ladder_plainent_config())
    for st in cfg["curriculum"]["stages"]:
        if st["name"] in ("R3_atl3_lag90", "M1_multisite_lag90"):
            st["early_stop"] = True
    cfg["_description"] = "Paper C legible-encoding ladder (20 Oct 2026): plain ladder with R3 and M1 stopping at their gates; env config v2 (deviation_log)."
    return cfg


def paperc_atl3cont_config() -> dict:
    """Single-site continuation control for M1 (19 Oct 2026): the ladder's S1-R3, then ATL3 alone with estimates up to
    90 d for M1's 40M budget, so that the multi-site stage is set against the same budget spent at one site."""
    cfg = paperc_ladder_plainent_config()
    stages = cfg["curriculum"]["stages"][:8]
    stages.append(lagged_stage("M1cont_atl3_lag90", ["atl3"], 90.0, 40_000_000, early_stop=False,
                               description="Control: ATL3 alone for the budget M1 spends across four sites."))
    cfg["curriculum"]["stages"] = stages
    cfg["curriculum"]["target_stage"] = "R3_atl3_lag90"
    cfg["total_timesteps"] = sum(st["timesteps"] for st in stages)
    cfg["_description"] = "Paper C control (19 Oct 2026): reuses the plain ladder's S1-R3 per seed, then continues at ATL3 alone with estimates up to 90 d for M1's budget."
    return cfg


def m1_config() -> dict:
    """The Paper C ladder; built on demand because it needs the NATL site report."""
    return training_config(
        "Paper C ladder (12 Oct 2026): the v32 curriculum S1-S3 -> S4 -> S4b -> R1-R3 (R3 to its "
        "40M ceiling), then M1 (Range-independent, one of four training sites drawn per episode at "
        "lambda=1) and M2 (Range-dependent on the two shelf training sites over real seabeds, 10M). "
        "Reuses atl3_curriculum's stages per seed when they exist (run_experiments.py reuse). "
        "Target task tracked: R3 (ATL3 full severity).",
        [S1, S2, S3, S4, S4B, R1, R2, R3, m1_stage(), m2_stage()], target_stage="R3_atl3_r100",
        tags=["curriculum", "s7-ramp", "multisite", "range-dependent"])


def main() -> None:
    configs = dict(CONFIGS)
    missing = [r for r in SITE_REPORTS if not r.exists()]
    if not missing:
        configs["atl3_curriculum_m1.json"] = m1_config()
        configs["paperc_ladder.json"] = paperc_ladder_config()
        configs["paperc_nomismatch.json"] = paperc_nomismatch_config()
        configs["paperc_ladder_plainent.json"] = paperc_ladder_plainent_config()
        configs["paperc_nomismatch_plainent.json"] = paperc_nomismatch_plainent_config()
        configs["paperc_ladder_obs51_plainent.json"] = paperc_ladder_obs51_plainent_config()
        configs["paperc_direct_m1.json"] = paperc_direct_m1_config()
        configs["paperc_direct_m2.json"] = paperc_direct_m2_config()
        configs["paperc_direct_r3.json"] = paperc_direct_r3_config()
        configs["paperc_atl3cont.json"] = paperc_atl3cont_config()
        configs["paperc_ladder_devlog.json"] = paperc_ladder_devlog_config()
        configs["paperc_shelf_true.json"] = paperc_shelf_true_config()
        configs["paperc_shelf_lagged.json"] = paperc_shelf_lagged_config()
        configs["paperc_shelf_lambda.json"] = paperc_shelf_lambda_config()
    else:
        print("skip the multi-site configs: site reports missing: " + ", ".join(m.name for m in missing))
    for name, cfg in configs.items():
        (HERE / name).write_text(json.dumps(cfg, indent=4) + "\n")
        print(f"wrote {name}: {len(cfg['curriculum']['stages'])} stage(s), "
              f"{cfg['total_timesteps']/1e6:.0f}M ceiling")


if __name__ == "__main__":
    main()
