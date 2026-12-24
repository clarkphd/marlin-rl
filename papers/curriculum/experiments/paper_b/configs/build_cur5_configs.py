#!/usr/bin/env python
"""The multi-stage curriculum of Paper C (5 Nov 2026): configs for every stage and arm, with the searched configuration.

Arms (registered as cur5_<arm>; five seeds, 42-46), as Fig. 1 / Table S9 of the paper:

  s0s1   Stage 0 (spherical pretraining, random source and start, 185 dB) to its promotion threshold, then Stage 1
         (single-site flat PE: ATL3, Range-independent, median profile, flat seabed, 190 dB) to its threshold
  s1d    Stage 1 from scratch to its threshold
  s2     Stage 2 (multi-site flat PE: nine sites, Range-independent, a training day per episode, observed) from the
         end of Stage 1, past its threshold to the plateau; the checkpoint at the threshold is kept
  s2d    Stage 2 from scratch, to the plateau; the threshold checkpoint is kept
  s3     Stage 3 (multi-site bathymetric PE: nine sites, Range-dependent, real seabed, a training day observed) from
         Stage 2's threshold checkpoint, to the plateau or the 30M cap
  s3f2d  Stage 3 from Stage 2d's hand-over checkpoint
  s3d    Stage 3 from scratch (the single-stage baseline)
  s4a    Stage 4a (forecast-mismatch PE, Range-dependent: the corrected chapter-6 estimate observed, drawn in time
         only, the day's profile in the water) from the end of Stage 3, to the plateau or the 30M cap
  s4b    Stage 4b (forecast-mismatch PE, Range-independent: the estimate drawn in space and time) from the end of
         Stage 2, to the plateau or the 200M cap

Every stage uses the searched configuration (reward and PPO hyperparameters) of one trial of the ATL3 search, named
with --trial and read from --params (the five best trials' parameters). Promotion threshold: the Wilson 95 % lower
bound >= 0.70 at two consecutive evaluations of 100 deterministic episodes on alternating episode sets A and B; the
return floor of the preliminary study is not used (min_reward far below any return). Plateau: the mean success of
the last five evaluations has set no new best for five evaluations, counted from promotion, after at least 20
evaluations. Evaluation every 0.5M steps (spherical), 2M (RI), 1M (RD). Caps 200M (spherical, RI) and 30M (RD).
The stage definitions are those of the earlier configs (prog3_e0_sl185.json for Stages 0 and 1, build_prog2_configs
for the nine-site stages) with the changes above.

Usage: python experiments/paper_b/configs/build_cur5_configs.py --trial 61 --params <top5_params.json>
(trial 61 is the configuration of the restarted runs; cur5_top5_params.json holds the five best trials)
Writes cur5_<arm>.json here and cur5_registry.json (the run_experiments registry entries); launches nothing.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_prog2_configs as P2  # noqa: E402

PREFIX = "cur5"
SEEDS = [42, 43, 44, 45, 46]
RI_CAP, RD_CAP = 200_000_000, 30_000_000
# 16 Nov 2026: the main Stage 4b arm trains with no step cap; the trainer needs an integer, so the cap is set beyond any
# reachable count. The runs end when stopped by hand.
NO_CAP = 2_000_000_000
# 8 Nov 2026: Stage 2 and Stage 2d get 250 M steps -- at 200 M every Stage 2 seed sat at 65-75 % against the 79 %
# promotion threshold (two seeds touched 79-80 % once), so both are extended and resume from their checkpoints.
S2_CAP = 250_000_000
S1X_CAP = 100_000_000  # the per-site Stage 1 probes
# The corrected environment (10 Nov 2026), applied to every stage by corrected() below.
MARGIN_M = 5.0            # m kept below the surface and above the seabed
DIVE_REFERENCE_M = 600.0  # m, water depth at and beyond which a pitch action has its full vertical travel
SHALLOW_WATER_M = 600.0   # m: a slice no deeper than this anywhere is solved on the finer grid
#: Depth and range steps on a shallow slice, in wavelengths (elsewhere 0.125 and 2.0): 6.25 m and 100 m at 15 Hz, at
#: every stage. Root-mean-square difference from the finest grid tried (0.39 m, 6.25 m) at the depths and ranges a
#: platform occupies, single-site Stage 1 fields (scratchpad envfix/conv_decoupled.py): North Sea 0.87 dB, Yellow Sea
#: 0.84, NW Australia 0.58, Persian Gulf 0.55, Celtic Sea 5.77 (not converged there; 1.56 m and 100 m give 1.56 dB at
#: three times the solve time, 1.56 m and 50 m 0.97 dB at seven times). Solve 0.02 to 0.03 s, against 0.01 s on the
#: training grid and 0.3 to 0.4 s at 1.56 m and 25 m, which ran nine-site range-dependent training at 16 steps/s (74 on
#: the training grid). The absorbing layer below the seabed stays at 20 wavelengths (10 or 5 give 7 to 14 dB at three
#: sites).
SHALLOW_DZ_COEFF, SHALLOW_DR_COEFF = 0.0625, 1.0
NO_FLOOR = -1.0e12
NETS = {"256-256": [256, 256], "512-512": [512, 512], "256-256-256": [256, 256, 256]}
EVAL_SEED_OFFSET = {"S0": 23_000, "S1": 20_000, "S2": 30_000, "S3": 40_000, "S4a": 50_000, "S4b": 60_000}


#: The curriculum reward, held fixed across every stage and never searched. On the searched scale (step -1, capture
#: +955.7, times reward_scale 0.01): a detection earns half the step cost back, so time still costs in contact and the
#: only way to earn there is to close in; entering a new 3 km cell out of contact earns a quarter of it, so a full blind
#: sweep of the box is worth about a tenth of a capture.
DETECTION_REWARD = 0.5
COVERAGE_REWARD = 0.25
COVERAGE_CELL_M = 3000.0


def reward_block(p: dict) -> dict:
    sc = float(p["reward_scale"])
    return {"type": "detect_with_terminal_bonus", "detection_reward": DETECTION_REWARD * sc,
            "step_penalty": float(p["step_penalty"]) * sc, "terminal_bonus": float(p["terminal_bonus"]) * sc,
            "out_of_bounds_penalty": -10.0 * sc, "coverage_reward": COVERAGE_REWARD * sc, "coverage_cell_m": COVERAGE_CELL_M}


def hyperparams(p: dict) -> dict:
    return {"learning_rate": float(p["learning_rate"]), "ppo_n_steps": int(p["n_steps"]), "batch_size": int(p["batch_size"]),
            "ppo_n_epochs": int(p["n_epochs"]), "gamma": 1.0 - float(p["one_minus_gamma"]), "gae_lambda": float(p["gae_lambda"]),
            "clip_range": float(p["clip_range"]), "ent_coef": float(p["ent_coef"]), "vf_coef": float(p["vf_coef"]),
            "max_grad_norm": 0.5, "net_arch": NETS[p["net_arch"]]}


def finish(st: dict, name: str, key: str, cap: int, *, plateau: bool, reward: dict, early_stop: bool) -> dict:
    """The curriculum's gate and plateau on a stage dict, with the searched reward."""
    st = copy.deepcopy(st)
    st["name"] = name
    st["timesteps"] = cap
    st["min_reward"] = NO_FLOOR
    st["success_threshold"] = 0.70
    st["promotion_rule"] = "lcb95"
    st["required_consecutive"] = 2
    st["n_eval_episodes"] = 100
    st["gate_alternate_sets"] = True
    st["gate_set_b_offset"] = 500
    st["eval_seed_offset"] = EVAL_SEED_OFFSET[key]
    st["save_gate_model"] = True
    st["early_stop"] = early_stop
    if plateau:
        st["plateau_patience"] = None  # plateau stop off since 14 Nov 2026 (was 5): every run trains to the step cap
        st["plateau_min_evals"] = 20
        st["plateau_window"] = 5
        st["plateau_after_gate"] = True
    else:
        for k in ("plateau_patience", "plateau_min_evals", "plateau_window", "plateau_after_gate"):
            st.pop(k, None)
    st.setdefault("env_overrides", {})["reward"] = copy.deepcopy(reward)
    return st


#: Range-dependent water is the 3-D field of the truth's date, from experiments/paper_c/build_site_field3d.py, held
#: constant along a slice over intervals of at most this many metres (PyRAM re-initialises at every profile change).
FIELD3D_STEP_M = 2000.0

#: Learning rate of the multi-site stages (see main()); Stages 0 and 1 keep the searched one.
MULTISITE_LR = 1e-4


def field3d_cache(profile_cache: str) -> str:
    """The site's daily 3-D field file, named from its pool (<site>_train_tb.npz -> <site>_field3d.npz)."""
    slug = Path(profile_cache).name.split("_train_tb")[0].split("_eval_tb")[0]
    return f"experiments/paper_c/cache/{slug}_field3d.npz"


VOLUME_RMS_TOLERANCE = 0.03  # the acceptance criterion of build_ch6_selected_volume.py (rms u within 3 % of 1)


def volume_selection_file(profile_cache: str) -> str:
    """The site's selected estimate volumes of the training block (<site>_train_tb.npz -> <site>_ch6_volume_train_my.npz)."""
    assert "_train_tb" in profile_cache, profile_cache
    slug = Path(profile_cache).name.split("_train_tb")[0]
    return f"experiments/paper_c/cache/{slug}_ch6_volume_train_my.npz"


def nine_site(range_dependent: bool, observed: str) -> dict:
    v = P2._v32()
    ocean = v.multisite_ocean(P2.NINE_SITES, 1.0, range_dependent, observed, None, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    for block in ocean["sites"]:
        sm = block["ssp_mismatch"]
        assert sm["observed_profile"] == observed and "_train_tb" in sm["profile_cache"], sm
        if observed == "ch6":
            # 10 Nov 2026: the range-independent stage observes the estimates drawn in space and time (the 'corrected'
            # sets, whole columns of other cells and dates); the range-dependent stage keeps the time-only sets (the
            # site-centre column on other dates).
            if not range_dependent:
                assert sm["ch6_selection_file"].endswith("_train_timeonly_my.npz"), sm
                sm["ch6_selection_file"] = sm["ch6_selection_file"][:-len("_train_timeonly_my.npz")] + "_train_corrected.npz"
            want = "_train_timeonly_my.npz" if range_dependent else "_train_corrected.npz"
            assert sm["ch6_selection_file"].endswith(want) and sm["ch6_truth"] == "pool", sm
        if range_dependent:
            sm["field_3d_cache"] = field3d_cache(sm["profile_cache"])
            sm["field_3d_range_step_m"] = FIELD3D_STEP_M
            if observed == "ch6":
                # 13 Nov 2026: the range-dependent stage observes the column, at the platform position, of a whole
                # GLORYS12 volume of another day, selected so that its difference from the water over the whole domain
                # has the forecast-error distribution (build_ch6_selected_volume.py). The range-independent stage is
                # unchanged.
                sm["observed_profile"] = "volume"
                sm["volume_selection_file"] = volume_selection_file(sm["profile_cache"])
                # Reference dates whose set misses the 3 % criterion of the builder are not drawn: on those dates no
                # volume of the record is as near to the water as the forecast-error scale.
                sm["volume_rms_tolerance"] = VOLUME_RMS_TOLERANCE
                for key in ("ch6_selection_file", "ch6_truth", "ch6_role"):
                    sm.pop(key, None)
    return v.cached_pe(ocean, mode="full" if range_dependent else "median", freq_hz=P2.FREQ_HZ,
                       source_level_db=P2.SOURCE_LEVEL_DB)


def corrected(st: dict, *, reuse_field: bool = False) -> dict:
    """The corrected environment on a stage dict, in place. The same five changes at every stage, so every stage has the
    same observation and the same platform:

      depth margins   the platform keeps 5 m below the surface and 5 m above the seabed (at 0 m the cached field
                      returned its fill value, the worst loss on the grid, at every range);
      pitch scaling   the vertical travel of a dive or climb scales with water depth / 600 m (a 3 to 9 degree pitch
                      moved 26 to 78 m a step, in 40 to 124 m of water);
      action sizes    three observation slots give the size of the steepest pitch action where the platform is: its
                      depth change in one step, its effective angle, and that depth change as a fraction of the
                      usable water column;
      solver grid     a slice no deeper than 600 m anywhere is solved with a depth step of 1/16 of a wavelength
                      and a range step of 1 wavelength (6.25 m and 100 m at 15 Hz, from 12.5 m and 200 m), at every
                      stage: within 0.9 dB root-mean-square of the finest grid tried at four of the five shelf and
                      shallow sites, 5.8 dB at the Celtic Sea (see the constants above). Deep slices keep the
                      training grid;
      field reuse     (single-site Stage 1 only) the stage's water is the same every episode (median profile, flat
                      seabed, source at mid-water), so the field is solved once and reused for every source position.
    """
    ov = st.setdefault("env_overrides", {})
    plat = ov.setdefault("platform", {})
    plat["min_depth_m"] = MARGIN_M
    plat["min_altitude_m"] = MARGIN_M
    plat.setdefault("movement", {})["dive_reference_depth_m"] = DIVE_REFERENCE_M
    ov.setdefault("observation", {}).setdefault("components", {})["action_sizes"] = True
    prop = ov.get("propagation", {})
    if prop.get("model") == "pyram":
        prop.setdefault("pyram", {}).update({"shallow_water_depth_m": SHALLOW_WATER_M, "shallow_dz_coeff": SHALLOW_DZ_COEFF,
                                             "shallow_dr_coeff": SHALLOW_DR_COEFF})
        if reuse_field:
            assert prop.get("mode") == "median", prop
            prop["reuse_range_independent_field"] = True
    return st


def stages(reward: dict) -> dict:
    e0 = json.loads((HERE / "prog3_e0_sl185.json").read_text())["curriculum"]["stages"]
    assert [s["name"] for s in e0] == ["S0_spherical_sl185", "S1_atl3_ri_median"]
    s0 = finish(e0[0], "S0_spherical_sl185", "S0", RI_CAP, plateau=False, reward=reward, early_stop=True)
    s0["eval_freq"] = 500_000
    s1 = finish(e0[1], "S1_atl3_ri_median", "S1", RI_CAP, plateau=False, reward=reward, early_stop=True)
    s1["eval_freq"] = 2_000_000
    s1["zero_untrained_env_inputs"] = True  # the hand-over from the spherical stage (its environmental inputs are zero)
    s1d = copy.deepcopy(s1)
    s1d["zero_untrained_env_inputs"] = False  # from scratch, as the search's trials
    p2, p3 = P2.p2_stage(), P2.p3_stage()
    for block in p3["env_overrides"]["ocean"]["sites"]:  # Stage 3's range-dependent water is 3-D too
        sm = block["ssp_mismatch"]
        sm["field_3d_cache"] = field3d_cache(sm["profile_cache"])
        sm["field_3d_range_step_m"] = FIELD3D_STEP_M
        # 13 Nov 2026: the observed profile is the column of the water at the platform position, updated every step
        # (the estimate volume of Stage 4a with zero error)
        assert sm["observed_profile"] == "true", sm
        sm["field_3d_observed"] = "local"
    s2 = finish(p2, "S2_ninesite_ri_true", "S2", S2_CAP, plateau=True, reward=reward, early_stop=False)
    # 6 Nov 2026: the hand-over from Stage 1 folds its constant sound-speed, seabed and date inputs into the biases
    # and zeroes their columns (curriculum.zero_untrained_env_inputs with the previous stage's observation); without
    # it the Stage 1 policy of seed 42 fell from 96 % to 50 % at ATL3 in the Stage 2 environment, and Stage 2 then
    # trained downhill from there. Inert for S2d (from scratch) and for a resumed run.
    s2["zero_untrained_env_inputs"] = True
    s2d = copy.deepcopy(s2)
    s2d["zero_untrained_env_inputs"] = False  # from scratch: no hand-over
    s3 = finish(p3, "S3_ninesite_rd_true", "S3", RD_CAP, plateau=True, reward=reward, early_stop=False)
    s4a = finish({**p3, "env_overrides": nine_site(True, "ch6")}, "S4a_ninesite_rd_ch6", "S4a", RD_CAP, plateau=True,
                 reward=reward, early_stop=False)
    s4b = finish({**p2, "env_overrides": nine_site(False, "ch6")}, "S4b_ninesite_ri_ch6", "S4b", RI_CAP, plateau=True,
                 reward=reward, early_stop=False)
    for st, d in ((s0, "Stage 0: spherical pretraining, random source and start, 100 Hz, 185 dB; to the promotion threshold."),
                  (s1, "Stage 1: single-site flat PE (ATL3, Range-independent, median profile, flat 4924 m seabed, 15 Hz, 190 dB); to the threshold."),
                  (s1d, "Stage 1 from scratch (S1d); to the threshold."),
                  (s2, "Stage 2: multi-site flat PE (nine sites, Range-independent, a training day per episode, observed); past the threshold to the plateau, threshold checkpoint kept."),
                  (s3, "Stage 3: multi-site bathymetric PE (nine sites, Range-dependent over the real seabed, a training day observed); to the plateau or the 30M cap."),
                  (s4a, "Stage 4a: forecast-mismatch PE, Range-dependent (corrected chapter-6 estimate observed, the day's profile in the water), from Stage 3's threshold checkpoint; to the plateau or the 30M cap."),
                  (s4b, "Stage 4b: forecast-mismatch PE, Range-independent (corrected chapter-6 estimate observed), from Stage 2's threshold checkpoint; to the plateau or the 200M cap.")):
        st["_description"] = d
    out = {"S0": s0, "S1": s1, "S1d": s1d, "S2": s2, "S2d": s2d, "S3": s3, "S4a": s4a, "S4b": s4b}
    # 9 Nov 2026: Stage 1 at each of the other eight sites -- the same single-site, median-profile, flat-seabed,
    # range-independent stage as S1 at ATL3, from the spherical checkpoint, one seed, to the threshold or a 40 M-step
    # cap, evaluated every 1 M steps; a debugging probe of whether each environment (the shelf and shallow seas above
    # all) can be learned alone.
    v = P2._v32()
    for site in P2.NINE_SITES:
        if site == "atl3":
            continue
        sx = finish(copy.deepcopy(e0[1]), f"S1_{site}_ri_median", "S1", S1X_CAP, plateau=False, reward=reward, early_stop=True)
        sx["env_overrides"] = v.cached_pe(v.site_ocean(site, 0.0, False, "median", None, False), mode="median",
                                          freq_hz=P2.FREQ_HZ, source_level_db=P2.SOURCE_LEVEL_DB)
        sx["env_overrides"]["reward"] = copy.deepcopy(reward)  # finish() had set it on the overrides this line replaced (bug found 9 Nov 17:50: the first probes trained with the base config's reward)
        sx["eval_freq"] = 1_000_000
        sx["zero_untrained_env_inputs"] = True
        sx["_description"] = f"Stage 1 at {site} (single site, median profile observed, flat seabed), from Stage 0; debugging probe"
        out[f"S1x_{site}"] = sx
    # 11 Nov 2026: Stage 0 in the water of each site's own single-site stage -- the same spherical stage (100 Hz, 185
    # dB, random source and start, to the threshold or the 200 M cap) with that stage's ocean block (the flat seabed at
    # the site depth, the median profile observed) in place of the homogeneous 3900 m domain. The Stage 1 that follows
    # it is the unchanged single-site stage, so the s0x_<site> arms differ from s0s1 and s1x_<site> in the water of
    # Stage 0 alone.
    for site in P2.NINE_SITES:
        s0x = copy.deepcopy(s0)
        s0x["name"] = f"S0_{site}_spherical_sl185"
        s0x["env_overrides"]["ocean"] = copy.deepcopy((s1 if site == "atl3" else out[f"S1x_{site}"])["env_overrides"]["ocean"])
        s0x["_description"] = (f"Stage 0 at {site}: spherical spreading in the water of the single-site stage (flat seabed at the "
                               "site depth), random source and start, 100 Hz, 185 dB; to the promotion threshold.")
        out[f"S0x_{site}"] = s0x
    for key, st in out.items():
        corrected(st, reuse_field=key in ("S1", "S1d") or key.startswith("S1x_"))
    return out


def config(description: str, sts: list[dict], hp: dict, rd: bool) -> dict:
    v = P2._v32()
    cfg = v.training_config(description, sts, target_stage=sts[-1]["name"], stop_on_failure=True,
                            eval_freq=sts[-1]["eval_freq"], n_eval=100, ckpt_freq=1_000_000 if rd else 5_000_000,
                            tags=("paper-c", PREFIX), hyperparams=hp)
    cfg["seeds"] = list(SEEDS)
    cfg["device"] = "cpu"
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--params", required=True, help="JSON {trial: params} of the search's best trials")
    args = ap.parse_args()
    p = json.loads(Path(args.params).read_text())[str(args.trial)]
    hp, rw = hyperparams(p), reward_block(p)
    stage_hp_path = HERE / "cur5_stage_hp.json"  # {arm: {learning_rate, ent_coef, ppo_n_epochs, clip_range, "_source": ...}}
    stage_hp = json.loads(stage_hp_path.read_text()) if stage_hp_path.exists() else {}
    stage_hp = {a: {k: v for k, v in d.items() if not k.startswith("_")} for a, d in stage_hp.items()}
    S = stages(rw)
    src = f"configuration of search trial {args.trial}"
    arms = {
        "s0s1": ("Stage 0 then Stage 1, each to its promotion threshold", [S["S0"], S["S1"]], False, None),
        "s1d": ("Stage 1 from scratch to its threshold (does Stage 0 save time?)", [S["S1d"]], False, None),
        "s2": ("Stage 2 from the end of Stage 1, to the plateau", [S["S0"], S["S1"], S["S2"]], False,
               {"from": f"{PREFIX}_s0s1", "n_stages": 2, "require_promoted": True}),
        "s2d": ("Stage 2 from scratch, to the plateau (is a single-site stage needed?)", [S["S2d"]], False, None),
        "s3": ("Stage 3 from Stage 2's threshold checkpoint (RI then RD fine-tuning)", [S["S0"], S["S1"], S["S2"], S["S3"]], True,
               {"from": f"{PREFIX}_s2", "n_stages": 3, "gate_model": True}),
        # 10 Nov 2026: back in the restart; Stage 2d's hand-over checkpoint (threshold or budget).
        "s3f2d": ("Stage 3 from Stage 2d's hand-over checkpoint (is the single-site stage needed before Stage 3?)", [S["S2d"], S["S3"]], True,
                  {"from": f"{PREFIX}_s2d", "n_stages": 1, "gate_model": True}),
        "s3d": ("Stage 3 from scratch: the single-stage baseline (RD throughout)", [S["S3"]], True, None),
        # 26 Nov 2026: Stage 4a from random initialisation -- the Stage 4a environment unchanged (nine sites,
        # range-dependent, the field estimate observed at the vehicle), the 30 M budget, the S3-ablation's PPO selection
        # (fallback below), five seeds on shine.
        "s4d": ("Stage 4a from scratch: the S4-ablation (RD throughout, field estimate observed)",
                [{**S["S4a"], "_description": "Stage 4a from scratch (S4-ablation): nine sites, range-dependent, field estimate observed; to the 30M budget."}], True, None),
        # 5 Nov 2026: Stage 4 branches at the promotion checkpoint, like every other hand-over, while Stage 3 / Stage 2
        # train on to their plateaus as the matched no-mismatch arms.
        "s4a": ("Stage 4a from Stage 3's threshold checkpoint (final stage in the deployment setting), to the plateau",
                [S["S0"], S["S1"], S["S2"], S["S3"], S["S4a"]], True, {"from": f"{PREFIX}_s3", "n_stages": 4, "gate_model": True}),
        "s4b": ("Stage 4b from Stage 2's threshold checkpoint (the cheaper final stage), to the plateau",
                [S["S0"], S["S1"], S["S2"], {**S["S4b"], "timesteps": NO_CAP}], False, {"from": f"{PREFIX}_s2", "n_stages": 3, "gate_model": True}),
    }
    for site in P2.NINE_SITES:
        if site != "atl3":
            arms[f"s1x_{site}"] = (f"Stage 1 at {site} from Stage 0, one seed (environment probe)", [S["S0"], S[f"S1x_{site}"]], False,
                                   {"from": f"{PREFIX}_s0s1", "n_stages": 1, "require_promoted": True})
    # 9 Nov 2026: Stage 3 straight from each site's Stage 1 checkpoint (promotion or budget), with the hand-over fold,
    # trained with the Stage 3 change-point selection (cur5_stage_hp.json, copied from s3 by the phase script).
    for site in P2.NINE_SITES:
        if site != "atl3":
            s3x = copy.deepcopy(S["S3"])
            s3x["zero_untrained_env_inputs"] = True  # the single-site stage held its environmental slots constant
            s3x["_description"] = f"Stage 3 (nine sites, range-dependent) from Stage 1 at {site}, skipping Stage 2"
            arms[f"s3f1x_{site}"] = (f"Stage 3 from Stage 1 at {site} (no Stage 2), one seed", [S["S0"], S[f"S1x_{site}"], s3x], True,
                                     {"from": f"{PREFIX}_s1x_{site}", "n_stages": 2, "require_promoted": True})
    # 9 Nov 2026: each site's chain also gets a single-seed Stage 4b (range-independent mismatch, from its Stage 1
    # checkpoint, skipping Stage 2) and Stage 4a (range-dependent mismatch, from its Stage 3 follow-on's hand-over);
    # both train with the main programme's Stage 4 selections (copied in cur5_stage_hp.json by the phase script).
    for site in P2.NINE_SITES:
        if site != "atl3":
            s4bx = copy.deepcopy(S["S4b"]); s4bx["zero_untrained_env_inputs"] = True
            s4bx["_description"] = f"Stage 4b (nine sites, range-independent, forecast-error estimate observed) from Stage 1 at {site}"
            arms[f"s4bf1x_{site}"] = (f"Stage 4b from Stage 1 at {site} (no Stage 2), one seed", [S["S0"], S[f"S1x_{site}"], s4bx], False,
                                      {"from": f"{PREFIX}_s1x_{site}", "n_stages": 2, "require_promoted": True})
            s3x_for_4a = copy.deepcopy(S["S3"]); s3x_for_4a["zero_untrained_env_inputs"] = True
            arms[f"s4af1x_{site}"] = (f"Stage 4a from the Stage 3 follow-on of Stage 1 at {site}, one seed", [S["S0"], S[f"S1x_{site}"], s3x_for_4a, S["S4a"]], True,
                                      {"from": f"{PREFIX}_s3f1x_{site}", "n_stages": 3, "require_promoted": True, "gate_model": True})
    # 11 Nov 2026: the site-specific Stage 0 test (see stages()): Stage 0 in each site's water, then that site's Stage 1.
    for site in P2.NINE_SITES:
        arms[f"s0x_{site}"] = (f"Stage 0 in the water of {site}, then Stage 1 at {site} (does Stage 0 in the deep domain slow Stage 1?)",
                               [S[f"S0x_{site}"], S["S1"] if site == "atl3" else S[f"S1x_{site}"]], False, None)
    # 11 Nov 2026: the test's third stage. It is Stage 3 (range-dependent over the charted seabed, a training day
    # observed, the 30 M cap, to the plateau) with the one site's block in place of the nine, from the final policy of
    # that site's test Stage 1 (threshold or step cap), trained with the Stage 3 selection. A test, not a paper arm.
    for site in P2.NINE_SITES:
        s3s = copy.deepcopy(S["S3"])
        oc = s3s["env_overrides"]["ocean"]
        oc["sites"] = [b for b in oc["sites"] if Path(b["ssp_mismatch"]["profile_cache"]).name == f"{site}_train_tb.npz"]
        assert len(oc["sites"]) == 1, (site, len(oc["sites"]))
        s3s["name"] = f"S3_{site}_rd_true"
        s3s["zero_untrained_env_inputs"] = True  # the single-site stage held its environmental slots constant
        s3s["_description"] = f"Stage 3 at {site} alone (range-dependent, charted seabed) from the test Stage 1 at {site}"
        arms[f"s3x0_{site}"] = (f"Stage 0 and Stage 1 at {site}, then range-dependent Stage 3 at {site} alone (test)",
                                [S[f"S0x_{site}"], S["S1"] if site == "atl3" else S[f"S1x_{site}"], s3s], True,
                                {"from": f"{PREFIX}_s0x_{site}", "n_stages": 2})
        # 12 Nov 2026: the test's last stages, each at the one site. Stage 4b (range-independent, the space-and-time
        # estimate observed, the 200 M cap) from the final policy of the test Stage 1, with the Stage 4b selection;
        # Stage 4a (range-dependent, the time-only estimate observed, the 30 M cap) from the hand-over checkpoint of the
        # test Stage 3, with the Stage 3 selection. Both to the plateau, seeds 42 to 44. Tests, not paper arms.
        s1_site = S["S1"] if site == "atl3" else S[f"S1x_{site}"]
        s4as, s4bs = copy.deepcopy(S["S4a"]), copy.deepcopy(S["S4b"])
        for st in (s4as, s4bs):
            oc4 = st["env_overrides"]["ocean"]
            oc4["sites"] = [b for b in oc4["sites"] if Path(b["ssp_mismatch"]["profile_cache"]).name == f"{site}_train_tb.npz"]
            assert len(oc4["sites"]) == 1, (site, len(oc4["sites"]))
        s4as["name"] = f"S4a_{site}_rd_ch6"
        s4as["_description"] = f"Stage 4a at {site} alone (range-dependent, estimate observed) from the test Stage 3 at {site}"
        s4bs["name"] = f"S4b_{site}_ri_ch6"
        s4bs["zero_untrained_env_inputs"] = True  # the single-site stage held its environmental slots constant
        s4bs["_description"] = f"Stage 4b at {site} alone (range-independent, estimate observed) from the test Stage 1 at {site}"
        arms[f"s4bx0_{site}"] = (f"Stage 0 and Stage 1 at {site}, then range-independent Stage 4b at {site} alone (test)",
                                 [S[f"S0x_{site}"], s1_site, s4bs], False, {"from": f"{PREFIX}_s0x_{site}", "n_stages": 2})
        arms[f"s4ax0_{site}"] = (f"Stage 0, Stage 1 and Stage 3 at {site}, then range-dependent Stage 4a at {site} alone (test)",
                                 [S[f"S0x_{site}"], s1_site, s3s, s4as], True,
                                 {"from": f"{PREFIX}_s3x0_{site}", "n_stages": 3, "gate_model": True})
    # 11 Nov 2026: the chain without Stage 0. Stage 2 from the threshold policy of the from-scratch Stage 1 (s1d), to
    # the plateau, then Stage 3 from that Stage 2's threshold checkpoint: the hand-overs of s2 and s3, with the Stage 2
    # and Stage 3 selections. Seeds 42 to 44. A test, not a paper arm.
    arms["s2f1d"] = ("Stage 2 from the from-scratch Stage 1 (no Stage 0), to the plateau (test)", [S["S1d"], S["S2"]], False,
                     {"from": f"{PREFIX}_s1d", "n_stages": 1, "require_promoted": True})
    arms["s3f1d"] = ("Stage 3 from the threshold checkpoint of the Stage 2 without Stage 0 (test)", [S["S1d"], S["S2"], S["S3"]], True,
                     {"from": f"{PREFIX}_s2f1d", "n_stages": 2, "gate_model": True})
    registry = {}
    for arm, (desc, sts, rd, reuse) in arms.items():
        name = f"{PREFIX}_{arm}"
        arm_hp = dict(hp)
        if arm not in ("s0s1", "s1d") and not arm.startswith(("s1x_", "s0x_")):  # the Stage 1 settings for the Stage 1 probes too
            # 6 Nov 2026: the multi-site stages' PPO settings come from a 5-hour change-point search each, recorded per
            # arm in cur5_stage_hp.json by experiments/paper_c/hex/cur5_select.py. Until an arm's search has reported,
            # it trains at MULTISITE_LR with the other trial-61 settings (the searched rate, selected on Stage 1 alone,
            # erodes a carried-over policy in the nine-site mixture: 36 % vs 41-57 % at 1e-4 after 10M steps).
            arm_hp["learning_rate"] = MULTISITE_LR
            # 10 Nov 2026: Stage 4a has no search of its own, so it and the per-site Stage 4a's train with the Stage 3
            # selection: the same range-dependent solver setting, warm-started from Stage 3. S4d (26 Nov 2026): the
            # from-scratch range-dependent selection of S3d (same propagation, same initialisation; only the observed
            # sound speed differs). Equal to trial 61 at MULTISITE_LR.
            fallback = "s3d" if arm == "s4d" else "s3" if arm in ("s4a", "s3f1d") or arm.startswith(("s4af1x_", "s3x0_", "s4ax0_")) else "s4b" if arm.startswith("s4bx0_") else "s2" if arm == "s2f1d" else arm
            arm_hp.update(stage_hp.get(arm, stage_hp.get(fallback, {})))
            # 7 Nov 2026: the Stage 2 search's best trial (ent_coef 7.6e-3) randomised the carried-over policy -- seed
            # 45 fell from 55 % at 2M steps to 18-25 % at 60M while its policy entropy rose from 0.9 to 3.6 nats
            # (uniform over the 112 actions is 4.7), because the bonus of a near-uniform policy (ent_coef x 3.6 = 0.027
            # per step) outweighed the step penalty of 0.01. Rule: the bonus of a uniform policy, ent_coef x ln(112),
            # may not exceed the step penalty, so ent_coef <= 2.1e-3; the selections are made under that bound
            # (cur5_select.py --max-ent-coef) and later searches use it as the upper limit of the entropy range.
            assert arm_hp["ent_coef"] <= 0.0021, (arm, arm_hp["ent_coef"])
        cfg = config(f"Paper C multi-stage curriculum ({src}), arm {arm}: {desc}.", sts, arm_hp, rd)
        (HERE / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        entry = {"config": f"{name}.json", "env_config": P2.ENV_CONFIG, "description": f"cur5 {arm}: {desc} ({src})",
                 "est_hours_per_seed": 80 if rd else 12}
        if reuse:
            entry["reuse"] = reuse
        registry[name] = entry
    (HERE / f"{PREFIX}_registry.json").write_text(json.dumps(registry, indent=1) + "\n")
    print(f"wrote {len(arms)} configs and {PREFIX}_registry.json for trial {args.trial}: reward {rw}, hyperparams {hp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
