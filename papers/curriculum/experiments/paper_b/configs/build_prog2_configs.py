#!/usr/bin/env python
"""Paper C revised programme (prog-v2, 3 Nov 2026): config generator.

* Observation, 143 values (env_config_prog_v2.json, written here from env_config_atl3_envobs_v4.json):
  the 51 MARLIN values, the 16-value forward seabed section, the 72-value fixed profile encoding
  (24 depths, coarse + fine sin/cos) and 4 date-time values (sin/cos of the day of year and of the
  hour of day of the episode's ocean state; zeros in the idealised spherical ocean).
* Gate, every stage: Wilson 95 % lower bound >= 0.70 and mean return >= 200 at two consecutive
  evaluations of 100 deterministic episodes, the evaluations alternating between two disjoint fixed
  sets A and B (gate_alternate_sets), so the two passes are one A and one B evaluation. Each stage
  type has its own fixed seed base (eval_seed_offset), so the same stage type is gated on the same
  episodes whatever comes before it (E1-A and E1-B; E2-A, E2-B and E2-C).
* Convergence (E1, E2): the stage trains past its gate (early_stop false) and stops after 5
  consecutive evaluations without a new best lower bound once 20 have run, or at its cap; the
  checkpoint of the first gate pass is kept (gate_model.zip, save_gate_model) and the next stage
  starts from it (run_experiments.py reuse with gate_model and require_promoted).
* Evaluation every 2M steps in the Range-independent (RI) stages and every 1M in the Range-dependent
  (RD) stages; the spherical stages keep the ladder's 500k cadence.
* Task: 15 Hz, 190 dB, 90 dB noise, 10 dB threshold, the 865-step battery, MARLIN's reward, gamma and
  hyperparameters (build_v32_configs.HYPERPARAMS); the day's true profile observed (observed_profile
  "true": every episode draws a training-block day of the site as the truth and observes it). The
  RI stages solve the field over the site's flat median depth and use the real GEBCO seabed for the
  platform clamp and the seabed observation (real_seabed, as C1/C2 of the pcv chains); the RD stages
  solve the PE every step over the real seabed. Nine sites, training block (Jun 2022 to Apr 2025);
  the held-out 2025 block is for testing only (experiments/paper_c/benchmark_prog2.py).

Arms (registered in run_experiments.py as prog2_<arm>):

  e0a  Stage 1 (P1, RI ATL3) from scratch to its gate, 200M cap
  e0b  S3 spherical from scratch to its gate, then P1 to its gate
  e0c  S1 -> S2 -> S3 (the plain ladder's spherical stages) -> P1, each to its gate
  e1a  P2 (RI, nine sites) from e0a's gate checkpoint to the plateau, 200M cap
  e1b  P2 from scratch to the plateau, 200M cap
  e2a  P3 (RD, nine sites) from e1a's P2 gate checkpoint to the plateau, 30M cap
  e2b  P3 from e1b's P2 gate checkpoint to the plateau, 30M cap
  e2c  P3 from scratch to the plateau or the 30M cap

The first real-ocean stage after a spherical one (P1 in e0b and e0c) takes the spherical model over
with the first-layer columns of the environmental and date-time slots zeroed
(zero_untrained_env_inputs; those slots are zeros in the spherical ocean), the pcv5 protocol of
2 Nov 2026. PROG2_ZERO_HANDOVER=0 at build time leaves them as trained.

Usage: python experiments/paper_b/configs/build_prog2_configs.py   (writes the JSONs; launches nothing)
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_B = HERE.parent

PREFIX = "prog2"
ENV_CONFIG = "env_config_prog_v2.json"
ENV_BASE = "env_config_atl3_envobs_v4.json"

SOURCE_LEVEL_DB = 190.0
FREQ_HZ = 15.0
OBSERVED = "true"

#: The nine sites (deep, shelf, shallow); a stratified gate takes site = seed % 9 in this order.
NINE_SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia",
              "north_sea", "yellow_sea", "persian_gulf"]

#: Gate (every stage).
GATE = {"success_threshold": 0.70, "min_reward": 200, "promotion_rule": "lcb95", "required_consecutive": 2,
        "n_eval_episodes": 100}
GATE_SET_B_OFFSET = 500
#: Seed base of gate set A per stage type (seed * 100000 + offset); set B is offset + 500. Disjoint from the
#: legacy per-index bases ((index + 1) * 1000 < 20000) and from the target-task seeds (offset 0).
EVAL_SEED_OFFSET = {"S1_fixed_fixed": 21_000, "S2_fixed_random": 22_000, "S3_random_random": 23_000,
                    "P1_atl3_ri_true": 20_000, "P2_ninesite_ri_true": 30_000, "P3_ninesite_rd_true": 40_000}

RI_CAP = 200_000_000
RD_CAP = 30_000_000
RI_EVAL_FREQ = 2_000_000
RD_EVAL_FREQ = 1_000_000
PLATEAU_PATIENCE = 5
PLATEAU_MIN_EVALS = 20
RI_CKPT_FREQ = 5_000_000
RD_CKPT_FREQ = 1_000_000
SEEDS = list(range(42, 52))  # at least 10 seeds per main condition (plan section 3)

ZERO_HANDOVER = os.environ.get("PROG2_ZERO_HANDOVER", "1") == "1"


def _v32():
    """The v32 helpers (HYPERPARAMS, cached_pe, stage, site_ocean, multisite_ocean, training_config), read-only."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import build_v32_configs  # noqa: E402

    return build_v32_configs


def env_config() -> dict:
    """env_config_prog_v2.json: env_config_atl3_envobs_v4.json with the date-time component on (143 values)."""
    cfg = json.loads((PAPER_B / ENV_BASE).read_text())
    cfg["_description"] = (
        "Paper C revised programme (prog-v2, 3 Nov 2026): the 143-value observation = the 51 MARLIN values "
        "(env_config_atl3.json) + the 16-value forward seabed section + the 72-value fixed profile encoding of "
        f"{ENV_BASE} (24 depths 0-4000 m, coarse (c - 1500) / 60 plus a fine sin/cos pair of 12 m/s period, -1 below "
        "the seabed, zeros in the idealised ocean) + 4 date-time values (sin/cos of the day of year and of the hour "
        "of day of the episode's ocean state, i.e. the drawn truth's date; zeros in the idealised ocean). Generated "
        "by configs/build_prog2_configs.py from " + ENV_BASE + "; everything else is MARLIN's environment."
    )
    cfg["observation"]["components"]["date_time"] = {"enabled": True, "day_of_year": True, "hour_of_day": True}
    return cfg


def _gated(st: dict, name: str, *, early_stop: bool, plateau: bool) -> dict:
    """Apply the programme's gate (and, for convergence stages, the plateau stop) to a stage dict."""
    st = copy.deepcopy(st)
    st.update(GATE)
    st["early_stop"] = early_stop
    st["gate_alternate_sets"] = True
    st["gate_set_b_offset"] = GATE_SET_B_OFFSET
    st["eval_seed_offset"] = EVAL_SEED_OFFSET[name]
    st["save_gate_model"] = True
    if plateau:
        st["plateau_patience"] = PLATEAU_PATIENCE
        st["plateau_min_evals"] = PLATEAU_MIN_EVALS
    return st


def spherical_stages() -> list[dict]:
    """The plain ladder's S1-S3 (paperc_ladder_plainent.json) with the programme's gate, to the gate each."""
    plain = json.loads((HERE / "paperc_ladder_plainent.json").read_text())
    stages = copy.deepcopy(plain["curriculum"]["stages"][:3])
    assert [s["name"] for s in stages] == ["S1_fixed_fixed", "S2_fixed_random", "S3_random_random"]
    return [_gated(s, s["name"], early_stop=True, plateau=False) for s in stages]


def p1_stage(handover: bool = False) -> dict:
    """Stage 1 (P1): Range-independent PE at ATL3, the MARLIN task, the day's true profile observed, to the gate."""
    v = _v32()
    ocean = v.site_ocean("atl3", 1.0, False, OBSERVED, None, real_seabed=True)
    st = v.stage(
        "P1_atl3_ri_true",
        v.cached_pe(ocean, mode="median", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        RI_CAP, GATE["success_threshold"], GATE["min_reward"], RI_EVAL_FREQ, eval_freq=RI_EVAL_FREQ,
        n_eval=GATE["n_eval_episodes"], early_stop=True,
        description=("Stage 1 (prog-v2): Range-independent (median-mode) PE at ATL3 over the training block, 15 Hz, "
                     "190 dB, the MARLIN task (random x,y at constant depth, 865-step battery, MARLIN reward); every "
                     "episode draws a training-block day as the truth and observes it; the real GEBCO seabed for the "
                     "platform clamp and the seabed observation, the field over the flat median depth; to the gate, "
                     "200M cap."),
    )
    st = _gated(st, "P1_atl3_ri_true", early_stop=True, plateau=False)
    if handover and ZERO_HANDOVER:
        st["zero_untrained_env_inputs"] = True
        st["_description"] += (" Takes the spherical model over with the first-layer columns of the 92 seabed, "
                               "profile and date-time slots zeroed (zeros in the spherical ocean).")
    return st


def _nine_site_ocean(range_dependent: bool) -> dict:
    v = _v32()
    ocean = v.multisite_ocean(NINE_SITES, 1.0, range_dependent, OBSERVED, None, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    for block in ocean["sites"]:
        sm = block["ssp_mismatch"]
        assert sm["observed_profile"] == OBSERVED and sm["mismatch_scale"] == 1.0 and "_train_tb" in sm["profile_cache"]
    return ocean


def p2_stage() -> dict:
    """P2: Range-independent PE over the nine sites (training block), to the plateau, 200M cap."""
    v = _v32()
    st = v.stage(
        "P2_ninesite_ri_true",
        v.cached_pe(_nine_site_ocean(False), mode="median", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        RI_CAP, GATE["success_threshold"], GATE["min_reward"], RI_EVAL_FREQ, eval_freq=RI_EVAL_FREQ,
        n_eval=GATE["n_eval_episodes"], early_stop=False,
        description=("P2 (prog-v2): Range-independent (median-mode) PE over all nine sites (ATL3, NE Pacific, Indian "
                     "Ocean, Celtic Sea, Grand Banks, NW Australia, North Sea, Yellow Sea, Persian Gulf), training block, "
                     "15 Hz, 190 dB; every episode draws a site and a training day of its record as the truth and "
                     "observes it; real seabeds for the platform, the field over each site's flat median depth; gate "
                     "episodes stratified by site (seed % 9) with the day independent of the site. Trains past the gate "
                     "to the plateau (5 evaluations without a new best lower bound once 20 have run) or 200M; the gate "
                     "checkpoint is kept."),
    )
    return _gated(st, "P2_ninesite_ri_true", early_stop=False, plateau=True)


def p3_stage() -> dict:
    """P3: Range-dependent PE over the real seabed at the nine sites, to the plateau, 30M cap, evaluation every 1M."""
    v = _v32()
    st = v.stage(
        "P3_ninesite_rd_true",
        v.cached_pe(_nine_site_ocean(True), mode="full", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        RD_CAP, GATE["success_threshold"], GATE["min_reward"], RD_EVAL_FREQ, eval_freq=RD_EVAL_FREQ,
        n_eval=GATE["n_eval_episodes"], early_stop=False,
        description=("P3 (prog-v2): Range-dependent PE (solved every step over the real GEBCO seabed) at all nine sites, "
                     "training block, 15 Hz, 190 dB, the day's true profile observed; gate episodes stratified by site "
                     "with the day independent of the site; evaluation every 1M; to the plateau (5 evaluations without a "
                     "new best lower bound once 20 have run) or the 30M cap; the gate checkpoint is kept."),
    )
    return _gated(st, "P3_ninesite_rd_true", early_stop=False, plateau=True)


def _config(description: str, stages: list[dict], ckpt_freq: int) -> dict:
    v = _v32()
    cfg = v.training_config(description, stages, target_stage=stages[-1]["name"], stop_on_failure=True,
                            eval_freq=stages[-1]["eval_freq"], n_eval=GATE["n_eval_episodes"], ckpt_freq=ckpt_freq,
                            tags=("paper-c", "prog2"), hyperparams=dict(v.HYPERPARAMS))
    cfg["seeds"] = list(SEEDS)
    return cfg


def configs() -> dict[str, dict]:
    s1, s2, s3 = spherical_stages()
    p1, p1_ho = p1_stage(False), p1_stage(True)
    p2, p3 = p2_stage(), p3_stage()
    return {
        f"{PREFIX}_e0a.json": _config("prog-v2 E0a: Stage 1 (RI ATL3) from scratch to its gate, 200M cap.", [p1], RI_CKPT_FREQ),
        f"{PREFIX}_e0b.json": _config("prog-v2 E0b: S3 spherical (random start and source) from scratch to its gate, then "
                                      "Stage 1 (RI ATL3) to its gate; does spherical pretraining save time?",
                                      [s3, p1_ho], RI_CKPT_FREQ),
        f"{PREFIX}_e0c.json": _config("prog-v2 E0c: S1 (fixed/fixed) -> S2 (fixed/random) -> S3 -> Stage 1 (RI ATL3), each "
                                      "to its gate; does an ill-informed stage (fixed source) degrade training?",
                                      [s1, s2, s3, p1_ho], RI_CKPT_FREQ),
        f"{PREFIX}_e1a.json": _config("prog-v2 E1-A: prog2_e0a's Stage 1 reused at its gate checkpoint, then RI over all nine "
                                      "sites to the plateau (200M cap), gate checkpoint kept.", [p1, p2], RI_CKPT_FREQ),
        f"{PREFIX}_e1b.json": _config("prog-v2 E1-B: RI over all nine sites from scratch to the plateau (200M cap), gate "
                                      "checkpoint kept; is Stage 1 needed?", [p2], RI_CKPT_FREQ),
        f"{PREFIX}_e2a.json": _config("prog-v2 E2-A: prog2_e1a's stages reused, P2 at its nine-site gate checkpoint, then RD "
                                      "over the real seabed at all nine sites to the plateau (30M cap).", [p1, p2, p3],
                                      RD_CKPT_FREQ),
        f"{PREFIX}_e2b.json": _config("prog-v2 E2-B: prog2_e1b's P2 reused at its nine-site gate checkpoint, then RD over the "
                                      "real seabed at all nine sites to the plateau (30M cap).", [p2, p3], RD_CKPT_FREQ),
        f"{PREFIX}_e2c.json": _config("prog-v2 E2-C: RD over the real seabed at all nine sites from scratch, to the plateau "
                                      "or the 30M cap (the single-stage baseline).", [p3], RD_CKPT_FREQ),
    }


def main() -> None:
    path = PAPER_B / ENV_CONFIG
    path.write_text(json.dumps(env_config(), indent=2) + "\n")
    print("wrote", path)
    for name, cfg in configs().items():
        (HERE / name).write_text(json.dumps(cfg, indent=2) + "\n")
        print("wrote", HERE / name)


if __name__ == "__main__":
    main()
