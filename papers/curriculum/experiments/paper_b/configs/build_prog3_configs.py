#!/usr/bin/env python3
"""Configs for the revised programme's Stage 1 work (4 Nov 2026).

Stage 1 is the MARLIN paper's task (atl3_cached_direct): ATL3, Range-independent (median mode), the site's median
profile in every episode, a flat seabed at the box median (4924 m), random source and start, 15 Hz, 190 dB, the
MARLIN learner. The speed ablation asks why the prog2 Stage 1 (E0a) learned several times more slowly than the ten
MARLIN runs: it changes one factor at a time from MARLIN's exact setup, at MARLIN's learner and reward, 20M steps,
evaluation every 1M steps on 100 episodes, no early stop.

  abl_a0_marlin   MARLIN exactly: 51-value observation (env_config_atl3.json), median profile, flat seabed
  abl_a1_obs143   + the 143-value observation (env_config_prog_v2.json)
  abl_a2_daily    + a training-block day as the truth in every episode, observed (the prog2 Stage 1 profile)
  abl_a3_gebco    + the real GEBCO seabed for the platform clamp and the seabed observation

prog3_s1_atl3.json defines the new Stage 1 (the 143-value observation on MARLIN's task) for the search.
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
base = json.loads((HERE / "atl3_cached_direct.json").read_text())
STEPS = 20_000_000


def ablation(name, desc, **ov):
    c = copy.deepcopy(base)
    c["_description"] = desc
    c["total_timesteps"] = STEPS
    st = c["curriculum"]["stages"][0]
    st["name"] = name
    st["timesteps"] = STEPS
    st["early_stop"] = False
    o = st["env_overrides"]["ocean"]
    if ov.get("daily"):
        o["ssp_mismatch"]["mismatch_scale"] = 1.0
        o["ssp_mismatch"]["observed_profile"] = "true"
    if ov.get("gebco"):
        o["bathymetry"] = {"type": "gebco"}
        o["gebco_path"] = "experiments/paper_b/cache/gebco_atl3_subset.nc"
    c.setdefault("wandb", {})["enabled"] = False
    (HERE / f"{name}.json").write_text(json.dumps(c, indent=1) + "\n")


ablation("abl_a0_marlin", "Speed ablation A0: MARLIN's atl3_cached_direct exactly, 20M steps.")
ablation("abl_a1_obs143", "Speed ablation A1: A0 with the 143-value observation (env_config_prog_v2.json), 20M steps.")
ablation("abl_a2_daily", "Speed ablation A2: A0 with a training-block day as the observed truth in every episode, 20M steps.", daily=True)
ablation("abl_a3_gebco", "Speed ablation A3: A0 with the real GEBCO seabed (platform clamp and observation), 20M steps.", gebco=True)

s1 = copy.deepcopy(base)
s1["_description"] = ("Revised Stage 1 (4 Nov 2026): MARLIN's ATL3 task (median profile every episode, flat 4924 m seabed, "
                      "random source and start) with the 143-value observation; to the gate.")
st = s1["curriculum"]["stages"][0]
st["name"] = "S1_atl3_ri_median"
s1.setdefault("wandb", {})["enabled"] = False
(HERE / "prog3_s1_atl3.json").write_text(json.dumps(s1, indent=1) + "\n")

REG = {
    "abl_a0_marlin": {"config": "abl_a0_marlin.json", "env_config": "env_config_atl3.json", "description": "speed ablation A0: MARLIN exact", "est_hours_per_seed": 4},
    "abl_a1_obs143": {"config": "abl_a1_obs143.json", "env_config": "env_config_prog_v2.json", "description": "speed ablation A1: +143-value observation", "est_hours_per_seed": 4},
    "abl_a2_daily": {"config": "abl_a2_daily.json", "env_config": "env_config_atl3.json", "description": "speed ablation A2: +daily observed profile", "est_hours_per_seed": 4},
    "abl_a3_gebco": {"config": "abl_a3_gebco.json", "env_config": "env_config_atl3.json", "description": "speed ablation A3: +GEBCO seabed", "est_hours_per_seed": 4},
}
(HERE / "prog3_registry.json").write_text(json.dumps(REG, indent=1) + "\n")
print("wrote", ", ".join(REG), "and prog3_s1_atl3.json")
