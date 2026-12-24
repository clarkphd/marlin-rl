#!/usr/bin/env python
"""Paper C programme of 24 Oct 2026: config generator.

Every stage at 15 Hz and 190 dB.

Two chains come from the same functions, selected by a prefix (``PROGRAMMES``):

``pcv4`` (24 Oct 2026): the profile is observed with the split encoding
(env_config_atl3_envobs_v3.json: a site label at fixed depths plus a day state against the
site's training median), whose environmental components are zero in the spherical stages,
so S1-S3 are reused from paperc_ladder_plainent per seed.

``pcv5``: the profile is observed with the fixed encoding (env_config_atl3_envobs_v4.json: the sound speed at 24
fixed depths, each as the coarse channel (c - 1500) / 60 plus a fine sin/cos pair with a 12 m/s period, 72 slots, a
139-D observation). A Munk column is then a set of non-zero constants, so the spherical stages cannot be reused from
a deviation-encoded run: ``pcv5_s123`` retrains S1-S3 (the plain ladder's stage definitions, with the S1/S2 entropy
warm-up of paperc_ladder.json), and the pcv5 chain reuses that.

``<prefix>_direct_ri`` (31 Oct 2026) is a second, cheap direct baseline for both chains: PPO from
scratch in the Range-independent (median-mode) setting across the four training sites with the
chain's deployment estimate observed, the C2 site blocks, 100M cap (PCV_DIRECT_RI_CAP). The full-mode
direct run alone trains in the hardest setting, so it cannot show whether the spherical and
Range-independent stages are what matters.

Design change of 31 Oct 2026 (pcv5 only; ``PROGRAMMES[...]["final_arm"]``, ``"extra_c4_arms"`` and
``"c2_controls"``):

* the deployment condition is the CMEMS forecast error, not a dated estimate. The curriculum's final
  stage is the arm ``sel`` (observed profile "selected", thesis chapter 6's selection-based estimate:
  an unmodified real pool state drawn from the selection_k states whose pooled deviation from the
  truth is matched to the site's sigma_target, pre-filtered at selection_alpha * sigma_target;
  ``ssp_mismatch.sigma_target`` filled per site by sites.ocean_block from
  experiments/paper_c/output/sigma_target_sites.json). The arm ``fc`` (observed "forecast": the truth
  moved towards a random other training day until the column RMS error is sigma_target, a scaled
  anomaly) stays as a realisation check; the ``lag`` arm stays; in run_experiments.py ``true``,
  ``clim`` and ``fc`` are budget-matched to ``sel``;
* both direct runs observe the selection-based estimate (``direct_config(prefix, observed=...)``);
* single-site C2 controls at the other three training sites (``c2single_site_config``) and two
  "dose" arms with a pair of sites (``c2dose_config``: deep2 = ATL3 + NE Pacific, mixed2 = ATL3 +
  Celtic Sea), all budget-matched to <prefix>_c2's realised C2 steps, so generalisation can be
  plotted against 1, 2 and 4 training sites.

pcv4's configs are unchanged by this.

This file only adds configs; it does not edit build_v32_configs.py, which running evaluation
processes import (it imports that module's stage helpers read-only). Plan:
PaperC_CurriculumSimToReal/PLAN_ssp_realism_curriculum_2026-10-24.md.

Usage: python experiments/paper_b/configs/build_pcv4_configs.py   (writes the JSONs next to this file)
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: Every stage of the programme at one source level (a decided constraint: no per-site levels).
SOURCE_LEVEL_DB = 190.0
FREQ_HZ = 15.0
C2_CAP = 40_000_000

#: The two chains. ``encoding`` and ``env_config`` name the profile observation (the env config is
#: chosen in run_experiments.py; the JSONs only describe it); ``s123`` names where the spherical
#: stages come from, in the words of the descriptions; ``warmup`` adds the S1/S2 entropy warm-up;
#: ``final_arm`` is the C4 arm that is the curriculum's final stage (its observed profile is the
#: deployment condition the direct runs observe, and run_experiments.py budget-matches the other
#: mismatch arms to it); ``extra_c4_arms`` are the C4 arms emitted beyond lag/true/clim;
#: ``c2_controls`` says whether the chain emits the extra C2-budget controls (single sites and site
#: pairs; the ATL3 single-site control, <prefix>_c2single, is in every chain).
PROGRAMMES = {
    "pcv4": {"encoding": "split", "env_config": "env_config_atl3_envobs_v3.json", "s123": "the plain ladder",
             "warmup": False, "final_arm": "lag", "extra_c4_arms": [], "c2_controls": False},
    "pcv5": {"encoding": "fixed", "env_config": os.environ.get("PCV5_ENV_CONFIG", "env_config_atl3_envobs_v4.json"),
             "s123": "pcv5_s123",
             "warmup": False, "final_arm": "sel", "extra_c4_arms": ["fc", "sel"], "c2_controls": True,
             "zero_handover": os.environ.get("PCV5_ZERO_HANDOVER", "1") == "1"},
}
# Default flipped to "1" on 2 Nov 2026 09:05: seed 42's C1 collapsed without the zeroed hand-over (1-4 % after one
# approx_kl 0.109 update) and passed with it (73 % at 72M, 4.6 h), so the hand-over zeroing is the pcv5 protocol for
# every seed (chain_pcv5_run6.sh exports the same). Set PCV5_ZERO_HANDOVER=0 to build the configs without it.
# PCV5_ENV_CONFIG (2 Nov 2026, inert by default): the fixed-encoding env config the pcv5 experiments point at. The
# prepared alternative env_config_atl3_envobs_v5.json differs from v4 only in ssp_fine_period_m_s 60 (v4: 12): across
# ATL3's 179 training profiles the 12 m/s fine channels have a median per-depth std of 0.55 (a uniform phase gives
# 0.71) and wrap at 9 of 24 depths, i.e. they are noise-like; at 60 m/s the std is 0.12, nothing wraps, and the
# resolution near c0 is still 6x the coarse channel's. S1-S3 observe zeros under either, so they need no retraining.
# The yardstick scorer must use the same file (hf_queue5.sh hard-codes v4).
# "warmup" False for pcv5 since 1 Nov 2026 21:20 (it was True until then). Every S1-S3 ladder with the S1/S2 entropy
# warm-up (ent_coef 0.01) has gone on to miss C2's gate at the 40M cap and to need a long C1: pcv4 seed 42 (C1 32M,
# C2 63 % at cap), pcv4 seed 45 (C1 20M, C2 56 %), pcv5 seed 44 (C1 42M, C2 <= 54 %); the one plain ladder (pcv4 seed
# 44, paperc_ladder_plainent) passed C1 at 9M and C2 at 13M. The pcv5 warm-up attempt for seed 44 is archived under
# results/v32/pcv5_*/_warmup_seed_44 as an ablation and its yardstick cells renamed hf5w_*.
# "zero_handover" (1 Nov 2026, pcv5 only; switched on by PCV5_ZERO_HANDOVER=1 at build time, OFF by default): C1 zeroes
# the first-layer columns of the 88 bathymetry and sound-speed slots when it takes the spherical model over
# (CurriculumStageConfig.zero_untrained_env_inputs). The idealised stages observe zeros there, so those columns were
# never trained. Seed 44's C1 ran and PASSED without it (71 % at 42M, 2.9 h, after a long dip), and the measured
# hand-over effect is small (the S3 model in the C1 environment: 35.0 % untouched, 37.5 % zeroed, n = 200), so the
# programme keeps one protocol for every seed: off. The chain switches it on only to retry a seed whose C1 reached
# its cap without passing (chain_pcv5_run3.sh), and says so in the log.

#: The observed profile of each C4 arm (ssp_mismatch.observed_profile).
ARM_OBSERVED = {"lag": "lagged", "true": "true", "clim": "median", "fc": "forecast", "sel": "selected"}

#: The observed profiles whose site blocks carry a per-site sigma_target (the forecast-error estimates).
SIGMA_OBSERVED = ("forecast", "selected")

#: Short names and labels of the training sites other than ATL3, for the single-site controls.
SITE_SLUGS = {"ne_pacific": "nepac", "celtic_sea": "celtic", "nw_australia": "nwaus"}
SITE_LABELS = {"atl3": "ATL3", "ne_pacific": "NE Pacific", "celtic_sea": "Celtic Sea", "nw_australia": "NW Australia"}

#: The "dose" arms: pairs of training sites for the C2 task (1, 2 and 4 sites can then be compared).
DOSE_ARMS = {"deep2": ["atl3", "ne_pacific"], "mixed2": ["atl3", "celtic_sea"]}

#: The S1/S2 entropy warm-up of paperc_ladder.json (seeds 42 and 45): the raised coefficient in the
#: two fixed-source stages only, the MARLIN value from S3 (build_v32_configs.ENT_COEF_WARMUP).
ENT_COEF_WARMUP = 0.01


def _plain() -> dict:
    return json.loads((HERE / "paperc_ladder_plainent.json").read_text())


def _v32():
    """The v32 stage helpers (TRAIN_SITES, multisite_ocean, cached_pe, stage), imported read-only."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import build_v32_configs  # noqa: E402

    return build_v32_configs


def _prog(prefix: str) -> dict:
    if prefix not in PROGRAMMES:
        raise KeyError(f"unknown programme prefix {prefix!r}; one of {sorted(PROGRAMMES)}")
    return PROGRAMMES[prefix]


def s123_stages(prefix: str = "pcv4") -> list[dict]:
    """The plain ladder's S1-S3 verbatim; under a programme with ``warmup`` S1 and S2 carry ent_coef 0.01."""
    stages = copy.deepcopy(_plain()["curriculum"]["stages"][:3])
    assert [s["name"] for s in stages] == ["S1_fixed_fixed", "S2_fixed_random", "S3_random_random"]
    if _prog(prefix)["warmup"]:
        for s in stages[:2]:
            s["ent_coef"] = ENT_COEF_WARMUP
    return stages


def pcv5_s123_config() -> dict:
    """pcv5_s123: the spherical stages S1-S3 alone, trained under the fixed encoding (env v4).

    The plain ladder's S1-S3 verbatim with the S1/S2 entropy warm-up; target S3, stop_on_failure.
    Under the fixed encoding the Munk column observes (c_Munk(z) - 1500) / 60, non-zero constants,
    so these stages cannot be reused from the deviation- or split-encoded ladders, whose
    environmental inputs were zero here.
    """
    cfg = _plain()
    stages = s123_stages("pcv5")
    cfg["curriculum"]["stages"] = stages
    cfg["curriculum"]["target_stage"] = stages[-1]["name"]
    cfg["curriculum"]["stop_on_failure"] = True
    cfg["total_timesteps"] = sum(int(s["timesteps"]) for s in stages)
    cfg["_description"] = ("Paper C programme (31 Oct 2026), pcv5_s123: the plain ladder's S1-S3 (spherical, idealised Munk "
                           "ocean) with the S1/S2 entropy warm-up (ent_coef 0.01, the MARLIN value from S3), trained under "
                           "the fixed profile encoding (env_config_atl3_envobs_v4.json), whose Munk column is a set of "
                           "non-zero constants; the pcv5 chain reuses these three stages per seed.")
    return cfg


def c1_config(prefix: str = "pcv4") -> dict:
    """C1: Range-independent (median-mode) PE at ATL3, 15 Hz, 190 dB, the day's true profile observed.

    The stage is the plain ladder's S5_atl3_day verbatim (the same ocean block, pool, gate and
    eval settings), renamed, with the cap raised to 100M (the S4 cap), because C1 follows the
    spherical stages directly with no S4 in between.
    """
    p = _prog(prefix)
    cfg = _plain()
    stages = cfg["curriculum"]["stages"]
    s1_s3 = s123_stages(prefix)
    s5 = copy.deepcopy(next(s for s in stages if s["name"] == "S5_atl3_day"))
    c1 = dict(s5)
    c1["name"] = "C1_atl3_median_true"
    c1["_description"] = ("C1 (24 Oct 2026): median-mode PE at ATL3 over the training block, 15 Hz, 190 dB; every episode draws "
                          f"a real training-day profile as the truth and observes it (no mismatch), {p['encoding']} encoding.")
    c1["timesteps"] = 100_000_000
    if p.get("zero_handover"):
        c1["zero_untrained_env_inputs"] = True
        c1["_description"] += (" The spherical model is taken over with the first-layer columns of the 88 bathymetry and "
                               "sound-speed slots zeroed (zero_untrained_env_inputs; those slots were zeros in S1-S3).")
    cfg["curriculum"]["stages"] = s1_s3 + [c1]
    cfg["curriculum"]["target_stage"] = c1["name"]
    cfg["curriculum"]["stop_on_failure"] = True
    cfg["total_timesteps"] = sum(int(s["timesteps"]) for s in cfg["curriculum"]["stages"])
    cfg["_description"] = (f"Paper C programme (24 Oct 2026), C1: {p['s123']}'s S1-S3 reused, then median-mode ATL3 with the "
                           f"day's profile observed, {p['encoding']} encoding ({p['env_config']}).")
    return cfg


def _with_tail(tail: dict, description: str, prefix: str = "pcv4") -> dict:
    """c1's four stages (S1-S3 + C1, reused per seed from <prefix>_c1 under the same names), then ``tail``."""
    cfg = c1_config(prefix)
    cfg["curriculum"]["stages"] = copy.deepcopy(cfg["curriculum"]["stages"]) + [tail]
    cfg["curriculum"]["target_stage"] = tail["name"]
    cfg["curriculum"]["stop_on_failure"] = True
    cfg["total_timesteps"] = sum(int(s["timesteps"]) for s in cfg["curriculum"]["stages"])
    cfg["_description"] = description
    return cfg


def c2_stage(prefix: str = "pcv4") -> dict:
    """C2: median-mode PE across the four training sites, the day's true profile observed, 15 Hz, 190 dB.

    Each site block is the site's mismatch ocean at lambda = 1 with its real GEBCO seabed (the
    platform clamp and the seabed observation; the field is solved over the flat median depth),
    the true day observed: the ATL3 block is C1's own. Gate episodes are seeded base + episode,
    so ``site_selection = 'stratified'`` takes site = seed % 4 (25 of the 100 gate episodes per
    site) and ``site_seed_mode = 'independent'`` draws the day from a stream independent of the
    site, so each site's gate episodes span its whole training record.
    """
    p = _prog(prefix)
    v = _v32()
    ocean = v.multisite_ocean(v.TRAIN_SITES, 1.0, False, "true", None, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    return v.stage(
        "C2_multisite_median_true",
        v.cached_pe(ocean, mode="median", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        C2_CAP, 0.6, 100, 5_000_000, eval_freq=1_000_000, n_eval=100, early_stop=True,
        description=("C2 (24 Oct 2026): median-mode PE across the four training sites (ATL3, NE Pacific, Celtic Sea, "
                     "NW Australia), 15 Hz, 190 dB at every site (no per-site levels); every episode draws a site and a "
                     "real training-day profile of that site's record as the truth and observes it (no mismatch), real "
                     f"seabeds for the platform, {p['encoding']} encoding. Gate episodes cycle through the sites (stratified by "
                     "seed) with the day drawn independently of the site; stops at its gate, 40M cap."),
    )


def c2_config(prefix: str = "pcv4") -> dict:
    p = _prog(prefix)
    return _with_tail(
        c2_stage(prefix),
        f"Paper C programme (24 Oct 2026), C2: {prefix}_c1's S1-S3 + C1 reused, then median-mode PE across the four training "
        f"sites with the day's profile observed, 15 Hz and 190 dB everywhere, {p['encoding']} encoding ({p['env_config']}).",
        prefix,
    )


def c2single_config(prefix: str = "pcv4") -> dict:
    """Single-site control for C2: C1's ATL3 stage continued for the steps C2 realised on the same seed.

    The ocean block and every other override are C1's verbatim. The 40M ceiling (C2's cap) is the
    fallback; run_experiments.py budget_match sets the ceiling to <prefix>_c2's realised stage-4 steps.
    """
    p = _prog(prefix)
    c1 = next(s for s in c1_config(prefix)["curriculum"]["stages"] if s["name"] == "C1_atl3_median_true")
    tail = copy.deepcopy(c1)
    tail["name"] = "C2single_atl3_median_true"
    tail["_description"] = ("C2single (24 Oct 2026): C1's ATL3 stage continued (same ocean block, 15 Hz, 190 dB, day's profile "
                            f"observed) for the steps {prefix}_c2's C2 realised on the same seed (budget_match); early_stop false, "
                            "gate recorded. 40M fallback ceiling.")
    tail["timesteps"] = C2_CAP
    tail["early_stop"] = False
    return _with_tail(
        tail,
        f"Paper C programme (24 Oct 2026), C2 single-site control: {prefix}_c1's S1-S3 + C1 reused, then C1's ATL3 stage "
        f"continued for {prefix}_c2's realised C2 budget, {p['encoding']} encoding ({p['env_config']}).",
        prefix,
    )


def c2single_site_config(prefix: str, site: str) -> dict:
    """Single-site control for C2 at one of the other three training sites (31 Oct 2026).

    The C2 stage's ocean restricted to that site: its site block as C2 builds it (median mode, the
    day's true profile observed, the real GEBCO seabed for the platform clamp and the seabed
    observation, 15 Hz, 190 dB), which for ATL3 is C1's own block. C2's cap and gate, early_stop
    false; the 40M ceiling is the fallback, run_experiments.py budget_match sets it to
    <prefix>_c2's realised stage-4 steps. The stage trains from C1's ATL3 checkpoint like C2 does.
    """
    p = _prog(prefix)
    v = _v32()
    label = SITE_LABELS[site]
    ocean = v.site_ocean(site, 1.0, False, "true", None, real_seabed=True)
    tail = v.stage(
        f"C2single_{site}_median_true",
        v.cached_pe(ocean, mode="median", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        C2_CAP, 0.6, 100, 5_000_000, eval_freq=1_000_000, n_eval=100, early_stop=False,
        description=(f"C2single {label} (31 Oct 2026): C2's {label} block alone (median-mode PE, 15 Hz, 190 dB, the real "
                     "seabed for the platform, every episode a real training-day profile of the site's record as the truth, "
                     f"observed without mismatch) from C1's checkpoint for the steps {prefix}_c2's C2 realised on the same "
                     f"seed (budget_match); early_stop false, gate recorded; {p['encoding']} encoding. 40M fallback ceiling."),
    )
    return _with_tail(
        tail,
        f"Paper C programme (31 Oct 2026), C2 single-site control at {label}: {prefix}_c1's S1-S3 + C1 reused, then C2's "
        f"{label} block alone for {prefix}_c2's realised C2 budget, {p['encoding']} encoding ({p['env_config']}).",
        prefix,
    )


def c2dose_config(prefix: str, sites_: list[str], slug: str) -> dict:
    """A "dose" arm for the number of training environments (31 Oct 2026): the C2 stage restricted
    to a pair of sites (median mode, the day's true profile observed, real seabeds, 15 Hz, 190 dB,
    gate episodes stratified by site with the day independent of the site, C2's cap and gate),
    early_stop false, budget-matched to <prefix>_c2's realised stage-4 steps like the single-site
    controls. With the single-site controls and C2 itself, generalisation can be read against 1, 2
    and 4 training sites."""
    p = _prog(prefix)
    v = _v32()
    labels = " + ".join(SITE_LABELS[s] for s in sites_)
    ocean = v.multisite_ocean(sites_, 1.0, False, "true", None, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    tail = v.stage(
        f"C2dose_{slug}_median_true",
        v.cached_pe(ocean, mode="median", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        C2_CAP, 0.6, 100, 5_000_000, eval_freq=1_000_000, n_eval=100, early_stop=False,
        description=(f"C2dose {slug} (31 Oct 2026): C2 restricted to two training sites ({labels}): median-mode PE, 15 Hz, "
                     "190 dB, every episode draws a site and a real training-day profile of that site's record as the truth and "
                     "observes it (no mismatch), real seabeds for the platform; gate episodes alternate between the sites "
                     f"(stratified by seed) with the day drawn independently of the site. Trains for the steps {prefix}_c2's C2 "
                     f"realised on the same seed (budget_match); early_stop false, gate recorded; {p['encoding']} encoding. "
                     "40M fallback ceiling."),
    )
    return _with_tail(
        tail,
        f"Paper C programme (31 Oct 2026), C2 dose arm '{slug}' ({labels}): {prefix}_c1's S1-S3 + C1 reused, then C2 "
        f"restricted to those two sites for {prefix}_c2's realised C2 budget, {p['encoding']} encoding ({p['env_config']}).",
        prefix,
    )


C3_CAP = 10_000_000


def c3_stage(prefix: str = "pcv4") -> dict:
    """C3: full mode (Range-dependent, PE solved every step over the real seabed) across the four
    training sites, the day's true profile observed, 15 Hz, 190 dB. The C2 site blocks with
    range_dependent=True; gate episodes stratified by site with the day independent of the site;
    50 gate episodes (as the ladder's M2 full-mode stage), because a full-mode gate is costly."""
    p = _prog(prefix)
    v = _v32()
    ocean = v.multisite_ocean(v.TRAIN_SITES, 1.0, True, "true", None, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    return v.stage(
        "C3_multisite_full_true",
        v.cached_pe(ocean, mode="full", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        C3_CAP, 0.6, 100, 2_000_000, eval_freq=1_000_000, n_eval=50, early_stop=True,
        description=("C3 (26 Oct 2026): full mode (PE solved every step over the real seabed) across the four training "
                     f"sites, 15 Hz, 190 dB, the day's true profile observed, {p['encoding']} encoding; stops at its gate, 10M cap."),
    )


def c3_config(prefix: str = "pcv4") -> dict:
    p = _prog(prefix)
    cfg = c2_config(prefix)
    cfg["curriculum"]["stages"] = copy.deepcopy(cfg["curriculum"]["stages"]) + [c3_stage(prefix)]
    cfg["curriculum"]["target_stage"] = "C3_multisite_full_true"
    cfg["curriculum"]["stop_on_failure"] = True
    cfg["total_timesteps"] = sum(int(s["timesteps"]) for s in cfg["curriculum"]["stages"])
    cfg["_description"] = (f"Paper C programme (26 Oct 2026), C3: {prefix}_c2's S1-S3, C1 and C2 reused, then full mode across the "
                           f"four training sites with the day's profile observed, 15 Hz and 190 dB, {p['encoding']} encoding.")
    return cfg


C4_CAP = 10_000_000
LAG_MAX_D = 90.0


def _check_sigma_blocks(ocean: dict, observed: str) -> None:
    """Every site block of a forecast-error-observed ocean ("forecast" or "selected") must carry its own
    positive sigma_target.

    ``multisite_ocean`` builds each block with sites.ocean_block, which under those modes reads the site's
    value from experiments/paper_c/output/sigma_target_sites.json; a block left at None would make the env
    fail at construction, so the generator refuses it here.
    """
    for block in ocean["sites"]:
        sm = block["ssp_mismatch"]
        if sm["observed_profile"] != observed:
            raise ValueError(f"site block {sm['profile_cache']} observes {sm['observed_profile']!r}, not {observed!r}")
        if not (isinstance(sm.get("sigma_target"), (int, float)) and sm["sigma_target"] > 0):
            raise ValueError(f"{observed}-observed site block {sm['profile_cache']} has sigma_target {sm.get('sigma_target')!r}; "
                             "sites.ocean_block fills it from experiments/paper_c/output/sigma_target_sites.json")


def _full_ocean(observed: str, lag_days_max: float | None = None) -> dict:
    """The four training sites' full-mode blocks (real GEBCO seabed along the bearing), each built by
    sites.ocean_block with ``observed``; under "forecast" or "selected" every block gets its own sigma_target."""
    v = _v32()
    ocean = v.multisite_ocean(v.TRAIN_SITES, 1.0, True, observed, lag_days_max, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    if observed in SIGMA_OBSERVED:
        _check_sigma_blocks(ocean, observed)
    return ocean


def _ri_ocean(observed: str, lag_days_max: float | None = None) -> dict:
    """The Range-independent counterpart of ``_full_ocean``: the C2 site blocks (real GEBCO seabeds for the
    platform clamp and the seabed observation, the field solved over the flat median depth) with ``observed``
    in place of the true day; gate episodes stratified by site, the day drawn independently of the site."""
    v = _v32()
    ocean = v.multisite_ocean(v.TRAIN_SITES, 1.0, False, observed, lag_days_max, real_seabed=True)
    ocean["site_seed_mode"] = "independent"
    ocean["site_selection"] = "stratified"
    if observed in SIGMA_OBSERVED:
        _check_sigma_blocks(ocean, observed)
    return ocean


#: What the stage descriptions say about the two forecast-error estimates.
_FC_TEXT = ("the forecast estimate: the truth moved towards a random other training day until the column RMS error is "
            "the site's sigma_target (ssp_mismatch.sigma_target per site block, from sigma_target_sites.json)")
_SEL_TEXT = ("the selection-based estimate (thesis chapter 6): an unmodified real pool state drawn from the selection_k "
             "states whose pooled deviation from the truth is matched to the site's sigma_target, pre-filtered at "
             "selection_alpha * sigma_target (ssp_mismatch.sigma_target per site block, from sigma_target_sites.json)")
#: The C4 arms that stop at their gate (the deployment-condition stages); the others train to their matched budget.
GATED_ARMS = ("lag", "sel")


def c4_stage(arm: str, prefix: str = "pcv4") -> dict:
    """C4 arms, all from the same C3 checkpoint, full mode across the four sites, 15 Hz, 190 dB:
    'lag'  an estimate 1-90 d old observed (mismatch), stops at its gate; pcv4's final stage;
    'sel'  the selection-based estimate observed (31 Oct 2026: observed_profile "selected", an unmodified
           real pool state matched to the site's sigma_target, which sites.ocean_block fills per site
           block), stops at its gate; pcv5's final stage;
    'fc'   the scaled-anomaly forecast estimate observed (observed_profile "forecast": the truth moved
           towards a random other training day until the column RMS error is sigma_target), a
           realisation check of 'sel', trained to its matched budget;
    'true' the true day observed on the same truths (the single-factor contrast for robustness);
    'clim' the site's training median observed (blind to the day: under the split encoding the day
           state is zero; under the fixed encoding the median column itself is observed).
    'true', 'clim' and 'fc' are budget-matched to the realised steps of the chain's final arm
    (``PROGRAMMES[prefix]["final_arm"]``: 'lag' for pcv4, 'sel' for pcv5; run_experiments budget_match)."""
    p = _prog(prefix)
    v = _v32()
    observed = ARM_OBSERVED[arm]
    ocean = _full_ocean(observed, LAG_MAX_D if arm == "lag" else None)
    if arm == "sel":
        description = (f"C4sel (31 Oct 2026): full mode across the four training sites from C3, 15 Hz, 190 dB, observed profile "
                       f"'selected' ({_SEL_TEXT}); the curriculum's final stage, stops at its gate; {p['encoding']} encoding.")
    elif arm == "fc":
        description = (f"C4fc (31 Oct 2026): full mode across the four training sites from C3, 15 Hz, 190 dB, observed profile "
                       f"'forecast' ({_FC_TEXT}); a realisation check of C4sel, trained to C4sel's realised budget (budget_match), "
                       f"gate recorded; {p['encoding']} encoding.")
    else:
        description = (f"C4{arm} (26 Oct 2026): full mode across the four training sites from C3, 15 Hz, 190 dB, observed profile "
                       f"'{observed}'" + (" 1-90 d old" if arm == "lag" else "") + f"; {p['encoding']} encoding.")
    return v.stage(
        f"C4{arm}_multisite_full",
        v.cached_pe(ocean, mode="full", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        C4_CAP, 0.6, 100, 2_000_000, eval_freq=1_000_000, n_eval=50, early_stop=(arm in GATED_ARMS),
        description=description,
    )


def c4_config(arm: str, prefix: str = "pcv4") -> dict:
    cfg = c3_config(prefix)
    cfg["curriculum"]["stages"] = copy.deepcopy(cfg["curriculum"]["stages"]) + [c4_stage(arm, prefix)]
    cfg["curriculum"]["target_stage"] = f"C4{arm}_multisite_full"
    cfg["curriculum"]["stop_on_failure"] = True
    cfg["total_timesteps"] = sum(int(s["timesteps"]) for s in cfg["curriculum"]["stages"])
    date = "31 Oct 2026" if arm in ("fc", "sel") else "26 Oct 2026"
    cfg["_description"] = (f"Paper C programme ({date}), C4 arm '{arm}': {prefix}_c3's six stages reused, then full mode "
                           f"with mismatch arm '{arm}'.")
    return cfg


#: The direct run's step cap. The launcher sets PCV4_DIRECT_CAP from the curriculum's measured clock
#: (its cumulative wall-clock hours times the direct run's expected speed), so the two compare at equal
#: time. The pcv5 direct run reads the same variable.
import os as _os
DIRECT_CAP = int(_os.environ.get("PCV4_DIRECT_CAP", 30_000_000))


def _deployment_observed(prefix: str, observed: str | None) -> str:
    """The direct runs' observed profile: the chain's final C4 arm's ('lagged' for pcv4, 'selected' for pcv5)
    unless given; only the deployment conditions 'lagged', 'forecast' and 'selected' are allowed."""
    observed = ARM_OBSERVED[_prog(prefix)["final_arm"]] if observed is None else observed
    if observed not in _DEPLOY_SUFFIX:
        raise ValueError(f"the direct runs observe one of {sorted(_DEPLOY_SUFFIX)}, not {observed!r}")
    return observed


#: Stage-name suffix and description text of the deployment conditions.
_DEPLOY_SUFFIX = {"lagged": "lag90", "forecast": "fc", "selected": "sel"}
_DEPLOY_TEXT = {"lagged": "an estimate 1-90 d old observed", "forecast": f"the forecast estimate observed ({_FC_TEXT})",
                "selected": f"the selection-based estimate observed ({_SEL_TEXT})"}
_DEPLOY_SHORT = {"forecast": "the forecast estimate", "selected": "the selection-based estimate"}


def direct_config(prefix: str = "pcv4", observed: str | None = None) -> dict:
    """The mismatch is the chain's deployment condition (``observed``, default from ``PROGRAMMES[prefix]["final_arm"]``):
    an estimate 1-90 d old for pcv4, the selection-based estimate for pcv5 (31 Oct 2026). The gate is recorded,
    never stops the run; checkpoints every 1M steps so its policy can be scored in the high-fidelity environment at
    the curriculum's cumulative wall-clock times. The JSON carries nothing encoding-specific (the env config is
    chosen in run_experiments.py), so the pcv4 text is unchanged and the pcv5 description names its encoding.
    """
    p = _prog(prefix)
    observed = _deployment_observed(prefix, observed)
    note = "" if prefix == "pcv4" else f" {p['encoding'].capitalize()} profile encoding ({p['env_config']})."
    v = _v32()
    cfg = _plain()
    if observed == "lagged":
        ocean = _full_ocean("lagged", LAG_MAX_D)
        stage_text = "Direct (26 Oct 2026): from scratch, full mode with mismatch across the four training sites; gate recorded; 30M cap."
        cfg_text = "Paper C programme (26 Oct 2026): direct baseline, full mode with mismatch across the four training sites from scratch."
    else:
        ocean = _full_ocean(observed)
        stage_text = (f"Direct (31 Oct 2026): from scratch, full mode across the four training sites with {_DEPLOY_TEXT[observed]}, "
                      "the deployment condition; gate recorded; 30M cap.")
        cfg_text = (f"Paper C programme (31 Oct 2026): direct baseline, full mode with {_DEPLOY_SHORT[observed]} observed across the "
                    "four training sites from scratch.")
    st = v.stage(
        f"D_multisite_full_{_DEPLOY_SUFFIX[observed]}",
        v.cached_pe(ocean, mode="full", freq_hz=FREQ_HZ, source_level_db=SOURCE_LEVEL_DB),
        DIRECT_CAP, 0.6, 100, 2_000_000, eval_freq=1_000_000, n_eval=50, early_stop=False,
        description=stage_text + note,
    )
    cfg["curriculum"]["stages"] = [st]
    cfg["curriculum"]["target_stage"] = st["name"]
    cfg["curriculum"]["stop_on_failure"] = False
    cfg["total_timesteps"] = DIRECT_CAP
    cfg["checkpoint"] = dict(cfg.get("checkpoint", {}), save_freq=1_000_000)
    cfg["_description"] = cfg_text + note
    return cfg


#: The Range-independent direct run's step cap: 100M is about 5-6 h at the measured ~5000 steps/s (31 Oct 2026),
#: so a seed costs about what one full-mode C-stage costs. The launcher may lower it with PCV_DIRECT_RI_CAP.
DIRECT_RI_CAP = int(_os.environ.get("PCV_DIRECT_RI_CAP", 100_000_000))


def direct_ri_config(prefix: str = "pcv4", observed: str | None = None) -> dict:
    """The cheap direct baseline (methodological gap found 31 Oct 2026): PPO from scratch in the
    Range-independent (median-mode) setting across the four training sites, 15 Hz, 190 dB, the chain's
    deployment estimate observed (``observed``, default from ``PROGRAMMES[prefix]["final_arm"]``: 1-90 d old for
    pcv4, the selection-based estimate for pcv5), the programme's profile encoding, the same network and
    hyperparameters. The site blocks are C2's (real GEBCO seabeds for the platform clamp and the seabed
    observation, the field solved over the flat median depth), gate episodes stratified by site with the day
    independent of the site. ``direct_config`` trains only in the hardest setting (full mode with mismatch),
    which cannot say whether the spherical and Range-independent stages are what matters; this run is the
    same task as the curriculum's median-mode stages without them. The gate is recorded (100 episodes, eval
    every 1M) and never stops the run; checkpoints every 5M steps so its policy can be scored at the
    curriculum's cumulative budgets."""
    p = _prog(prefix)
    observed = _deployment_observed(prefix, observed)
    v = _v32()
    cfg = _plain()
    cap_text = f"{DIRECT_RI_CAP / 1_000_000:g}M cap"
    obs_text = _DEPLOY_TEXT[observed]
    st = v.stage(
        f"Dri_multisite_median_{_DEPLOY_SUFFIX[observed]}",
        v.cached_pe(_ri_ocean(observed, LAG_MAX_D if observed == "lagged" else None), mode="median", freq_hz=FREQ_HZ,
                    source_level_db=SOURCE_LEVEL_DB),
        DIRECT_RI_CAP, 0.6, 100, 5_000_000, eval_freq=1_000_000, n_eval=100, early_stop=False,
        description=("Direct RI (31 Oct 2026): from scratch, median-mode PE (Range-independent, flat median depth) across "
                     f"the four training sites (ATL3, NE Pacific, Celtic Sea, NW Australia), 15 Hz, 190 dB, {obs_text}, "
                     "real seabeds for the platform; gate episodes stratified by site with the day "
                     f"independent of the site; gate recorded, never stops the run; {cap_text}. "
                     f"{p['encoding'].capitalize()} profile encoding ({p['env_config']})."),
    )
    cfg["curriculum"]["stages"] = [st]
    cfg["curriculum"]["target_stage"] = st["name"]
    cfg["curriculum"]["stop_on_failure"] = False
    cfg["total_timesteps"] = DIRECT_RI_CAP
    cfg["checkpoint"] = dict(cfg.get("checkpoint", {}), save_freq=5_000_000)
    cfg["_description"] = (f"Paper C programme (31 Oct 2026): direct Range-independent baseline, median-mode PE with {obs_text} "
                           "across the four training sites from scratch (no spherical or single-site "
                           f"stages); {cap_text}. {p['encoding'].capitalize()} profile encoding ({p['env_config']}).")
    return cfg


def _chain(prefix: str) -> dict:
    p = _prog(prefix)
    chain = {
        f"{prefix}_c4lag.json": lambda: c4_config("lag", prefix),
        f"{prefix}_c4true.json": lambda: c4_config("true", prefix),
        f"{prefix}_c4clim.json": lambda: c4_config("clim", prefix),
        f"{prefix}_direct.json": lambda: direct_config(prefix),
        f"{prefix}_direct_ri.json": lambda: direct_ri_config(prefix),
        f"{prefix}_c1.json": lambda: c1_config(prefix),
        f"{prefix}_c2.json": lambda: c2_config(prefix),
        f"{prefix}_c2single.json": lambda: c2single_config(prefix),
        f"{prefix}_c3.json": lambda: c3_config(prefix),
    }
    for arm in p["extra_c4_arms"]:
        chain[f"{prefix}_c4{arm}.json"] = lambda arm=arm: c4_config(arm, prefix)
    if p["c2_controls"]:
        for site, slug in SITE_SLUGS.items():
            chain[f"{prefix}_c2single_{slug}.json"] = lambda site=site: c2single_site_config(prefix, site)
        for slug, pair in DOSE_ARMS.items():
            chain[f"{prefix}_c2dose_{slug}.json"] = lambda slug=slug, pair=pair: c2dose_config(prefix, pair, slug)
    return chain


CONFIGS = {
    **_chain("pcv4"),
    "pcv5_s123.json": pcv5_s123_config,
    **_chain("pcv5"),
}


#: PPO target_kl for the pcv5 configs (2 Nov 2026): unset by default. Set PCV5_TARGET_KL=<float> at build time to stop
#: an update's epoch loop once approx_kl exceeds 1.5x the value (Stable-Baselines3). Two training collapses on the
#: fixed encoding were single destructive updates (S2 seed 44: approx_kl 0.043, clip fraction 0.26; C1 seed 42:
#: approx_kl 0.109, clip fraction 0.20-0.30 for millions of steps); every pcv4 run stayed below 0.006. The reused
#: S1-S3 stages are unaffected (already trained); C1 onward train with the limit when it is set.
PCV5_TARGET_KL = float(os.environ["PCV5_TARGET_KL"]) if os.environ.get("PCV5_TARGET_KL") else None


#: The only stage that may zero the environmental input columns at hand-over: the first real-ocean stage, which takes the
#: spherical model over. Stages derived from C1's dict (C2single copies it) must not inherit the flag: zeroing C1's
#: trained columns at the branch would destroy what C1 learned. Caught by tests/spec/test_input_handover.py, 2 Nov 2026.
ZERO_HANDOVER_STAGE = "C1_atl3_median_true"


def main() -> None:
    for name, fn in CONFIGS.items():
        cfg = fn()
        if name.startswith("pcv5_") and PCV5_TARGET_KL is not None:
            cfg["hyperparams"]["target_kl"] = PCV5_TARGET_KL
        for s in cfg["curriculum"]["stages"]:
            if s["name"] != ZERO_HANDOVER_STAGE:
                s.pop("zero_untrained_env_inputs", None)
        (HERE / name).write_text(json.dumps(cfg, indent=2))
        print("wrote", HERE / name)


if __name__ == "__main__":
    main()
