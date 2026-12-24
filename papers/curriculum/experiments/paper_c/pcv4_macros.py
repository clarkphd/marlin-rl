#!/usr/bin/env python3
"""LaTeX macros for the PCv4 programme (Paper C, revision of 31 Oct 2026).

Reads
  experiments/paper_c/output/pcv4_numbers.json                      (written by pcv4_numbers.py)
  <manuscript>/figures/generated/pcv4_mismatch_numbers.json          (written by fig_pcv4_mismatch.py)
  <manuscript>/figures/generated/pcv4_significance_numbers.json      (written by fig_pcv4_significance.py)
  <manuscript>/figures/generated/pcv4_training_numbers.json          (written by fig_pcv4_training.py)
  experiments/paper_c/output/pl_calibration_rd_<site>_15hz_rd_ch6pairs.json  (pl_calibration_rd.py --pairs ch6: each
      truth against the estimate the mismatch stages observe, the corrected chapter-6 construction; 5 Nov 2026, replacing
      the preliminary study's _fcpairs, a real anomaly scaled to sigma_target)
  experiments/paper_c/output/pl_calibration_rd_<site>_15hz_rd.json          (the same for two random training days)
  experiments/paper_c/output/sigma_target_ch6.json                          (sigma_target per site, the chapter's recipe;
      copied from the ch6-ssp worktree; was sigma_target_sites.json)
and writes <manuscript>/numbers_pcv4.tex, a file of flat \\newcommand macros that main.tex \\input{}s.

Every number the revised manuscript quotes from the programme comes through this file, so re-running the script
is enough to refresh the text when the remaining cells (C4clim, the direct checkpoints, further seeds) land.
A value that has not arrived expands to the manuscript's red \\pending{...} marker, which cannot survive to
submission unseen. Standard library only, deterministic apart from the generation stamp in the header comment.

Usage: pcv4_macros.py [--numbers FILE] [--figdir DIR] [--outdir DIR] [--out FILE] [--seed 44] [--quiet]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "output"
NUMBERS = OUTDIR / "pcv4_numbers.json"
PAPER = paths.PAPER
FIGDIR = PAPER / "figures" / "generated"
OUT = PAPER / "numbers_pcv4.tex"
REPORTED_SEED = 44

# ───────────────────────── LaTeX-safe names ─────────────────────────
TAG_NAME = {
    "S1": "Sone", "S2": "Stwo", "S3": "Sthree", "C1": "Cone", "C2": "Ctwo", "C3": "Cthree", "C4lag": "Cfourlag",
    "C4true": "Cfourtrue", "C4clim": "Cfourclim", "C2single": "Ctwosingle",
    "D2M": "DtwoM", "D3M": "DthreeM", "D11M": "DelevenM", "D18M": "DeighteenM", "D28M": "DtwentyeightM",
}
#: Display codes (4 Nov 2026): the manuscript shows the preliminary study's stages as P1 to P7 and its control arms as
#: P5s, P7t and P7c, so that no displayed code collides with the main paper's curriculum (Stages S0 to S4b). The
#: internal tags (the keys, the file names and the macro names) are unchanged.
DISPLAY_CODE = {
    "S1": "P1", "S2": "P2", "S3": "P3", "C1": "P4", "C2": "P5", "C3": "P6", "C4lag": "P7",
    "C2single": "P5s", "C4true": "P7t", "C4clim": "P7c",
}
TAG_TEXT = {  # how the manuscript names each policy
    **DISPLAY_CODE, "D2M": "D (2M)", "D3M": "D (3M)", "D11M": "D (11M)", "D18M": "D (18M)", "D28M": "D (28M)",
}


def display_code(tag: str) -> str:
    """The code the figures and tables show for an internal tag; the Single-Stage checkpoints (D18M etc.) keep theirs."""
    return DISPLAY_CODE.get(tag, tag)
#: Plain-language stage names: prose uses these; tables give "Name (code)" so the codes on figure axes can still be
#: decoded.
STAGE_NAME = {
    "S1": "Spherical-Fixed", "S2": "Spherical Random-Start", "S3": "Spherical Baseline", "C1": "Single-Site Flat",
    "C2": "Multi-Site Flat", "C2single": "Single-Site Control", "C3": "Multi-Site Bathymetric", "C4lag": "Delayed-Estimate",
    "C4true": "True-Profile Control", "C4clim": "Climatological Control",
    "D2M": "Single-Stage (2M)", "D3M": "Single-Stage (3M)", "D11M": "Single-Stage (11M)", "D18M": "Single-Stage (18M)", "D28M": "Single-Stage (28M)",
}


def stage_label(tag: str) -> str:
    """Table stub: the plain-language name with the code in brackets (the direct checkpoints carry their steps instead)."""
    return STAGE_NAME[tag] if tag.startswith("D") else f"{STAGE_NAME[tag]} ({display_code(tag)})"


GROUP_NAME = {"all": "All", "deep": "Deep", "shelf": "Shelf", "shallow": "Shallow", "training": "Training", "heldout": "Heldout"}
SITE_NAME = {
    "atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "celtic_sea": "Cel", "nw_australia": "Nwa",
    "grand_banks": "Grb", "north_sea": "Nsea", "yellow_sea": "Ysea", "persian_gulf": "Pgulf",
}
SITE_TEXT = {
    "atl3": "ATL3", "ne_pacific": "North-east Pacific", "indian_ocean": "Central Indian Ocean", "celtic_sea": "Celtic Sea",
    "nw_australia": "North-west Australia", "grand_banks": "Grand Banks", "north_sea": "Southern North Sea",
    "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf",
}
#: Benchmark-table column heads: the full site name over two lines.
SITE_SHORT = {
    "atl3": ("", "ATL3"), "ne_pacific": ("North-east", "Pacific"), "indian_ocean": ("Central", "Indian Ocean"),
    "celtic_sea": ("Celtic", "Sea"), "nw_australia": ("North-west", "Australia"), "grand_banks": ("Grand", "Banks"),
    "north_sea": ("Southern", "North Sea"), "yellow_sea": ("Yellow", "Sea"), "persian_gulf": ("Persian", "Gulf"),
}


def site_head(slug: str, mark: str) -> str:
    """A benchmark-table column head: the site name on two right-aligned lines, the training/held-out mark on the last."""
    top, bottom = SITE_SHORT[slug]
    return f"\\shortstack[r]{{{top}\\\\{bottom}{mark}}}" if top else f"{bottom}{mark}"


BIN_NAME ={"1-7": "Wk", "8-30": "Mo", "31-90": "Qtr", "91-365": "Yr", "random": "Rnd"}
#: The loss-field calibration (pl_calibration.py): the whole 44 km box is its 70 km radius; the campaign's 190 dB source
#: is the field row at pl_limit = SL - 100 dB (the environment's 90 dB noise and 10 dB threshold).
FCPAIR_RADIUS_M = 70000.0
FCPAIR_SL_DB = 190.0
DPL_QUANTILE = {"50": ("Med", 2), "90": ("Ninety", 1), "99": ("Ninetynine", 1)}  # |dPL| quantile -> (macro word, decimals)
DPL_THRESHOLD = {"3": "Three", "6": "Six", "10": "Ten"}  # |dPL| exceedance threshold in dB -> macro word
#: Regime groups of the range macros; ShelfShallow is all six non-deep sites, unlike pcvFlipOtherRange, which drops the Grand Banks.
FC_GROUPS = {"Deep": "deep", "Shelf": "shelf", "Shallow": "shallow", "ShelfShallow": ("shelf", "shallow")}
TRAINING_RUN_KEY = {"C1": "c1", "C2": "c2", "C2single": "c2single", "C3": "c3", "C4lag": "c4lag", "C4true": "c4true", "C4clim": "c4clim"}

#: Design facts of each stage (what was configured, not what was measured), for the stage table.
STAGE_DESIGN = {
    "S1": ("Spherical, 100\\,Hz", "idealised", "zeros", "fixed source and start"),
    "S2": ("Spherical, 100\\,Hz", "idealised", "zeros", "random start"),
    "S3": ("Spherical, 100\\,Hz", "idealised", "zeros", "random source and start"),
    "C1": ("Range-independent, 15\\,Hz", "ATL3", "day's true profile", "real site, flat seabed"),
    "C2": ("Range-independent, 15\\,Hz", "4 training sites", "day's true profile", "site drawn per episode"),
    "C3": ("Range-dependent, 15\\,Hz", "4 training sites", "day's true profile", "real seabed along the bearing"),
    "C4lag": ("Range-dependent, 15\\,Hz", "4 training sites", "estimate 1--90 d old", "mismatch observed"),
    "C2single": ("Range-independent, 15\\,Hz", "ATL3", "day's true profile", "control: C1 continued at ATL3 for C2's steps"),
    "C4true": ("Range-dependent, 15\\,Hz", "4 training sites", "day's true profile", "control: C3 continued, no mismatch"),
    "C4clim": ("Range-dependent, 15\\,Hz", "4 training sites", "site training median", "control: C3 continued, blind to the day"),
}
#: The paired contrasts the manuscript may quote (same list as pcv4_numbers.py); missing ones expand to \pending.
CONTRASTS = [("C2", "C2single"), ("C4lag", "C4true"), ("C4lag", "C4clim"), ("C4clim", "C4true"), ("C4lag", "C3"), ("C4lag", "D18M"), ("C4lag", "D28M"),
             ("C2", "S3"), ("C1", "S3"), ("C3", "C2"), ("C4lag", "C2"), ("C3", "D11M"), ("C4lag", "S3"), ("C4lag", "C2single")]


# ───────────────────────── formatting ─────────────────────────
def pct(p, dp=0) -> str:
    return f"{100 * p:.{dp}f}"


def signed(x, dp=1) -> str:
    """A signed percentage-point difference with a typographic minus."""
    v = round(100 * x, dp)
    if v == 0:
        v = 0.0
    s = f"{abs(v):.{dp}f}"
    return f"+{s}" if v >= 0 else f"\\ensuremath{{-}}{s}"


def signed_db(x, dp=3) -> str:
    """A signed decibel shift with a typographic minus."""
    v = round(x, dp)
    s = f"{abs(v):.{dp}f}"
    return f"+{s}" if v >= 0 else f"\\ensuremath{{-}}{s}"


def span(values, fmt) -> str:
    """A min-to-max string in the manuscript's form (``6.7 to 10.9``), one value when both ends print the same."""
    lo, hi = fmt(min(values)), fmt(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def pfmt(p) -> str:
    if p is None:
        return "\\pending{p}"
    if p < 1e-4:
        return "$p<10^{-4}$"
    if p < 1e-3:
        return "$p<0.001$"
    if p < 0.1:
        return f"$p={p:.3f}$"
    return f"$p={p:.2f}$"


def msteps(n) -> str:
    v = n / 1e6
    return f"{v:.1f}M" if abs(v - round(v)) > 0.05 else f"{int(round(v))}M"


def pending(what: str) -> str:
    return f"\\pending{{{what}}}"


class Macros:
    def __init__(self):
        self.lines: list[str] = []
        self.names: set[str] = set()

    def add(self, name: str, body: str, comment: str | None = None):
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} is not pure letters")
        if name in self.names:
            raise ValueError(f"duplicate macro {name}")
        self.names.add(name)
        if comment:
            self.lines.append(f"% {comment}")
        self.lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


# ───────────────────────── builders ─────────────────────────
def build(num: dict, mis: dict | None, sig: dict | None, trn: dict | None, fc: dict | None, seed: int, stamp: str) -> Macros:
    m = Macros()
    m.lines.append("% Generated by experiments/paper_c/pcv4_macros.py from pcv4_numbers.json, the pcv4 figure number files and the "
                   "pl_calibration forecast-pair files.")
    m.lines.append(f"% {stamp}. Do not edit by hand: re-run the script when cells land. A red box is a value that has not arrived.")
    design = num["design"]
    sites = [s["slug"] for s in design["sites"]]
    groups = design["groups"]
    tags = design["curriculum"] + list(design["controls"]) + design["direct_checkpoint_tags"]
    m.add("pcvGenerated", stamp)
    m.add("pcvSeed", str(seed))

    # ---- high-fidelity cells and pooled rates
    cells = {(c["tag"], c["site"]): c for c in num["cells"] if c["seed"] == seed}
    pooled = {(p["tag"], p["group"]): p for p in num["pooled"] if p["seed"] == seed}
    for tag in tags:
        T = TAG_NAME[tag]
        for site in sites:
            S = SITE_NAME[site]
            c = cells.get((tag, site))
            if c is None:
                p_ = pending(f"{TAG_TEXT[tag]} {SITE_TEXT[site]}")
                m.add(f"pcvHF{T}{S}", p_)
                m.add(f"pcvHFlo{T}{S}", p_)
                m.add(f"pcvHFhi{T}{S}", p_)
                m.add(f"pcvHFci{T}{S}", p_)
            else:
                m.add(f"pcvHF{T}{S}", pct(c["p"]))
                m.add(f"pcvHFlo{T}{S}", pct(c["wilson_lo"]))
                m.add(f"pcvHFhi{T}{S}", pct(c["wilson_hi"]))
                m.add(f"pcvHFci{T}{S}", f"{pct(c['wilson_lo'])} to {pct(c['wilson_hi'])}")
        for group in groups:
            G = GROUP_NAME[group]
            p = pooled.get((tag, group))
            if p is None or not p.get("complete", False):
                p_ = pending(f"{TAG_TEXT[tag]} {group}")
                for k in ("", "lo", "hi", "ci", "n"):
                    m.add(f"pcvHF{k}{T}{G}", p_)
            else:
                m.add(f"pcvHF{T}{G}", pct(p["p"], 1))
                m.add(f"pcvHFlo{T}{G}", pct(p["wilson_lo"], 1))
                m.add(f"pcvHFhi{T}{G}", pct(p["wilson_hi"], 1))
                m.add(f"pcvHFci{T}{G}", f"{pct(p['wilson_lo'], 1)} to {pct(p['wilson_hi'], 1)}")
                m.add(f"pcvHFn{T}{G}", str(p["n"]))

    # ---- paired contrasts
    contrasts = {(c["a"], c["b"], c["group"]): c for c in num["contrasts"] if c["seed"] == seed}
    for a, b in CONTRASTS:
        for group in groups:
            A, B, G = TAG_NAME[a], TAG_NAME[b], GROUP_NAME[group]
            c = contrasts.get((a, b, group))
            if c is None or not c.get("complete", False):
                p_ = pending(f"{TAG_TEXT[a]} vs {TAG_TEXT[b]}, {group}")
                for k in ("Diff", "DiffLo", "DiffHi", "P", "Contrast", "ContrastN"):
                    m.add(f"pcv{k}{A}{B}{G}", p_)
            else:
                m.add(f"pcvDiff{A}{B}{G}", signed(c["diff"]))
                m.add(f"pcvDiffLo{A}{B}{G}", signed(c["diff_lo"]))
                m.add(f"pcvDiffHi{A}{B}{G}", signed(c["diff_hi"]))
                m.add(f"pcvP{A}{B}{G}", pfmt(c["mcnemar_p"]))
                m.add(f"pcvContrast{A}{B}{G}",
                      f"{signed(c['diff'])} points ({signed(c['diff_lo'])} to {signed(c['diff_hi'])}, {pfmt(c['mcnemar_p'])})")
                m.add(f"pcvContrastN{A}{B}{G}", str(c["n"]))

    # ---- stages of the reported seed
    stages = {s["tag"]: s for s in num["stages"] if s["seed"] == seed}
    runs = (trn or {}).get("runs", {})
    for tag in design["curriculum"] + list(design["controls"]):
        T = TAG_NAME[tag]
        s = stages.get(tag)
        if s is None:
            p_ = pending(f"{TAG_TEXT[tag]} stage")
            for k in ("Steps", "Hours", "Clock", "ClockPrecise", "Cap", "GateFinal", "GateBest", "GateN", "GatePass", "Rate", "GlobalSteps"):
                m.add(f"pcv{k}{T}", p_)
            continue
        m.add(f"pcvSteps{T}", msteps(s["timesteps_used"]))
        m.add(f"pcvGlobalSteps{T}", msteps(s["final_global_timesteps"]))
        m.add(f"pcvHours{T}", f"{s['hours']:.1f}")
        m.add(f"pcvClock{T}", f"{s['clock_end_h']:.1f}")
        m.add(f"pcvClockPrecise{T}", f"{s['clock_end_h_precise']:.1f}")
        m.add(f"pcvCap{T}", msteps(s["cap_timesteps"]))
        m.add(f"pcvGateFinal{T}", pct(s["gate_final_success"]))
        m.add(f"pcvGateBest{T}", pct(s["gate_best_success"]))
        run = runs.get(TRAINING_RUN_KEY.get(tag, ""), {})
        n_gate = run.get("n_eval", s.get("gate_n_episodes"))  # the figure's per-stage n is the measured one
        m.add(f"pcvGateN{T}", str(n_gate))
        if s["promoted"] and s.get("gate_passed_at_stage_step"):
            m.add(f"pcvGatePass{T}", f"passed at {msteps(s['gate_passed_at_stage_step'])}")
        elif s["promoted"]:
            m.add(f"pcvGatePass{T}", "passed")
        else:
            m.add(f"pcvGatePass{T}", "not passed")
        rate = s["timesteps_used"] / (s["hours"] * 3600) if s["hours"] else float("nan")
        m.add(f"pcvRate{T}", f"{rate:,.0f}".replace(",", "\\,"))
    s123 = [stages.get(t) for t in ("S1", "S2", "S3")]
    if all(s123):
        m.add("pcvStepsSpherical", msteps(sum(s["timesteps_used"] for s in s123)))
        m.add("pcvHoursSpherical", f"{sum(s['hours'] for s in s123):.1f}")
    else:
        m.add("pcvStepsSpherical", pending("S1-S3 steps"))
        m.add("pcvHoursSpherical", pending("S1-S3 hours"))
    m.add("pcvSphericalNominalHours", f"{design['spherical_nominal_h']:.1f}")
    m.add("pcvSphericalIdleRate", f"{design['spherical_idle_rate_steps_per_s']:,.0f}".replace(",", "\\,"))
    m.add("pcvGateThreshold", pct(design["gate"]["lcb95_threshold"]))
    m.add("pcvGateNdesign", str(design["gate"]["n_episodes"]))
    cur = [stages.get(t) for t in design["curriculum"]]
    if all(cur):
        m.add("pcvClockEnd", f"{cur[-1]['clock_end_h']:.1f}")
        m.add("pcvClockEndPrecise", f"{cur[-1]['clock_end_h_precise']:.1f}")
        m.add("pcvStepsCurriculum", msteps(cur[-1]["final_global_timesteps"]))
        rd = [s for s in cur if s["tag"] in ("C3", "C4lag")]
        m.add("pcvHoursRangeDependent", f"{sum(s['hours'] for s in rd):.1f}")
        ri = [s for s in cur if s["tag"] in ("C1", "C2")]
        m.add("pcvHoursRangeIndependent", f"{sum(s['hours'] for s in ri):.1f}")
    else:
        for k in ("pcvClockEnd", "pcvClockEndPrecise", "pcvStepsCurriculum", "pcvHoursRangeDependent", "pcvHoursRangeIndependent"):
            m.add(k, pending("curriculum clock"))

    # ---- the direct baseline
    d = num["direct"].get(str(seed), {})
    if d.get("available"):
        m.add("pcvDirectSteps", msteps(d["timesteps_used"]))
        m.add("pcvDirectCap", msteps(d["cap_timesteps"]))
        m.add("pcvDirectHours", f"{d['elapsed_h']:.1f}")
        m.add("pcvDirectRate", f"{d['rate_steps_per_s']:.0f}")
        m.add("pcvDirectGateFinal", pct(d["gate_final_success"]))
        m.add("pcvDirectGateBest", pct(d["gate_best_success"]))
        m.add("pcvDirectGateMin", pct(d["gate_min_success"]))
        m.add("pcvDirectGateMax", pct(d["gate_max_success"]))
        m.add("pcvDirectGateN", str(d["gate_n_episodes"]))
        for ck in d["checkpoints"]:
            T = TAG_NAME[ck["tag"]]
            m.add(f"pcvDirectClock{T}", f"{ck['clock_h_design']:.1f}")
            m.add(f"pcvDirectClockLogged{T}", f"{ck['wall_time_logged_h']:.1f}")
            m.add(f"pcvDirectSteps{T}", msteps(ck["steps"]))
            m.add(f"pcvDirectGateAt{T}", pct(ck["gate_success_at_step"]) if ck.get("gate_success_at_step") is not None else pending("gate"))
        for mt in d.get("clock_matches", []):
            T = TAG_NAME[mt["curriculum_tag"]]
            m.add(f"pcvClockMatchTag{T}", TAG_TEXT[mt["direct_tag"]])
            m.add(f"pcvClockMatchSteps{T}", msteps(mt["direct_steps"]))
            m.add(f"pcvClockMatchDirectH{T}", f"{mt['direct_clock_h']:.1f}")
            m.add(f"pcvClockMatchCurrH{T}", f"{mt['curriculum_clock_h']:.1f}")
    else:
        for k in ("Steps", "Cap", "Hours", "Rate", "GateFinal", "GateBest", "GateMin", "GateMax", "GateN"):
            m.add(f"pcvDirect{k}", pending("direct run"))
        for tag in design["direct_checkpoint_tags"]:
            T = TAG_NAME[tag]
            for k in ("Clock", "ClockLogged", "Steps", "GateAt"):
                m.add(f"pcvDirect{k}{T}", pending("direct checkpoint"))
        for ct in design["clock"]["equal_clock_pairs"]:
            T = TAG_NAME[ct]
            for k in ("Tag", "Steps", "DirectH", "CurrH"):
                m.add(f"pcvClockMatch{k}{T}", pending("equal clock"))

    # ---- status of the replication
    status = num["status"]
    scored = [s for s, st in status.items() if st["hf_complete"]]
    m.add("pcvSeedsScored", ", ".join(scored) if scored else pending("no seed scored"))
    m.add("pcvNseedsScored", {1: "one", 2: "two", 3: "three"}.get(len(scored), str(len(scored))))
    parts = []
    for s in sorted(status, key=int):
        if int(s) == seed:
            continue
        st = status[s]
        found = st["stages_found"]
        prog = st["stages_in_progress"]
        if not found and not prog:
            parts.append(f"seed {s} has not started")
            continue
        shown = [display_code(t) for t in found]
        txt = f"seed {s} has completed " + (f"{shown[0]} to {shown[-1]}" if len(shown) > 2 else " and ".join(shown))
        if prog:
            txt += f" and is training {', '.join(display_code(t) for t in prog)}"
        parts.append(txt)
    m.add("pcvReplicationStatus", "; ".join(parts) if parts else pending("replication status"))
    partial = status.get(str(seed), {}).get("hf_partial", {})
    absent = status.get(str(seed), {}).get("hf_absent", [])
    owed = []
    for tag, pp in partial.items():
        owed.append(f"{TAG_TEXT[tag]} at {len(pp['missing'])} of nine sites")
    if absent:
        owed.append("the direct checkpoints " + ", ".join(TAG_TEXT[t] for t in absent))
    m.add("pcvOwedCells", "; ".join(owed) if owed else "none")

    # ---- figure-derived numbers: the mismatch model
    if mis:
        if fc is None:  # otherwise pcvSigTargetAtl comes from sigma_target_sites.json below, with the other eight sites
            m.add("pcvSigTargetAtl", f"{mis['sigma_target_atl3_m_s']:.2f}")
        for slug, site in mis["sites"].items():
            S = SITE_NAME[slug]
            for b, B in BIN_NAME.items():
                m.add(f"pcvMis{S}{B}", f"{site['by_age'][b]['pooled_std']:.2f}")
            m.add(f"pcvMis{S}Clim", f"{site['training_median_as_estimate']['pooled_std']:.2f}")
            m.add(f"pcvMisWet{S}", f"{site['wet_max_m']:.0f}")
            m.add(f"pcvMisLevels{S}", str(site["n_wet_levels"]))
    # ---- figure-derived numbers: acoustic significance
    if sig:
        for slug, site in sig.items():
            S = SITE_NAME[slug]
            m.add(f"pcvFlip{S}", pct(site["f15"]["flip_190"], 1))
            m.add(f"pcvDet{S}", pct(site["f15"]["det_190"]))
            m.add(f"pcvFlipThirty{S}", pct(site["f30"]["flip_190"], 1))
            m.add(f"pcvFlipBest{S}", pct(site["f15"]["best_flip"], 1))
            m.add(f"pcvFlipBestSL{S}", f"{site['f15']['best_sl']:.0f}")
        deep = [sig[s]["f15"]["flip_190"] for s in sig if sig[s]["regime"] == "deep"]
        m.add("pcvFlipDeepRange", f"{pct(min(deep), 1)} to {pct(max(deep), 1)}")
        other = [sig[s]["f15"]["flip_190"] for s in sig if sig[s]["regime"] != "deep" and s != "grand_banks"]
        m.add("pcvFlipOtherRange", f"{pct(min(other), 1)} to {pct(max(other), 1)}")
    # ---- figure-derived numbers: gate curves
    if trn:
        r = runs.get("c2single", {})
        if r.get("gate_step"):
            m.add("pcvCtwosingleGateReach", msteps(r["gate_step"]))
    # ---- the loss field under the forecast error
    if fc:
        regime = {s["slug"]: s["regime"] for s in design["sites"]}
        stats = {}
        for site in sites:
            S = SITE_NAME[site]
            fcast = fc[site]["fc"]["forecast"]
            if not fcast.get("construction", "").startswith(("corrected chapter-6", "field estimate")):
                raise ValueError(f"{site}: the pairs file is not the corrected chapter-6 estimate")
            sig_t = fc["sigma"][site]["sigma_target_m_s"]  # the chapter's recipe (sigma_target_ch6.json)
            a, r = fcpair_stats(fc[site]["fc"]), fcpair_stats(fc[site]["rnd"])
            stats[site] = {"sigma_target": sig_t, "realised": fcast["realised_std_m_s"], "fc": a, "rnd": r}
            m.add(f"pcvSigTarget{S}", f"{sig_t:.2f}")
            m.add(f"pcvFcRealised{S}", f"{fcast['realised_std_m_s']:.2f}")  # the realised estimate error over the column, m/s
            for q, (Q, dp) in DPL_QUANTILE.items():
                m.add(f"pcvDpl{Q}{S}", f"{a['q'][q]:.{dp}f}")
                m.add(f"pcvDplRnd{Q}{S}", f"{r['q'][q]:.{dp}f}")
            for t, T in DPL_THRESHOLD.items():
                m.add(f"pcvDpl{T}{S}", pct(a["exc"][t], 1))
                m.add(f"pcvDplRnd{T}{S}", pct(r["exc"][t], 1))
            m.add(f"pcvKS{S}", f"{a['ks']:.4f}")
            m.add(f"pcvKSRnd{S}", f"{r['ks']:.4f}")
            m.add(f"pcvPLShift{S}", signed_db(a["shift50"]))
            m.add(f"pcvFlipFc{S}", pct(a["flip"], 1))
        for G, regimes in FC_GROUPS.items():
            members = [s for s in sites if regime[s] in ((regimes,) if isinstance(regimes, str) else regimes)]
            vals = [stats[s] for s in members]
            m.add(f"pcvSigTarget{G}Range", span([v["sigma_target"] for v in vals], lambda x: f"{x:.2f}"))
            m.add(f"pcvFcRealised{G}Range", span([v["realised"] for v in vals], lambda x: f"{x:.2f}"))
            m.add(f"pcvFcRealisedRatio{G}Range", span([v["realised"] / v["sigma_target"] for v in vals], lambda x: f"{x:.2f}"))
            for q in ("50", "90"):
                Q, dp = DPL_QUANTILE[q]
                m.add(f"pcvDpl{Q}{G}Range", span([v["fc"]["q"][q] for v in vals], lambda x, dp=dp: f"{x:.{dp}f}"))
                m.add(f"pcvDplRnd{Q}{G}Range", span([v["rnd"]["q"][q] for v in vals], lambda x, dp=dp: f"{x:.{dp}f}"))
            for t in ("6", "10"):
                T = DPL_THRESHOLD[t]
                m.add(f"pcvDpl{T}{G}Range", span([v["fc"]["exc"][t] for v in vals], lambda x: pct(x, 1)))
                m.add(f"pcvDplRnd{T}{G}Range", span([v["rnd"]["exc"][t] for v in vals], lambda x: pct(x, 1)))
            m.add(f"pcvFlipFc{G}Range", span([v["fc"]["flip"] for v in vals], lambda x: pct(x, 1)))
        m.add("pcvKSRange", span([v["fc"]["ks"] for v in stats.values()], lambda x: f"{x:.4f}"))
        m.add("pcvKSRndRange", span([v["rnd"]["ks"] for v in stats.values()], lambda x: f"{x:.4f}"))
        m.add("pcvPLShiftMax", f"{max(abs(v['fc']['shift50']) for v in stats.values()):.3f}")

    # ---- tables
    m.add("pcvStageTable", stage_table(num, stages, d, design, runs), "The programme as run: one row per stage of the reported seed.")
    m.add("pcvYardstickTable", yardstick_table(num, cells, pooled, design, sites), "High-fidelity success of every policy at the nine sites.")
    return m


def stage_table(num, stages, direct, design, runs) -> str:
    rows = []
    for tag in design["curriculum"] + list(design["controls"]):
        s = stages.get(tag)
        setting, where, observed, change = STAGE_DESIGN[tag]
        name = stage_label(tag) if tag in design["curriculum"] else f"\\emph{{{stage_label(tag)}}}"
        if s is None:
            rows.append(f"{name} & {setting} & {where} & {observed} & \\multicolumn{{6}}{{l}}{{{pending('stage not run')}}} \\\\")
            continue
        run = runs.get(TRAINING_RUN_KEY.get(tag, ""), {})
        n_gate = run.get("n_eval", s.get("gate_n_episodes"))
        if tag in ("S1", "S2", "S3"):
            n_gate = "--"  # gated under the earlier protocol's rule, not the programme's; pcv4_numbers.json carries the design constant only
            gate = "reused\\textsuperscript{a}"
        elif s["promoted"] and s.get("gate_passed_at_stage_step"):
            gate = f"passed, {msteps(s['gate_passed_at_stage_step'])}"
        elif s["promoted"]:
            gate = "passed"
        else:
            gate = "not passed"
        best = "" if s["gate_best_success"] == s["gate_final_success"] else f" (best {pct(s['gate_best_success'])})"
        clock = f"{s['clock_end_h']:.1f}"
        rows.append(f"{name} & {setting} & {where} & {observed} & {n_gate} & {msteps(s['cap_timesteps'])} & {msteps(s['timesteps_used'])} & "
                    f"{pct(s['gate_final_success'])}{best}, {gate} & {s['hours']:.1f} & {clock} \\\\")
    if direct.get("available"):
        rows.append("\\midrule")
        rows.append(f"Single-Stage Baseline & Range-dependent, 15\\,Hz & 4 training sites & estimate 1--90 d old & {direct['gate_n_episodes']} & "
                    f"{msteps(direct['cap_timesteps'])} & {msteps(direct['timesteps_used'])} & {pct(direct['gate_final_success'])} "
                    f"(best {pct(direct['gate_best_success'])}), not passed & {direct['elapsed_h']:.1f} & {direct['elapsed_h']:.1f} \\\\")
    body = "\n".join(rows)
    return (
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{The programme as run, seed " + str(REPORTED_SEED) + ". Every stage is warm-started from the one above it; the control arms "
        "(italic) branch from the stage named in Section~\\ref{sec:programme}. The gate is the Wilson 95\\,\\% lower bound of the stage's own "
        "success rate reaching " + pct(design["gate"]["lcb95_threshold"]) + "\\,\\% (70\\,\\% in the spherical stages) on $n$ episodes in the stage's own environment; "
        "``not passed'' means the stage ran to its step cap and its final checkpoint was carried forward regardless. Hours are the logged "
        "wall-clock time of the stage on the study machine; the clock is the cumulative time at the end of the stage. "
        "\\textsuperscript{a}" + display_code("S1") + " to " + display_code("S3") + " were trained in a preliminary run on seed " + str(REPORTED_SEED) + " with identical spherical-stage settings and are reused because the "
        "idealised stages observe exact zeros under both encodings; their logged times are contaminated by machine sharing and are replaced "
        "by a nominal " + f"{design['spherical_nominal_h']:.1f}" + "~h (their steps at the idle spherical rate of "
        + f"{design['spherical_idle_rate_steps_per_s']:,.0f}".replace(",", "\\,") + " steps/s, plus gates).}\n"
        "\\label{tab:programme}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{lllllrrlrr}\n\\toprule\n"
        "\\textbf{Stage} & \\textbf{Setting} & \\textbf{Sites} & \\textbf{Profile observed} & $n$ & \\textbf{Cap} & \\textbf{Steps} & "
        "\\textbf{Gate (\\%)} & \\textbf{Hours} & \\textbf{Clock (h)} \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}"
    )


def yardstick_table(num, cells, pooled, design, sites) -> str:
    def cell(tag, site):
        c = cells.get((tag, site))
        return pct(c["p"]) if c else "\\pending{?}"

    def pool(tag, group):
        p = pooled.get((tag, group))
        return pct(p["p"]) if p and p.get("complete") else "\\pending{?}"

    def steps(tag):
        p = pooled.get((tag, "all"))
        v = p.get("mean_steps_success") if p and p.get("complete") else None
        return f"{v:.0f}" if v is not None and v == v else "\\pending{?}"

    rows = []
    # the direct baseline at the equal-clock checkpoint and at its end; the other checkpoints are in Fig. pcv4_clock
    direct_rows = [t for t in design["direct_checkpoint_tags"] if t in ("D18M", "D28M")]
    order = design["curriculum"] + list(design["controls"]) + direct_rows
    for i, tag in enumerate(order):
        if tag == list(design["controls"])[0] or (direct_rows and tag == direct_rows[0]):
            rows.append("\\midrule")
        name = stage_label(tag) if tag in design["curriculum"] else f"\\emph{{{stage_label(tag)}}}"
        vals = " & ".join(cell(tag, s) for s in sites)
        pools = " & ".join(pool(tag, g) for g in ("all", "deep", "shelf", "shallow"))
        rows.append(f"{name} & {vals} & {pools} & {steps(tag)} \\\\")
    # classical search patterns on the same episodes (baseline_numbers.py), if scored at all nine sites
    bpath = OUTDIR / "baselines_numbers.json"
    if bpath.exists():
        bn = json.loads(bpath.read_text())
        brows = [(bid, rec) for bid, rec in bn["baselines"].items() if rec.get("complete")]
        if brows:
            rows.append("\\midrule")
            for bid, rec in brows:
                vals = " & ".join(pct(rec["per_site"][s]["p"]) for s in sites)
                pools = " & ".join(pct(rec["groups"][g]["p"]) for g in ("all", "deep", "shelf", "shallow"))
                st = rec["groups"]["all"]["mean_steps_success"]
                short = {"lawnmower": "Lawnmower", "spiral": "Spiral", "expanding_square": "Expanding square", "crw": "Random walk",
                         "random": "Random headings", "lawnmower_gradient": "Lawnmower+gradient"}.get(bid, rec["name"])
                rows.append(f"\\textsc{{{short}}} & {vals} & {pools} & {st:.0f} \\\\")
    heads = " & ".join(site_head(s, "$^{\\mathrm{T}}$" if any(x["slug"] == s and x["trained_on"] for x in design["sites"]) else "$^{\\mathrm{H}}$") for s in sites)
    return (
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Success (\\%) of every policy of seed " + str(REPORTED_SEED) + " on the held-out benchmark: the Range-dependent "
        "setting over the real seabed, 15~Hz, 190~dB, an estimate of the day's profile 1 to 90 days old observed, each site's 2025 held-out "
        "block, 100 episodes per site with identical episode seeds for every policy. Columns are grouped deep, shelf, shallow; T marks a training "
        "site and H a held-out one. The columns for all nine sites and for each regime are over 900 and 300 episodes. A single cell has a Wilson 95\\,\\% interval "
        "of about $\\pm$10 points and a rate over all nine sites of about $\\pm$3 points (the supplementary material, S10, gives every interval). Control arms are "
        "in italics beneath the curriculum; the Single-Stage Baseline is read at the curriculum's wall clock (18M) and at its own end (28M). Steps is the mean number of steps to capture over the captured episodes of all nine sites (865 is the battery "
        "limit). Classical search patterns (small capitals) need no training and were scored on the same episodes "
        "(Section~\\ref{sec:baselines}).}\n"
        "\\label{tab:yardstick}\n\\scriptsize\n\\setlength{\\tabcolsep}{1.9pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "r" * len(sites) + "rrrrr}\n\\toprule\n"
        "\\textbf{Policy} & " + heads + " & \\textbf{All} & \\textbf{Deep} & \\textbf{Shelf} & \\textbf{Shallow} & \\textbf{Steps} \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}"
    )


def fcpair_stats(doc: dict) -> dict:
    """The whole-box water-column statistics of one pl_calibration file: the |dPL| quantiles and exceedance fractions, the
    KS distance between the truth and estimate loss distributions, the shift of the median loss, and the detection flip
    at the campaign's source level."""
    dpl = next(b for b in doc["dpl_distribution"]["by_radius"] if b["radius_m"] == FCPAIR_RADIUS_M)["field"]
    cdf = next(b for b in doc["pl_cdf"]["by_radius"] if b["radius_m"] == FCPAIR_RADIUS_M)
    row = next(r for r in doc["field"] if r["radius_m"] == FCPAIR_RADIUS_M and r["pl_limit_db"] == FCPAIR_SL_DB - 100.0)
    return {"q": dpl["quantiles_db"], "exc": dpl["exceedance"], "ks": cdf["ks_distance"],
            "shift50": cdf["pl_quantile_shift_db"]["50"], "flip": row["flip_fraction"]}


def load_forecast_pairs(outdir: Path, sites: list[str]) -> dict | None:
    """The loss-field calibration under the forecast error: per site the corrected chapter-6 pairs (ch6pairs; 5 Nov
    2026, replacing the preliminary study's scaled-anomaly fcpairs) and the random-day file, plus the chapter's
    sigma_target_ch6.json. None, with a note, when any of them is missing, so the block's macros are omitted."""
    paths = {"sigma": outdir / "sigma_target_ch6.json"}
    for s in sites:
        paths[(s, "fc")] = outdir / f"pl_calibration_rd_{s}_15hz_rd_ch6pairs.json"
        paths[(s, "rnd")] = outdir / f"pl_calibration_rd_{s}_15hz_rd.json"
    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        print(f"note: {len(missing)} loss-field calibration file(s) not found (first: {missing[0]}); their macros are omitted", file=sys.stderr)
        return None
    out = {"sigma": load(paths["sigma"], required=True)}
    for s in sites:
        out[s] = {"fc": load(paths[(s, "fc")], required=True), "rnd": load(paths[(s, "rnd")], required=True)}
    return out


def load(path: Path, required: bool) -> dict | None:
    if not path.exists():
        if required:
            sys.exit(f"missing {path}")
        print(f"note: {path} not found; its macros are omitted", file=sys.stderr)
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--numbers", type=Path, default=NUMBERS)
    ap.add_argument("--figdir", type=Path, default=FIGDIR)
    ap.add_argument("--outdir", type=Path, default=OUTDIR, help="experiments/paper_c/output, for the pl_calibration files")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=REPORTED_SEED)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    num = load(a.numbers, required=True)
    mis = load(a.figdir / "pcv4_mismatch_numbers.json", required=False)
    sig = load(a.figdir / "pcv4_significance_numbers.json", required=False)
    trn = load(a.figdir / "pcv4_training_numbers.json", required=False)
    fc = load_forecast_pairs(a.outdir, [s["slug"] for s in num["design"]["sites"]])
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    macros = build(num, mis, sig, trn, fc, a.seed, stamp)
    a.out.write_text(macros.text())
    n_pending = sum(1 for line in macros.lines if "\\pending{" in line)
    if not a.quiet:
        print(f"wrote {a.out}: {len(macros.names)} macros, {n_pending} pending")
        for line in macros.lines:
            if "\\pending{" in line and "Table" not in line:
                name = line.split("{")[1].split("}")[0]
                print("  pending:", name)


if __name__ == "__main__":
    main()
