"""Single values for the running text of Paper C, where it used to print a range (6 Dec 2026).

Each macro is a mean, or one end, of a quantity that another script already reports as a range. Nothing is recomputed:
the values are read from the stored output files and from the macro files of the manuscript. Before a value is written,
the lowest and highest of the same data are checked against the range macro that the manuscript already prints, so a
value cannot come from a different quantity or from a stale file.

Sources: output/paper_sitespec.json, output/paper_clsinputs.json, output/paper_extra_bench.json,
output/paper_budget.json, output/paper_compute.json, output/paper_nodecost.json, and the manuscript files
numbers_pcv4.tex and numbers_paper_s4b4a.tex.
Writes <manuscript>/numbers_paper_single.tex. No other file is changed.
Run: python paper_single_values.py
"""
import json
import re
from pathlib import Path
from statistics import mean

import paths

PC = Path(__file__).resolve().parent
PAPER = paths.PAPER
OUT = PAPER / "numbers_paper_single.tex"

_tex = "\n".join(p.read_text() for p in sorted(PAPER.glob("numbers*.tex")) if p != OUT)


def J(name):
    return json.loads((PC / "output" / f"{name}.json").read_text())


def macro(name):
    """The printed value of an existing macro of the manuscript."""
    hits = re.findall(r"\\newcommand\{\\" + name + r"\}\{(.*?)(?:\\xspace)?\}\s*(?:%.*)?$", _tex, flags=re.M)
    assert len(hits) == 1, (name, hits)
    return hits[0].replace("$-$", "-").replace("$+$", "").strip()


def check_range(values, name, digits=0, scale=1.0):
    """The lowest and highest of `values` must print as the existing range macro `name` ('a to b')."""
    lo, hi = (f"{scale * v:.{digits}f}" for v in (min(values), max(values)))
    assert macro(name) == f"{lo} to {hi}", (name, macro(name), lo, hi)


def check_ends(values, lo_name, hi_name, digits=0):
    assert macro(lo_name) == f"{min(values):.{digits}f}" and macro(hi_name) == f"{max(values):.{digits}f}", \
        (lo_name, macro(lo_name), min(values), hi_name, macro(hi_name), max(values))


M = []


def put(name, value, comment):
    assert not re.search(r"\\newcommand\{\\" + name + r"\}", _tex), f"{name} already exists"
    M.append((name, value, comment))


# step cost on one node: lowest same-node ratio of range-dependent to range-independent step time
nc = J("paper_nodecost")
every = [x for P in nc["same_node_pairs"].values() if P["range"] for x in P["range"]]
check_range(every, "pncPairAllRange")
put("pncPairAllMin", f"{min(every):.0f}", "lowest same-node step-time ratio over all pairs (low end of pncPairAllRange)")

# site-specific suites: hours ratio by stage, classifier loss, Grand Banks search time
ss = J("paper_sitespec")
fam = ss["cost"]["family"]
check_range(fam["foura"]["hours_ratio"], "psxStageFourAHoursRatio", 1)
check_range(fam["fourb"]["hours_ratio"], "psxStageFourBHoursRatio", 1)
put("psxStageFourAHoursRatioMean", f"{mean(fam['foura']['hours_ratio']):.1f}", "Stage 4A suites: training hours over one multi-site policy, mean over the three suites")
put("psxStageFourBHoursRatioMean", f"{mean(fam['fourb']['hours_ratio']):.1f}", "Stage 4B suites: the same")
loss = [-v["difference_points"] for v in ss["classifier"]["sets"].values()]
check_range(loss, "psxClsLossPoints", 1)
put("psxClsLossPointsMean", f"{mean(loss):.1f}", "success lost by routing with the classifier, mean over the nine suite sets (%)")
banks = ss["family"]["three"]["group"]["grand_banks"]["own"]["time_median"]
check_range(banks, "psxStageThreeOwnBanksTime", 0, 100.0)
put("psxStageThreeOwnBanksTimeMean", f"{100 * mean(banks):.0f}", "Grand Banks, Stage 3 site-specific policies: median P_o, mean over the three seeds (%)")

# site classifier: mean over the 20 fits
ci = J("paper_clsinputs")["variants"]
episodes = int(macro("pciEpisodes"))
mis_all = [s["misrouted"] for s in ci["all"]["seeds"].values()]
mis_env = [s["misrouted"] for s in ci["envonly"]["seeds"].values()]
kept = [s["kept_out_pct"] for s in ci["all"]["seeds"].values()]
assert len(mis_all) == len(mis_env) == len(kept) == 20 and macro("pciSeeds") == "twenty", (len(mis_all), macro("pciSeeds"))
check_range(mis_all, "pciAllMisroutedRange")
check_range(mis_env, "pciEnvOnlyMisroutedRange")
check_range(kept, "pciAllKeptOutPctRange", 1)
put("pciAllMisroutedMean", f"{mean(mis_all):.1f}", "benchmark episodes routed to another site, all inputs, mean over the fits")
put("pciEnvOnlyMisroutedMean", f"{mean(mis_env):.1f}", "the same with the seabed depths ahead, sound speed and date alone")
put("pciAllKeptOutPctMean", f"{mean(kept):.1f}", "kept-out accuracy, all inputs, mean over the fits (%)")
put("pciAllBenchAccPctMean", f"{100 * (1 - mean(mis_all) / episodes):.1f}", "benchmark episodes routed to the right site, mean over the fits (%)")

# published search methods: the 20 multi-site policies
xb = J("paper_extra_bench")
faster = xb["deep_policy_faster_episodes"]
assert len(faster) == 20
check_ends(faster, "pxbDeepPolFasterEpMin", "pxbDeepPolFasterEpMax")
put("pxbDeepPolFasterEpMean", f"{mean(faster):.0f}", "deep-water episodes captured sooner than by space-aware infotaxis, mean over the 20 policies")
pols = [k for k in xb["records"] if re.match(r"cur5_s(2|3|4a|4b)_seed\d+_", k)]
assert len(pols) == 20, pols
sq = [xb["records"][k]["scopes"]["shallow"]["failed_episodes_squares"]["entered_by_limit"] for k in pols]
check_ends(sq, "pxbNsPgYsPolSqMin", "pxbNsPgYsPolSqMax")
put("pxbNsPgYsPolSqMean", f"{mean(sq):.0f}", "shallow seas, failed episodes: 3 km squares entered by 120 h, mean over the 20 policies")

# S4-ablation training hours
hrs = [s["hours"][-1] for s in J("paper_compute")["training"]["S4ad"]["seeds"].values()]
check_ends(hrs, "pfourdHoursMin", "pfourdHoursMax")
put("pfourdHoursMean", f"{mean(hrs):.0f}", "S4-ablation: training hours, mean over the five seeds")

# curriculum record: first Stage 3 evaluation, step cost, hours of the four seeds that were not promoted early
bg = J("paper_budget")
first = [s["grid_success"][0] for s in bg["arms"]["S3"]["seeds"].values()]
check_range(first, "pgFirstSthree")
put("pgFirstSthreeMean", f"{mean(first):.0f}", "training success at the first Stage 3 evaluation, mean over the five seeds (%)")
cost = bg["compute"]["step_cost_ratio"]["stage3_over_stage2"]
check_range(list(cost["by_seed"].values()), "pgStepCostCur")
put("pgStepCostCurMean", f"{cost['mean']:.0f}", "Stage 3 over Stage 2 step cost on the cluster, mean over the five seeds")
chain = {k: v["hours_at_first_stage3_evaluation"] for k, v in bg["compute"]["chain_hours"].items()}
early = min(chain, key=chain.get)
others = [k for k in chain if k != early]
assert len(others) == 4 and all(68.5 < chain[k] < 73.5 for k in others), chain   # the text printed 69 to 73 h
put("pgHrsChainFirstOtherMean", f"{mean(chain[k] for k in others):.0f}", f"hours to the first Stage 3 evaluation, mean over the four seeds other than seed {early}")
lo, hi = macro("pgHrsChainFirst").split(" to ")
assert f"{chain[early]:.0f}" == lo and f"{max(chain.values()):.0f}" == hi, (chain, lo, hi)
put("pgHrsChainFirstEarly", f"{chain[early]:.0f}", f"hours to the first Stage 3 evaluation of seed {early}, which was promoted in Stage 2 (low end of pgHrsChainFirst)")
s2h = {k: v["hours"] for k, v in bg["arms"]["S2"]["seeds"].items()}
assert all(61.5 < s2h[k] < 67.5 for k in others), s2h                             # the text printed 62 to 67 h
put("pgHrsStwoOtherMean", f"{mean(s2h[k] for k in others):.0f}", "Stage 2 hours, mean over the same four seeds")

# forecast error in deep water: mean over the three deep sites of the per-site macros of numbers_pcv4.tex
deep = ("Atl", "Nep", "Ind")
flip = [float(macro(f"pcvFlipFc{s}")) for s in deep]
check_range(flip, "pcvFlipFcDeepRange", 1)
put("pcvFlipFcDeepMean", f"{mean(flip):.1f}", "cells whose detection outcome changes under the forecast error, mean over the three deep sites (%)")
six, rnd = [float(macro(f"pcvDplSix{s}")) for s in deep], [float(macro(f"pcvDplRndSix{s}")) for s in deep]
check_range(six, "plsDplSixDeep", 1)
check_range(rnd, "plsDplRndSixDeep", 1)
put("plsDplSixDeepMean", f"{mean(six):.1f}", "cells with a loss change of 6 dB or more, forecast pairs, mean over the three deep sites (%)")
put("plsDplRndSixDeepMean", f"{mean(rnd):.1f}", "the same for random-date pairs (%)")

# Stage 4B against Stage 4A: largest site-group difference in either direction
gd = [abs(float(macro("pfbGroupDiffMin"))), abs(float(macro("pfbGroupDiffMax")))]
put("pfbGroupDiffAbsMax", f"{max(gd):.1f}", "largest site-group difference in capture between Stages 4B and 4A, either sign (%)")

OUT.write_text("% generated by experiments/paper_c/paper_single_values.py; do not edit\n"
               + "\n".join(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}  % {c}" for k, v, c in M) + "\n")
print(OUT.read_text())
