#!/usr/bin/env python3
"""Was success still rising at the step cap?

For every main arm and seed, the evaluation history of the stage (100 episodes per evaluation) is cut into fifths of
the step cap. The script reports the mean success in each fifth, the change from the fourth fifth to the last fifth
(mean over seeds, 95 % t interval over seeds) and, for Stage 4b, the change from the last fifth before 200 M steps to
the steps after 200 M. Reads the record (paths.LIVE_RECORD); writes output/cur5_cap_analysis.json.
"""
import paths  # noqa: E402  (every location; see paths.py)
import csv, glob, json, math, statistics as S
from pathlib import Path
T7 = paths.LIVE_RECORD
OUT = Path(__file__).resolve().parent / "output" / "cur5_cap_analysis.json"
# arm: (experiment, stage directory pattern, step cap)
ARMS = {"S0": ("cur5_s0s1", "stage_0_*", 200e6), "S1": ("cur5_s0s1", "stage_1_*", 200e6), "S1d": ("cur5_s1d", "stage_0_*", 200e6),
        "S2": ("cur5_s2", "stage_2_*", 250e6), "S2d": ("cur5_s2d", "stage_0_*", 250e6),
        "S3": ("cur5_s3", "stage_3_*", 30e6), "S3 from S2d": ("cur5_s3f2d", "stage_1_*", 30e6), "S3d": ("cur5_s3d", "stage_0_*", 30e6),
        "S4a": ("cur5_s4a", "stage_4_*", 30e6), "S4b": ("cur5_s4b", "stage_3_*", 200e6)}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def history(exp, pat, seed):
    best = []
    for f in glob.glob(str(T7 / "*" / "results_cur5" / exp / f"seed_{seed}" / pat / "eval_history.csv")):
        rows = [(int(r["stage_step"]), 100 * float(r["success_rate"])) for r in csv.DictReader(open(f))]
        if len(rows) > len(best):
            best = rows
    return best


def ci(xs):
    if len(xs) < 2:
        return None
    return T975[len(xs) - 1] * S.stdev(xs) / math.sqrt(len(xs))


out = {}
for arm, (exp, pat, cap) in ARMS.items():
    seeds = {}
    for s in range(42, 47):
        h = history(exp, pat, s)
        if h:
            seeds[s] = h
    fifths = {s: [[v for t, v in h if cap * i / 5 < t <= cap * (i + 1) / 5] for i in range(5)] for s, h in seeds.items()}
    means = {s: [round(S.mean(w), 1) if w else None for w in f] for s, f in fifths.items()}
    full = [s for s, m in means.items() if m[3] is not None and m[4] is not None and max(t for t, _ in seeds[s]) >= 0.98 * cap]
    d = [means[s][4] - means[s][3] for s in full]
    rec = {"cap_M": cap / 1e6, "last_step_M": {s: round(max(t for t, _ in h) / 1e6, 1) for s, h in seeds.items()},
           "n_evals": {s: len(h) for s, h in seeds.items()}, "fifth_means": means, "seeds_at_cap": full,
           "last_fifth_minus_fourth": {"mean": round(S.mean(d), 1), "ci95": round(ci(d), 1) if ci(d) else None, "by_seed": [round(x, 1) for x in d]} if d else None}
    past = {s: [v for t, v in h if t > cap] for s, h in seeds.items()}
    past = {s: v for s, v in past.items() if len(v) >= 5}
    if past:
        d2 = [S.mean(v) - means[s][4] for s, v in past.items()]
        rec["past_cap_minus_last_fifth"] = {"mean": round(S.mean(d2), 1), "ci95": round(ci(d2), 1) if ci(d2) else None,
                                            "by_seed": {s: round(S.mean(v) - means[s][4], 1) for s, v in past.items()},
                                            "evals_past_cap": {s: len(v) for s, v in past.items()}}
    out[arm] = rec
    print(arm, json.dumps(rec))
OUT.write_text(json.dumps(out, indent=1))
