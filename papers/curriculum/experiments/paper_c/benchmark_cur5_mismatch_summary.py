#!/usr/bin/env python3
"""Tables of the mismatch and input tests (benchmark_cur5_mismatch.py): one policy, every finished condition.

Per site group: capture rate, mean and median time to capture in steps with a failure counted at the 865-step limit,
the mismatch level of the condition (rms u, forecast standard deviations) and the paired difference from the reference
condition over the same episodes (capture: exact McNemar test; time: paired bootstrap, 95 % interval).
Usage: python3 benchmark_cur5_mismatch_summary.py <label> [--ref truth] [--json]
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "output" / "benchmark_cur5_mismatch"
GROUPS = {"deep (ATL3, NE Pacific, Indian Ocean)": ["atl3", "ne_pacific", "indian_ocean"], "Grand Banks": ["grand_banks"],
          "Celtic Sea, North-west Australia": ["celtic_sea", "nw_australia"],
          "North Sea, Yellow Sea, Persian Gulf": ["north_sea", "yellow_sea", "persian_gulf"],
          "all nine sites": None}
ORDER = ["truth", "nearest", "sigma1", "nominal", "sigma2", "sigma3", "farthest", "median", "zero_ssp", "zero_env"]
LIMIT = 865


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--ref", default="truth")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    recs = {}
    for c in ORDER:
        f = OUT / f"{a.label}__{c}.json"
        if f.exists():
            e = json.loads(f.read_text())["episodes"]
            recs[c] = {(r["site"], r["episode"]): r for r in e}
    if a.ref not in recs:
        print(f"{a.label}: reference condition {a.ref} not finished; have {list(recs)}")
        return 1
    rng = np.random.default_rng(0)
    out = {}
    for g, sites in GROUPS.items():
        print(f"\n{a.label}: {g}")
        print(f"  {'condition':10s} {'n':>4s} {'level':>12s} {'capture %':>9s} {'mean steps':>10s} {'median':>6s}   vs {a.ref}: capture points (p)   steps [95 % interval]")
        for c, R in recs.items():
            keys = [k for k in R if (sites is None or k[0] in sites) and k in recs[a.ref]]
            if not keys:
                continue
            ok = np.array([R[k]["success"] for k in keys], dtype=float)
            st = np.array([R[k]["steps"] if R[k]["success"] else LIMIT for k in keys], dtype=float)
            ok0 = np.array([recs[a.ref][k]["success"] for k in keys], dtype=float)
            st0 = np.array([recs[a.ref][k]["steps"] if recs[a.ref][k]["success"] else LIMIT for k in keys], dtype=float)
            lv = [R[k]["profile_draw"].get("level_rms_u", R[k]["profile_draw"].get("benchmark_member_rms_u")) for k in keys]
            lv = np.array([x for x in lv if x is not None], dtype=float)
            level = f"{np.median(lv):.1f} ({lv.min():.1f}-{lv.max():.1f})" if lv.size and c not in ("zero_ssp", "zero_env", "median") else "-"
            b, cc = int(((ok0 == 1) & (ok == 0)).sum()), int(((ok0 == 0) & (ok == 1)).sum())
            d = st - st0
            boot = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(2000)]
            row = {"n": len(keys), "capture": 100 * ok.mean(), "mean_steps": st.mean(), "median_steps": float(np.median(st)),
                   "d_capture": 100 * (ok.mean() - ok0.mean()), "p_capture": mcnemar(b, cc), "d_steps": d.mean(),
                   "d_steps_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "level_median": float(np.median(lv)) if lv.size else None}
            out.setdefault(g, {})[c] = row
            cmp = "" if c == a.ref else f"{row['d_capture']:+6.1f} (p {row['p_capture']:.3f})   {row['d_steps']:+7.1f} [{row['d_steps_ci'][0]:+.1f}, {row['d_steps_ci'][1]:+.1f}]"
            print(f"  {c:10s} {len(keys):4d} {level:>12s} {row['capture']:9.1f} {row['mean_steps']:10.1f} {row['median_steps']:6.0f}   {cmp}")
    if a.json:
        (OUT / f"summary_{a.label}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
