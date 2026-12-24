#!/usr/bin/env python
"""How the benchmark episodes of each policy end: capture, failure without contact, failure with contact (Paper C, 3 Nov 2026).

Benchmark-wide part (all 900 episodes per policy, no simulation): the reward is -1 per step, +1 per step with a detection
and +1000 on capture, so an episode's number of detection steps is return + steps - 1000 * captured. This identity holds
on all 60 recorded tracks of Fig. pcv4_paths, which log detections directly. A failed episode is "no contact" when it
had no detection step and "contact" otherwise.
Track part (output/tracks/typology/, real-mode tracks of episodes 0-19 at every site, recorded by evaluate_tracks.py with
the pairing guard): a failed episode is "edge" when at least half its positions lie within 250 m of a box wall, and
"interior" otherwise; closest approach to the source and 1 km cells visited are reported.
Output: output/typology_numbers.json.
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

import numpy as np

import pcv4_numbers as pn

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "typology_numbers.json"
TRACKS = HERE / "output" / "tracks" / "typology"
SEED = 44
TAGS = ["S3", "C1", "C2", "C3", "C4lag", "C2single", "C4true", "C4clim", "D18M"]
EDGE_M, EDGE_SHARE = 250.0, 0.5
REGIMES = ("deep", "shelf", "shallow")


def benchmark_part() -> dict:
    out = {}
    for tag in TAGS:
        rec = {}
        for g in ("all",) + REGIMES + ("training", "heldout"):
            n = cap = nocon = con = 0
            det_frac = []
            for site in pn.GROUPS[g]:
                d = json.loads((pn.HELDOUT / f"hf_s{SEED}_{tag}_{site}_eval_rd_lag90.json").read_text())
                for e in d["episodes"]:
                    n += 1
                    if e["success"]:
                        cap += 1
                        continue
                    ndet = e["return"] + e["steps"]
                    if ndet <= 0:
                        nocon += 1
                    else:
                        con += 1
                        det_frac.append(ndet / e["steps"])
            rec[g] = {"n": n, "captured": cap, "fail_no_contact": nocon, "fail_contact": con,
                      "share_captured": cap / n, "share_fail_no_contact": nocon / n, "share_fail_contact": con / n,
                      "contact_failures_median_detected_fraction": statistics.median(det_frac) if det_frac else None}
        out[tag] = rec
    return out


def track_part() -> dict:
    out = {}
    for f in sorted(glob.glob(str(TRACKS / "hf_s44_*_15hz_real_ep0-19.json"))):
        d = json.loads(open(f).read())
        tag = Path(f).name.split("_")[2]
        site = d["site"]
        X, Y = (float(v) for v in d["domain_m"])
        for e in d["episodes"]:
            p = np.asarray(e["pos"], float)[:, :2]
            edge = np.minimum.reduce([p[:, 0], X - p[:, 0], p[:, 1], Y - p[:, 1]]) <= EDGE_M
            src = np.asarray(e["source_m"], float)[:2]
            closest = float(np.min(np.hypot(p[:, 0] - src[0], p[:, 1] - src[1]))) / 1e3
            cells = len({(int(a // 1000), int(b // 1000)) for a, b in p})
            kind = "captured" if e["success"] else ("edge" if edge.mean() >= EDGE_SHARE else "interior")
            contact = int(e["n_detected"]) > 0
            out.setdefault(tag, []).append({"site": site, "regime": pn.SITE_INFO[site]["regime"], "seed": int(e["seed"]),
                                            "kind": kind, "contact": contact, "edge_share": float(edge.mean()),
                                            "closest_km": closest, "cells_1km": cells, "steps": int(e["steps"]),
                                            "n_detected": int(e["n_detected"])})
    summary = {}
    for tag, rows in out.items():
        s = {}
        for g in ("all",) + REGIMES:
            r = [x for x in rows if g == "all" or x["regime"] == g]
            if not r:
                continue
            fails = [x for x in r if x["kind"] != "captured"]
            s[g] = {"n": len(r), "captured": sum(x["kind"] == "captured" for x in r),
                    "edge": sum(x["kind"] == "edge" for x in r), "interior": sum(x["kind"] == "interior" for x in r),
                    "interior_no_contact": sum(x["kind"] == "interior" and not x["contact"] for x in r),
                    "interior_contact": sum(x["kind"] == "interior" and x["contact"] for x in r),
                    "edge_contact": sum(x["kind"] == "edge" and x["contact"] for x in r),
                    "fail_closest_km_median": statistics.median([x["closest_km"] for x in fails]) if fails else None}
        summary[tag] = s
    return {"episodes": out, "summary": summary, "edge_rule": f"share of positions within {EDGE_M:.0f} m of a wall >= {EDGE_SHARE}"}


def main() -> None:
    res = {"seed": SEED, "benchmark": benchmark_part(), "tracks": track_part() if TRACKS.exists() else None}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT)
    print(f"{'policy':9} {'regime':8} captured  fail:no-contact  fail:contact  (median detected share of contact failures)")
    for tag, rec in res["benchmark"].items():
        for g in REGIMES:
            r = rec[g]
            print(f"{tag:9} {g:8} {100 * r['share_captured']:5.1f}%   {100 * r['share_fail_no_contact']:5.1f}%          "
                  f"{100 * r['share_fail_contact']:5.1f}%      {r['contact_failures_median_detected_fraction']}")
    if res["tracks"]:
        for tag, s in res["tracks"]["summary"].items():
            print(tag, s.get("all"))


if __name__ == "__main__":
    main()
