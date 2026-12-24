#!/usr/bin/env python
"""Classical search patterns scored on the held-out benchmark, paired with the curriculum's policies (Paper C, 3 Nov 2026).

Inputs: the per-episode tracks that experiments/paper_c/evaluate_tracks.py records on the benchmark's own episodes
(output/tracks/baselines/<label>.json; every file passed the recorder's pairing guard against the cell it names).
  * Non-reactive patterns (lawnmower_fixed, spiral, expanding_square, crw, random) are recorded in blind mode: their
    actions never read the acoustic signal, so their track is the track they would fly with propagation on. Capture is
    switched off in blind mode, so the capture step is recomputed from the recorded 3-D range: the first step after
    which range < the capture radius (3 km). On the 60 real-mode policy tracks of Fig. pcv4_paths this rule
    reproduces every recorded capture step (60/60).
  * Reactive patterns (lawnmower_gradient) are recorded in real mode; their outcome is the recorded one.
Each baseline episode is keyed by (site, episode seed) and paired with the same episode of the seed-44 policy cells
(output/heldout/hf_s44_<tag>_<site>_eval_rd_lag90.json). Statistics as in pcv4_numbers.py: Wilson 95 % intervals,
Newcombe (method 10) intervals on paired differences, exact McNemar tests.
Output: output/baselines_numbers.json. No simulation is run.
"""
from __future__ import annotations

import glob
import json
import re
import statistics
from pathlib import Path

import numpy as np

import pcv4_numbers as pn

HERE = Path(__file__).resolve().parent
TRACKS = HERE / "output" / "tracks" / "baselines"
OUT = HERE / "output" / "baselines_numbers.json"
SEED = 44
MAX_STEPS = 865
SITES = list(pn.SITE_INFO)
#: baseline id -> (file-name prefix, mode, plain name)
BASELINES = {
    "lawnmower": ("lawnmower_fixed_", "blind", "Lawnmower"),
    "spiral": ("spiral_", "blind", "Spiral"),
    "expanding_square": ("expanding_square_", "blind", "Expanding square"),
    "crw": ("crw_", "blind", "Correlated random walk"),
    "random": ("random_", "blind", "Random heading"),
    "lawnmower_gradient": ("lawnmower_gradient_", "real", "Lawnmower with gradient homing"),
}
POLICIES = ["S3", "C2", "C4lag", "C2single", "C4true", "C4clim", "D18M"]


def baseline_file(prefix: str, mode: str, site: str) -> Path | None:
    pat = re.compile(rf"^{re.escape(prefix)}(.*_)?{site}_eval_rd_lag90_15hz_{mode}(_ep\d+-\d+)?(_r0-0)?\.json$")
    hits = [Path(f) for f in glob.glob(str(TRACKS / f"{prefix}*.json")) if pat.match(Path(f).name)]
    # "spiral_" must not pick up another pattern's file; prefixes are distinct, so at most one match per site
    return hits[0] if len(hits) == 1 else None


def episodes_from_tracks(path: Path, mode: str) -> dict:
    d = json.loads(path.read_text())
    cap = float(d.get("capture_radius_m", 3000.0))
    out = {}
    for e in d["episodes"]:
        if mode == "blind":
            r = np.asarray(e["range"], float)
            hit = np.flatnonzero(r < cap)
            steps = int(hit[0]) + 1 if hit.size else None
        else:
            steps = int(e["steps"]) if e["success"] else None
        out[(d["site"], int(e["seed"]))] = {"success": steps is not None and steps <= MAX_STEPS, "steps": steps,
                                            "start_range_m": float(e["start_range_m"])}
    return out


def policy_episodes(tag: str, site: str) -> dict:
    d = json.loads((pn.HELDOUT / f"hf_s{SEED}_{tag}_{site}_eval_rd_lag90.json").read_text())
    return {(site, int(e["seed"])): {"success": bool(e["success"]), "steps": int(e["steps"]) if e["success"] else None}
            for e in d["episodes"]}


def summary(eps: list[dict]) -> dict:
    n, k = len(eps), sum(e["success"] for e in eps)
    lo, hi = pn.wilson(k, n)
    st = [e["steps"] for e in eps if e["success"]]
    return {"n": n, "successes": k, "p": k / n if n else float("nan"), "wilson_lo": lo, "wilson_hi": hi,
            "mean_steps_success": float(np.mean(st)) if st else float("nan"),
            "median_steps_success": float(statistics.median(st)) if st else float("nan"),
            "captured_by_200": sum(1 for s in st if s <= 200) / n, "captured_by_432": sum(1 for s in st if s <= 432) / n,
            # expected episode length with a failure counted at the battery limit: the mean time the search takes
            "mean_steps_all": float(np.mean([e["steps"] if e["success"] else MAX_STEPS for e in eps])) if n else float("nan")}


def paired(a_eps: dict, b_eps: dict, keys: list) -> dict:
    a = b = c = d = 0
    for key in keys:
        x, y = a_eps[key]["success"], b_eps[key]["success"]
        a += x and y; b += x and not y; c += (not x) and y; d += (not x) and (not y)
    return pn.paired_stats(a, b, c, d)


def main() -> None:
    res = {"seed": SEED, "max_steps": MAX_STEPS, "capture_rule": "first step with 3-D range < capture radius (blind tracks)",
           "baselines": {}, "policies": {}, "missing": []}
    pol = {t: {} for t in POLICIES}
    for t in POLICIES:
        for s in SITES:
            pol[t].update(policy_episodes(t, s))
    for t in POLICIES:
        res["policies"][t] = {g: summary([pol[t][k] for k in pol[t] if k[0] in pn.GROUPS[g]]) for g in pn.GROUPS}
    for bid, (prefix, mode, name) in BASELINES.items():
        eps, sites_done = {}, []
        for s in SITES:
            f = baseline_file(prefix, mode, s)
            if f is None:
                res["missing"].append(f"{bid}:{s}")
                continue
            eps.update(episodes_from_tracks(f, mode))
            sites_done.append(s)
        if not eps:
            continue
        rec = {"name": name, "mode": mode, "sites": sites_done, "complete": len(sites_done) == len(SITES), "groups": {},
               "per_site": {}, "vs": {}}
        for g, members in pn.GROUPS.items():
            keys = [k for k in eps if k[0] in members]
            if not keys:
                continue
            rec["groups"][g] = summary([eps[k] for k in keys]) | {"complete": set(members) <= set(sites_done)}
            for t in POLICIES:
                common = [k for k in keys if k in pol[t]]
                assert len(common) == len(keys), f"{bid} {g}: episodes not in the {t} cells"
                rec["vs"].setdefault(t, {})[g] = paired(eps, pol[t], common)  # baseline minus policy
        for s in sites_done:
            rec["per_site"][s] = summary([eps[k] for k in eps if k[0] == s])
        # arrival curve (share of all 900 captured by step t), for the figures
        st = np.array([e["steps"] for e in eps.values() if e["success"]])
        for g, members in (("deep", pn.GROUPS["deep"]), ("shelf", pn.GROUPS["shelf"]), ("shallow", pn.GROUPS["shallow"])):
            gs = np.array([e["steps"] for k, e in eps.items() if e["success"] and k[0] in members])
            ng = sum(1 for k in eps if k[0] in members)
            if ng:
                rec.setdefault("arrival", {})[g] = [float((gs <= t).sum() / ng) for t in range(0, MAX_STEPS + 1, 5)]
        rec["arrival_step_grid"] = list(range(0, MAX_STEPS + 1, 5))
        res["baselines"][bid] = rec
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("wrote", OUT)
    for bid, rec in res["baselines"].items():
        g = rec["groups"].get("all", {})
        v = rec["vs"].get("C4lag", {}).get("all", {})
        print(f"{bid:20} sites {len(rec['sites'])}/9  all {100 * g.get('p', float('nan')):5.1f}%  "
              f"mean steps {g.get('mean_steps_success', float('nan')):5.0f}  minus C4lag {100 * v.get('diff', float('nan')):+.1f} "
              f"p={v.get('mcnemar_p', float('nan')):.2g}")
    if res["missing"]:
        print("missing:", ", ".join(res["missing"]))


if __name__ == "__main__":
    main()
