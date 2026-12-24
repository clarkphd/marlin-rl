"""Fig. "sitedep" by curriculum stage.

For the multi-site policies of Stages 3, 4A and 4B separately (five seeds each), per site:
  - the share of steps in the three signal-to-noise ranges of paper_sites.py (records that store the SNR at every step);
  - the benchmark capture rate of each seed;
and, over the three shallow-sea sites, the area within the capture radius of the track against elapsed time in episodes
without capture so far (mean over the sites, then over the seeds, exactly as paper_sites.py does over all policies).
Reuses the functions of paper_sites.py and cross-checks the per-seed capture against output/paper_sites.json.
Writes output/paper_sites_bystage.json. No macro is written; the macros of paper_sites.py are unchanged.
Run: python experiments/paper_c/paper_sites_bystage.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import paper_records as pr  # noqa: E402
import paper_sites as ps  # noqa: E402

ARMS = ("s2", "s3", "s4a", "s4b")      # 1 Dec 2026: Stage 2 drawn too, for comparison
OUT = HERE / "output" / "paper_sites_bystage.json"


def main() -> int:
    M = ps.site_models()
    ref = json.loads((HERE / "output" / "paper_sites.json").read_text())
    ref_order = [(p["stage"], p["seed"]) for p in ref["records"]["nine_site_policies"]]
    pols = [p for p in pr.policies() if p["arm"] in ps.ARMS]
    assert [(p["stage"], p["seed"]) for p in pols] == ref_order, "the policy records differ from those of paper_sites.json"
    shallow = pr.GROUPS["shallow"]
    res: dict = {"generated_by": "experiments/paper_c/paper_sites_bystage.py", "design": ref["design"], "arms": {}}
    for arm in ARMS:
        ap = [p for p in pols if p["arm"] == arm]
        runs = {p["label"]: pr.load(p["path"]) for p in ap}
        snr = {lab: run for lab, run in runs.items() if all(run[(s, i)].get("snr") is not None for s in pr.SITES for i in range(100))}
        A: dict = {"stage": ap[0]["stage"], "seeds": [p["seed"] for p in ap], "labels": [p["label"] for p in ap],
                   "signal_records": sorted(snr), "sites": {}}
        curves = {s: [] for s in shallow}
        for site in pr.SITES:
            cap = [100.0 * sum(runs[p["label"]][(site, i)]["success"] for i in range(100)) / 100 for p in ap]
            # cross-check against the per-policy values of paper_sites.json
            each = ref["sites"][site]["policies"]["capture_pct"]["each"]
            for p, c in zip(ap, cap):
                assert abs(each[ref_order.index((p["stage"], p["seed"]))] - c) < 1e-9, (arm, site, p["seed"])
            n = {"steps": 0, "below": 0, "between": 0, "at_clip": 0}
            for run in snr.values():
                for i in range(100):
                    s = np.asarray(run[(site, i)]["snr"], float)
                    hot = s >= ps.CLIP_DB
                    n["steps"] += len(s)
                    n["below"] += int((s <= ps.THRESHOLD_DB).sum())
                    n["between"] += int(((s > ps.THRESHOLD_DB) & ~hot).sum())
                    n["at_clip"] += int(hot.sum())
            A["sites"][site] = {"capture_pct": cap, "capture_mean_pct": float(np.mean(cap)),
                                "signal_steps": n["steps"],
                                "below_threshold_pct": 100.0 * n["below"] / n["steps"],
                                "detection_below_clip_pct": 100.0 * n["between"] / n["steps"],
                                "at_clip_pct": 100.0 * n["at_clip"] / n["steps"]}
            if site in shallow:
                for p in ap:
                    curves[site].append(ps.coverage(runs[p["label"]], site, M)["curve"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cur = np.stack([np.array([[np.nan if v is None else v for v in c] for c in curves[s]], float) for s in shallow])
            per_seed = np.nanmean(cur, axis=0)                     # seeds x steps, mean over the three sites
            mean = np.nanmean(per_seed, axis=0)
        A["shallow_coverage_curve_pct"] = {"mean": [None if v != v else float(v) for v in mean],
                                           "each": [[None if v != v else float(v) for v in row] for row in per_seed]}
        res["arms"][arm] = A
        print(arm, "signal records", len(snr), "of", len(ap), "; capture by site:",
              ", ".join(f"{s} {A['sites'][s]['capture_mean_pct']:.1f}" for s in pr.SITES))
    # the walk curve, for the panel, from paper_sites.json
    res["crw_shallow_coverage_curve_pct"] = ref["groups"]["shallow"]["methods"]["crw"]["coverage_curve_pct"]
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)
    # macros for the sentences that cite Fig. "sitedep" by stage (gravel shelves: Celtic Sea and North-west Australia)
    gravel = pr.GROUPS["gravel"]
    cap = [res["arms"][a]["sites"][s]["capture_mean_pct"] for a in ARMS for s in gravel]
    det = [100.0 - res["arms"][a]["sites"][s]["below_threshold_pct"] for a in ARMS for s in gravel]
    tex = ["% generated by experiments/paper_c/paper_sites_bystage.py; do not edit",
           f"\\newcommand{{\\psbGravelCapMin}}{{{min(cap):.0f}\\xspace}}  % gravel shelves: lowest mean capture over seeds of one stage (2, 3, 4A, 4B) at one site (%)",
           f"\\newcommand{{\\psbGravelCapMax}}{{{max(cap):.0f}\\xspace}}  % highest (%)",
           f"\\newcommand{{\\psbGravelDetMin}}{{{min(det):.1f}\\xspace}}  % gravel shelves: lowest share of steps with SNR above the detection threshold, one stage at one site (%)",
           f"\\newcommand{{\\psbGravelDetMax}}{{{max(det):.1f}\\xspace}}  % highest (%)"]
    mac = paths.PAPER / "numbers_paper_sites_bystage.tex"
    mac.write_text("\n".join(tex) + "\n")
    print("wrote", mac, "capture", f"{min(cap):.1f}-{max(cap):.1f}", "detection", f"{min(det):.1f}-{max(det):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
