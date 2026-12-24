#!/usr/bin/env python3
"""Rows of output/benchmark_cur5/policy_costs.json for the interim policies of the benchmark queue (15 Nov 2026).

For every output/benchmark_cur5/models/<label>.json written by hex/cur5_benchmark_queue.sh (the source of the copied
model and the stage's progress.json at the copy) whose 900-episode record exists, this writes one row: label, stage,
seed, steps (all stages of the chain up to the benchmarked checkpoint), hours, interim, behaviour = false (drawn in the
benchmark figure only) and the source. Rows without a models/<label>.json (the three Stage 0 policies) are kept as
they are.

Hours follow the rate model of the manuscript's compute section (numbers_prog3.tex, steps per second by setting:
spherical, range-independent at one site, range-independent at nine sites, range-dependent), applied to the steps of
each stage of the chain. The wall time in progress.json restarts at every resume of a run, so it is not used.
Stage 0 and Stage 1 steps of a seed are read from the synced cur5_s0s1 record; the Stage 2 steps of a chain are the
remainder of the steps before the benchmarked stage.

Usage: python3 benchmark_cur5_costs.py [--dry-run]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import glob
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "output" / "benchmark_cur5"
PAPER = paths.PAPER
T7 = paths.LIVE_RECORD
# arm of the label: (stage name in the figure, setting of the benchmarked stage, stages before it)
ARMS = {
    "s2": ("S2", "RInine", ["S0", "S1"]), "s2d": ("S2d", "RInine", []),
    "s3": ("S3", "RD", ["S0", "S1", "S2"]), "s3d": ("S3d", "RD", []),
    "s4a": ("S4a", "RD", ["S0", "S1", "S2", "S3"]), "s4b": ("S4b", "RInine", ["S0", "S1", "S2"]),
}
RATE_OF = {"S0": "Sph", "S1": "RIone", "S2": "RInine", "S3": "RD"}


def rates() -> dict:
    out = {}
    for ln in (PAPER / "numbers_prog3.tex").read_text().splitlines():
        m = re.match(r"\\newcommand\{\\pgCostRate(\w+)\}\{([\d{},]+)\\xspace\}", ln)
        if m:
            out[m.group(1)] = float(m.group(2).replace("{,}", ""))
    assert {"Sph", "RIone", "RInine", "RD"} <= set(out), out
    return out


def s0s1_steps(seed: int) -> tuple[int, int]:
    for d in sorted(glob.glob(str(T7 / f"*/results_cur5/cur5_s0s1/seed_{seed}"))):
        p0, p1 = (glob.glob(f"{d}/stage_{i}_*/progress.json") for i in (0, 1))
        if p0 and p1:
            return json.loads(Path(p0[0]).read_text())["stage_step"], json.loads(Path(p1[0]).read_text())["stage_step"]
    raise SystemExit(f"no synced Stage 0 and Stage 1 record for seed {seed}")


def s3_handover_steps(seed: int, before_s4a: int) -> int:
    """Stage 3 steps of the Stage 4a chain: steps before Stage 4a minus the steps before Stage 3 of the same seed."""
    for f in sorted(glob.glob(str(T7 / f"*/results_cur5/cur5_s3/seed_{seed}/stage_3_*/progress.json")), key=os.path.getmtime):
        p = json.loads(Path(f).read_text())
        return before_s4a - (p["global_step"] - p["stage_step"])
    raise SystemExit(f"no synced Stage 3 record for seed {seed}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    R = rates()
    f = DATA / "policy_costs.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    keep = [r for r in rows if not (DATA / "models" / f"{r['label']}.json").exists()]
    new = []
    for meta in sorted((DATA / "models").glob("cur5_*.json")):
        if meta.name.endswith(".progress.json"):
            continue
        label = meta.stem
        m = re.fullmatch(r"cur5_(s\d[a-z]*)_seed(\d+)", label)
        res = DATA / f"{label}__ch6.json"
        if not m or m.group(1) not in ARMS or not res.exists() or len(json.loads(res.read_text())["episodes"]) < 900:
            continue
        stage, setting, before = ARMS[m.group(1)]
        seed = int(m.group(2))
        src = json.loads(meta.read_text())["source"]
        prog = json.loads((DATA / "models" / f"{label}.progress.json").read_text())
        ck = re.search(r"ckpt_(\d+)_steps", src)
        total = int(ck.group(1)) if ck else int(prog["global_step"])       # the benchmarked checkpoint, not the later progress
        prior = prog["global_step"] - prog["stage_step"]
        parts = {}
        if before:
            parts["S0"], parts["S1"] = s0s1_steps(seed)
            rest = prior - parts["S0"] - parts["S1"]
            if "S3" in before:
                parts["S3"] = s3_handover_steps(seed, prior)
                rest -= parts["S3"]
            if "S2" in before:
                parts["S2"] = rest
            assert all(v >= 0 for v in parts.values()) and sum(parts.values()) <= prior + 1, (label, parts, prior)
        hours = sum(v / R[RATE_OF[k]] for k, v in parts.items()) / 3600 + (total - prior) / R[setting] / 3600
        new.append({"label": label, "stage": stage, "seed": seed, "steps": total, "hours": round(hours, 1), "interim": True,
                    "behaviour": False, "stage_steps": total - prior,
                    "source": f"{src}; hours from the rate model of numbers_prog3.tex on stage steps "
                              f"{ {**parts, stage: total - prior} }; run still training"})
    # site-specific policies under the site classifier (benchmark_cur5_ext.py): the nine chains summed. The steps before the
    # last stage of a chain are costed at the single-site range-independent rate (Stage 0 runs faster, so the hours are an upper bound).
    ens = []
    for res in sorted(DATA.glob("cur5_s*x0cls_seed*__ch6.json")):
        m = re.fullmatch(r"cur5_(s3|s4b)x0cls_seed(\d+)(_own)?__ch6", res.stem)
        d = json.loads(res.read_text())
        if not m or len(d["episodes"]) < 900:
            continue
        srcs = json.loads((Path(d["experts"]) / "sources.json").read_text())["sites"]
        steps, hours = 0, 0.0
        for v in srcs.values():
            ck = re.search(r"ckpt_(\d+)_steps", v["source"])
            total = int(ck.group(1)) if ck else int(v["global_step"])
            prior = v["global_step"] - v["stage_step"]
            steps += total
            hours += (prior / R["RIone"] + (total - prior) / R["RD" if m.group(1) == "s3" else "RIone"]) / 3600
        wrong = sum(r.get("routed_to", r["site"]) != r["site"] for r in d["episodes"])
        ens.append({"label": res.stem[:-5], "stage": f"Site-specific S{m.group(1)[1:]}, {'own site' if m.group(3) else 'classifier'}",
                    "seed": int(m.group(2)), "steps": steps, "hours": round(hours, 1), "interim": True, "behaviour": False,
                    "misrouted": wrong,
                    "source": f"{d['experts']}/sources.json; nine chains summed, hours from the rate model (upper bound); runs still training"})
        print(f"  {ens[-1]['label']:26s} {steps / 1e6:7.1f} M steps, {hours:6.1f} h, {wrong} episodes routed to another site")
    keep = [r for r in keep if not re.fullmatch(r"cur5_s\w+x0cls_seed\d+(_own)?", r["label"])]
    order = list(ARMS)
    new.sort(key=lambda r: (order.index(re.fullmatch(r"cur5_(s\d[a-z]*)_seed\d+", r["label"]).group(1)), r["seed"]))
    out = keep + new + ens
    for r in new:
        print(f"  {r['label']:18s} {r['stage']:4s} {r['steps'] / 1e6:6.1f} M steps, {r['stage_steps'] / 1e6:6.1f} M in the stage, {r['hours']:6.1f} h")
    if not a.dry_run:
        tmp = f.with_suffix(".tmp")
        tmp.write_text("[\n" + ",\n".join(" " + json.dumps(r) for r in out) + "\n]\n")
        os.replace(tmp, f)
        print(f"wrote {f}: {len(keep)} kept, {len(new)} interim")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
