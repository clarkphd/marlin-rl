#!/usr/bin/env python
"""Gradient climb with the signal-to-noise ratio limited to 30 dB, at the Celtic Sea and North-west Australia sites.

Question: at these two sites the signal-to-noise ratio input of the policy network is at its 30 dB limit on 47 to 75
% of steps, at a median 18 km from the source. The scripted gradient climb of the benchmark (method `gradient` of
benchmark_cur5.py) reads the ratio without that limit and captured 69 % there. Does the limit alone lower the
capture rate of a rule that follows the gradient of the ratio?

What runs: benchmark_cur5.run_chunk, unchanged (same environment, sites, episodes, seeds and record format as the
benchmark: episode i of site s is reset with seed 20,250,000 + 1000 s + i), with one method added in this process:
`gradient_limited30` = the benchmark gradient climb (same class, same random generator seed per episode) whose history
of ratios is limited to at most 30 dB before every decision. Values below the detection threshold are set to zero by
the method itself, as in the benchmark. The environment, the detector and the recorded ratio are not changed: the
record keeps the ratio as received, so the share of steps above 30 dB can be read from it. Up to the first step with a
ratio above 30 dB the track is identical to that of the benchmark gradient climb.

benchmark_cur5.py is imported and not edited. Nothing is written to output/benchmark_cur5.

Usage (simulator environment; one process with a pool of at most 6 workers; about 200 episodes of 865 steps at most):
  cd MARLIN3/experiments/paper_c
  python benchmark_gradient_limited.py --workers 6
  ... --dry-run     lists the jobs and exits (no environment is built)
Output: output/benchmark_gradient_limited/gradient_limited30__ch6.json (resumable: finished episodes are kept).
Read by paper_justify.py (flags \\ifpjHaveGradLimited, \\ifpjGradLimitedLower, \\ifpjGradLimitedEquiv), paired with
output/benchmark_cur5/gradient__ch6.json on the same 200 episodes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path
import paths  # noqa: E402  (every location; see paths.py)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

NAME = "gradient_limited30"
BASE = "gradient"                       # the benchmark method whose reading is limited
LIMIT_DB = 30.0                         # upper limit of the signal-to-noise ratio input of the policy network
SITES_TWO = ["celtic_sea", "nw_australia"]
MAX_WORKERS = 6
OUT = HERE / "output" / "benchmark_gradient_limited"


def limited_history(history: list[dict], limit_db: float = LIMIT_DB) -> list[dict]:
    """A copy of the platform history with every ratio above the limit set to the limit (other entries untouched)."""
    out = []
    for h in history:
        v = h.get("snr")
        out.append(dict(h, snr=limit_db) if isinstance(v, (int, float)) and v > limit_db else h)
    return out


def limit_policy(pol, env, limit_db: float = LIMIT_DB):
    """Wrap pol.act so that the method reads the limited history; the platform keeps its own history."""
    act = pol.act

    def act_limited(obs):
        plat = env.unwrapped.platform
        real = plat.info_history
        plat.info_history = limited_history(real, limit_db)
        try:
            return act(obs)
        finally:
            plat.info_history = real

    pol.act = act_limited
    return pol


def patched_benchmark():
    """benchmark_cur5 with the limited method registered (in this process only; the file is not edited)."""
    import benchmark_cur5 as B

    if NAME not in B.METHODS:
        baseline, params, reads_sonar, uses_source = B.METHODS[BASE]
        assert reads_sonar and not uses_source, B.METHODS[BASE]
        B.METHODS[NAME] = (baseline, dict(params), reads_sonar, uses_source)
        if BASE in B.SEEDED:
            B.SEEDED.add(NAME)             # same generator seed per episode as the benchmark gradient climb
        original = B.make_method

        def make_method(name: str, env, ep_seed: int, radius: float):
            pol = original(name, env, ep_seed, radius)
            return limit_policy(pol, env) if name == NAME else pol

        B.make_method = make_method
    return B


def run_chunk(job: dict) -> list[dict]:
    """Worker: the benchmark episode loop with the limited method."""
    return patched_benchmark().run_chunk(job)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", default=",".join(SITES_TWO))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and exit")
    a = ap.parse_args()
    B = patched_benchmark()
    sites = a.sites.split(",")
    assert all(s in B.SITES for s in sites), sites
    workers = max(1, min(a.workers, MAX_WORKERS))
    out = Path(a.out)
    path = out / f"{NAME}__ch6.json"
    done = {}
    if path.exists():
        for r in json.loads(path.read_text())["episodes"]:
            done[(r["site"], r["episode"])] = r
    jobs = []
    for site in sites:
        todo = [e for e in range(a.episodes) if (site, e) not in done]
        jobs += [{"site": site, "method": NAME, "model": None, "observed": "ch6", "label": NAME, "episodes": todo[i: i + a.chunk]}
                 for i in range(0, len(todo), a.chunk)]
    if a.dry_run:
        print(f"{NAME}: {len(jobs)} jobs, {sum(len(j['episodes']) for j in jobs)} episodes to run, {len(done)} done, {workers} workers, output {path}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def save() -> None:
        recs = sorted(done.values(), key=lambda r: (B.SITES.index(r["site"]), r["episode"]))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"label": NAME, "method": NAME, "base_method": BASE, "limit_db": LIMIT_DB, "model": None, "observed": "ch6",
                                   "environment": "cur5_s4a.json stage 4 with held-out pools (_eval_tb, _ch6_volume_eval_my), as benchmark_cur5.py",
                                   "note": "benchmark gradient climb; the ratios read by the method are limited to at most limit_db; "
                                           "the recorded snr is the ratio as received",
                                   "blind_stub": False, "seed_base": B.SEED_BASE, "max_steps": B.MAX_STEPS, "episodes": recs}))
        tmp.replace(path)

    if jobs:
        with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for recs in pool.imap_unordered(run_chunk, jobs):
                for r in recs:
                    done[(r["site"], r["episode"])] = r
                save()
    save()
    k = sum(r["success"] for r in done.values())
    print(f"{NAME} (ch6): {k}/{len(done)} captured, {time.time() - t0:.0f}s, wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
