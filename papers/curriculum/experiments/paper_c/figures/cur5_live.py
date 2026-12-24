#!/usr/bin/env python3
"""The cur5 curriculum's training record as the paper reads it (9 Nov 2026).

The benchmark evaluation of the final policies (cur5_results_schema.py) is a separate record; this is training only.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
EXPORT = paths.TRACKER
SNAP = PAPER_C / "output" / "cur5_tracker_snapshot"
FILES = ("curves.json", "runs.json", "persite.json", "searches.json", "reeval.json", "summary.json")

SEEDS = (42, 43, 44, 45, 46)
PERSITE_SEEDS = (42, 43, 44)
#: The promotion threshold on one evaluation: 79 of 100 episodes is the smallest count whose Wilson lower bound is 0.70.
THRESHOLD_PCT = 79
#: Stage arms in programme order, and the per-site levels (hex/cur5_jobs.py).
ARMS = ("S0", "S1", "S1d", "S2", "S2d", "S3", "S3f2d", "S3d", "S4a", "S4b")
LEVELS = ("s1x", "s3f1x", "s4bf1x", "s4af1x")
PERSITE_SITES = ("ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf")


def snapshot() -> str:
    """Copy the export to SNAP if every file parses (the Drive copy can be mid-write); return its timestamp."""
    docs = {}
    for f in FILES:
        docs[f] = (EXPORT / f).read_text()
        json.loads(docs[f])
    stamps = {json.loads(docs[f])["generated_at"] for f in ("curves.json", "runs.json", "persite.json")}
    if len(stamps) != 1:
        raise RuntimeError(f"export files from different instants: {sorted(stamps)}")
    SNAP.mkdir(parents=True, exist_ok=True)
    for f, text in docs.items():
        tmp = SNAP / (f + ".tmp")
        tmp.write_text(text)
        tmp.replace(SNAP / f)
    return stamps.pop()


def load() -> dict:
    """The snapshot as dictionaries keyed by run.

    ``curves[(arm, seed)]``, ``persite_curves[(level, site, seed)]`` and ``reeval_curves[(trial, seed)]`` are lists of
    evaluations in the order they were run, each ``(stage_steps_M, cumulative_steps_M, success_pct, wilson_lower_pct)``
    (the Wilson bound is None for the re-evaluation runs). ``runs[(arm, seed)]`` and ``persite[(level, site, seed)]``
    are the tracker's rows.
    """
    def read(f):
        return json.loads((SNAP / f).read_text())

    cv = read("curves.json")
    curves, persite_curves, reeval_curves = {}, {}, {}
    for run, stage, seed, x, xs, s, lcb in cv["data"]:
        pt = (xs / 10.0, x / 10.0, s, lcb)
        if stage in LEVELS:
            site = run.split("·")[1]
            persite_curves.setdefault((stage, site, seed), []).append(pt)
        elif stage.startswith("t") and stage[1:].isdigit():
            reeval_curves.setdefault((int(stage[1:]), seed), []).append(pt)
        else:
            curves.setdefault((stage, seed), []).append(pt)
    for d in (curves, persite_curves, reeval_curves):
        for v in d.values():
            v.sort(key=lambda p: p[0])  # stable: evaluations at the same step keep the order they were run in
    return {"generated_at": cv["generated_at"], "curves": curves, "persite_curves": persite_curves,
            "reeval_curves": reeval_curves,
            "runs": {(r["stage"], r["seed"]): r for r in read("runs.json")["rows"]},
            "persite": {(r["level"], r["site"], r["seed"]): r for r in read("persite.json")["rows"]},
            "searches": {r["study"]: r for r in read("searches.json")["rows"]},
            "reeval": read("reeval.json")["rows"]}


def iqm(values) -> float:
    """Interquartile mean (the middle half; with five seeds, the mean of the middle three)."""
    v = sorted(values)
    k = int(0.25 * len(v))
    v = v[k:len(v) - k] if len(v) > 2 * k else v
    return sum(v) / len(v)


def as_of(stamp: str) -> str:
    """'2026-11-09T22:50:20Z' -> '22:50 UTC on 9 November 2026'."""
    import datetime as dt

    t = dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    return f"{t:%H:%M} UTC on {t.day} {t:%B %Y}"


if __name__ == "__main__":
    print("snapshot of", snapshot(), "->", SNAP)
    for f in FILES:
        print(" ", f, (SNAP / f).stat().st_size, "bytes")
