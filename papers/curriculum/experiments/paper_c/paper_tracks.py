#!/usr/bin/env python3
"""Paper C revision of 20 Nov 2026, topic "tracks": the three figure episodes under the final Stage 3 and Stage 4a policies.

The track figure of the manuscript (fig:sideview, drawn by figures/fig_cur5_trajectory_3d.py) shows one benchmark
episode at ATL3, the Celtic Sea and the North Sea under the final nine-site Stage 3 and Stage 4a policies of one
seed. This script gives the numbers of those six tracks for the text (sections_new/res_tracks.tex).

Records read (nothing is run, nothing else is called):
  output/benchmark_cur5_sideview/tracks_cur5_{s3,s4a}_seed45_final.json   full tracks: every position and the
        signal-to-noise ratio of every step (the record format of output/benchmark_cur5/*__ch6.json)
  output/benchmark_cur5/oracle__ch6.json (through paper_records.direct_transit)   steps of the direct transit of the
        same episode

Measures, per policy and site
  steps to capture       steps of the episode; an episode without capture is counted at the 865-step limit
  hours                  steps x 500 s
  time multiple          steps divided by the steps of the direct transit of the same episode
  steps with a detection share of steps with a signal-to-noise ratio above the 10 dB detection threshold (%)
  maximum depth          deepest position of the track (m)
  first detection        elapsed time (h) and horizontal range from the source (km) at the first step with a detection

Writes output/paper_tracks.json and <manuscript>/numbers_paper_tracks.tex (prefix \\ptk, \\newcommand only). The run
ends with the statements that sections_new/res_tracks.tex makes in words, each tested on the numbers; "FAILS" means
the text must be revised. Re-runnable with no arguments.
Usage: python paper_tracks.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
from pathlib import Path

import numpy as np

import paper_records as R

HERE = Path(__file__).resolve().parent
TRACKS = HERE / "output" / "benchmark_cur5_sideview"
OUT_JSON = HERE / "output" / "paper_tracks.json"
MACROS = paths.PAPER / "numbers_paper_tracks.tex"

STEP_S = 500.0            # seconds per step
DETECT_DB = 10.0          # benchmark_cur5.py: a step counts as a detection above this signal-to-noise ratio
LAST_DAY_STEP = 692       # paper_bench.py: the first step that ends in the last 24 h of the 120 h episode
EPISODES = [("atl3", 57, "Atl"), ("celtic_sea", 84, "Cel"), ("north_sea", 82, "Ns")]      # the episodes of the two track figures
POLICIES = [("cur5_s3_seed45_final", "Sthree", "Stage 3"), ("cur5_s4a_seed45_final", "Sfoura", "Stage 4a")]


def pct(v: float) -> str:
    """Whole per cent, with one decimal where rounding would give 0 or 100 for a value that is neither."""
    s = f"{v:.0f}"
    return f"{v:.1f}" if (s == "100" and v < 100.0) or (s == "0" and v > 0.0) else s


def analyse() -> dict:
    direct = R.direct_transit()
    out = {"step_s": STEP_S, "detection_threshold_db": DETECT_DB, "limit_steps": R.LIMIT, "sites": {}, "tracks": {}}
    for site, ep, _ in EPISODES:
        out["sites"][site] = {"episode": ep, "direct_steps": int(direct[(site, ep)]), "direct_hours": direct[(site, ep)] * STEP_S / 3600.0}
    for label, _, stage in POLICIES:
        path = TRACKS / f"tracks_{label}.json"
        if not path.exists():
            print(f"  {path.name}: not there, no macros for the {stage} policy")
            continue
        recs = {(e["site"], e["episode"]): e for e in json.loads(path.read_text())["episodes"]}
        out["tracks"][label] = {}
        for site, ep, _ in EPISODES:
            if (site, ep) not in recs:
                print(f"  {path.name}: episode {ep} at {site} is not in the file")
                continue
            e = recs[(site, ep)]
            pos, snr, src = np.asarray(e["pos"], float), np.asarray(e["snr"], float), np.asarray(e["source_m"], float)
            ok = bool(e["success"])
            steps = int(e["steps"]) if ok else R.LIMIT
            det = snr > DETECT_DB
            assert len(snr) == int(e["steps"]) and len(pos) == len(snr) + 1 and int(det.sum()) == int(e["n_detected"]), (label, site)
            rng_km = np.hypot(pos[:, 0] - src[0], pos[:, 1] - src[1]) / 1e3      # horizontal range after every step
            row = {"episode": ep, "captured": ok, "steps": steps, "hours": steps * STEP_S / 3600.0,
                   "time_multiple": steps / direct[(site, ep)], "detection_pct": 100.0 * float(det.mean()),
                   "steps_with_detection": int(det.sum()), "max_depth_m": float(pos[:, 2].max()),
                   "start_range_km": float(e["start_range_m"]) / 1e3, "first_detection_step": None}
            if det.any():
                k = int(np.flatnonzero(det)[0]) + 1                               # the step, counted from 1
                assert e["first_detection_step"] == k, (label, site, e["first_detection_step"], k)
                row.update(first_detection_step=k, first_detection_hours=k * STEP_S / 3600.0, first_detection_range_km=float(rng_km[k]))
            out["sites"][site]["start_range_km"] = row["start_range_km"]
            out["tracks"][label][site] = row
    return out


def macros(D: dict) -> list[tuple[str, str, str]]:
    M: list[tuple[str, str, str]] = []
    for site, ep, tag in EPISODES:
        s = D["sites"][site]
        M.append((f"{tag}DirectSteps", str(s["direct_steps"]), f"{site}, episode {ep}: steps of the direct transit"))
        M.append((f"{tag}DirectHours", f"{s['direct_hours']:.1f}", "direct transit (h)"))
        if "start_range_km" in s:
            M.append((f"{tag}StartRangeKm", f"{s['start_range_km']:.0f}", "horizontal range from the start to the source (km)"))
    for label, ptag, stage in POLICIES:
        for site, _, tag in EPISODES:
            r = D["tracks"].get(label, {}).get(site)
            if r is None:
                continue
            k = f"{ptag}{tag}"
            note = "" if r["captured"] else " (no capture: counted at the episode limit)"
            M.append((f"{k}Steps", str(r["steps"]), f"final {stage} policy at {site}: steps to capture{note}"))
            M.append((f"{k}Hours", f"{r['hours']:.0f}", f"elapsed time at capture (h){note}"))
            M.append((f"{k}Multiple", f"{r['time_multiple']:.1f}", "time to capture as a multiple of the direct transit of the same episode"))
            M.append((f"{k}DetPct", pct(r["detection_pct"]), "steps with a detection, signal-to-noise ratio above 10 dB (%)"))
            M.append((f"{k}MaxDepth", f"{r['max_depth_m']:.0f}", "maximum depth reached (m)"))
            if r["first_detection_step"] is not None:
                h = r["first_detection_hours"]
                M.append((f"{k}FirstDetHours", f"{h:.0f}" if h >= 10.0 else f"{h:.1f}", "elapsed time at the first detection (h)"))
                M.append((f"{k}FirstDetRangeKm", f"{r['first_detection_range_km']:.0f}", "horizontal range from the source at the first detection (km)"))
    # the two policies in one macro for the prose: "A and B" (Stage 3 first, Stage 4a second), or "A" where both print alike
    value = dict((n, v) for n, v, _ in M)
    for _, _, tag in EPISODES:
        for measure in ("Hours", "Multiple", "DetPct", "MaxDepth", "FirstDetHours", "FirstDetRangeKm"):
            pair = [value.get(f"{ptag}{tag}{measure}") for _, ptag, _ in POLICIES]
            if all(pair):
                M.append((f"{tag}{measure}Pair", pair[0] if len(set(pair)) == 1 else " and ".join(pair),
                          f"{measure} under the Stage 3 and the Stage 4a policy, in that order; one value where both are equal as printed"))
    return M


def statements(D: dict) -> int:
    """The statements of sections_new/res_tracks.tex that are made in words; returns the number that fail."""
    rows = {(lab, site): r for lab, t in D["tracks"].items() for site, r in t.items()}
    checks = []
    if len(rows) == len(POLICIES) * len(EPISODES):
        s3, s4a = POLICIES[0][0], POLICIES[1][0]
        checks.append(("all six episodes ended in capture", all(r["captured"] for r in rows.values()),
                       f"{sum(r['captured'] for r in rows.values())} of {len(rows)}"))
        checks.append(("every track has a detection (first-detection macros exist)", all(r["first_detection_step"] for r in rows.values()), ""))
        checks.append(("optional sentence: both Celtic Sea captures came in the last 24 h (step 692 or later)",
                       all(rows[(p, "celtic_sea")]["steps"] >= LAST_DAY_STEP for p in (s3, s4a)),
                       f"steps {[rows[(p, 'celtic_sea')]['steps'] for p in (s3, s4a)]}"))
    else:
        checks.append(("six tracks in the record", False, f"{len(rows)} of {len(POLICIES) * len(EPISODES)}"))
    print("Statements made in words by sections_new/res_tracks.tex:")
    for name, ok, detail in checks:
        print(f"  [{'ok' if ok else 'FAILS'}] {name}" + (f" ({detail})" if detail else ""))
    return sum(not ok for _, ok, _ in checks)


def main() -> int:
    D = analyse()
    OUT_JSON.write_text(json.dumps(D, indent=1) + "\n")
    M = macros(D)
    names = [n for n, _, _ in M]
    assert len(names) == len(set(names))
    lines = ["% Generated by experiments/paper_c/paper_tracks.py; do not edit by hand.",
             "% The three episodes of the track figures (ATL3, Celtic Sea, North Sea) under the final nine-site Stage 3 and Stage 4a",
             "% policies of one seed. Names: \\ptk<Policy><Site><Measure>; Policy: Sthree, Sfoura; Site: Atl, Cel, Ns."]
    lines += [f"\\newcommand{{\\ptk{n}}}{{{v}\\xspace}}" + (f"  % {c}" if c else "") for n, v, c in M]
    tmp = MACROS.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(MACROS)
    for label, _, stage in POLICIES:
        for site, r in D["tracks"].get(label, {}).items():
            print(f"  {stage:8s} {site:11s} steps {r['steps']:3d} ({r['hours']:.1f} h), direct {D['sites'][site]['direct_steps']}, multiple "
                  f"{r['time_multiple']:.2f}, detection {r['detection_pct']:.1f} %, maximum depth {r['max_depth_m']:.0f} m, first detection at step "
                  f"{r['first_detection_step']}" + (f" and {r['first_detection_range_km']:.1f} km" if r["first_detection_step"] else ""))
    failed = statements(D)
    print(f"wrote {OUT_JSON} and {MACROS} ({len(M)} macros); {failed} statement(s) of the text do not hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
