#!/usr/bin/env python3
"""Held-out benchmark of the published search methods of belief_baselines.py (records of benchmark_cur5_extra.py).

Runs paper_bench.analyse() with the new reference strategies added as methods. Space-aware infotaxis is added as a
reference of the paired tests, so every multi-location policy is compared with it exactly as with the spiral: exact
McNemar on capture with Holm over the 20 policies of a scope, paired bootstrap of the time multiple, overtake step.
Writes only numbers_paper_extra_bench.tex (prefix pxb) and output/paper_extra_bench.json; paper_bench.py's own
macros, table and JSON are not touched.

A record enters only when it holds all 900 episodes; extremum seeking and plain infotaxis also need
output/benchmark_cur5_extra/run_all.done (the queue that writes them has finished).
Run from MARLIN3: python experiments/paper_c/paper_extra_bench.py
  --table-only   (6 Dec 2026) only the table, from output/paper_extra_bench.json as stored: no record is read and no
                 macro is rewritten (the All-sites columns and training-path rows of tab:benchmark, meeting of 6 Dec).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_records as R  # noqa: E402
import paper_bench as PB  # noqa: E402
from belief_baselines import koopman_random_search  # noqa: E402

EXTRA = HERE / "output" / "benchmark_cur5_extra"
DONE = EXTRA / "run_all.done"
NEW = {  # name: (macro tag, needs the queue to have finished)
    "infotaxis_sa": ("Sai", False),
    "random_search_20km": ("RandLong", False),
    "extremum_seeking": ("Esc", True),
    "infotaxis": ("Info", True),
    "nested_search": ("Nest", "run_nested.done"),
    "nested_search_profile": ("NestProf", "run_nested.done"),
}
OUT = HERE / "output" / "paper_extra_bench.json"
MACROS = PB.PAPER / "numbers_paper_extra_bench.tex"
TABLE_EXTRA = PB.PAPER / "figures" / "generated" / "paper_bench_table_extra.tex"
SITE_TAG = {"atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "grand_banks": "Gbs", "celtic_sea": "Cel",
            "nw_australia": "Nwa", "north_sea": "Nse", "yellow_sea": "Yse", "persian_gulf": "Pgu"}
SWEEP_W_M = 6000.0           # twice the 3 km capture distance (benchmark_cur5_extra.py, random_search_20km)
SPEED_MS = 1.0               # numbers_paper_design.tex, \dvSpeed
DOMAIN_M = 44000.0           # numbers_paper_design.tex, \dvDomainKm


def complete(name: str) -> bool:
    p = EXTRA / f"{name}__ch6.json"
    need = NEW[name][1]
    marker = DONE if need is True else (EXTRA / need if need else None)
    if not p.exists() or (marker is not None and not marker.exists()):
        return False
    return len(json.loads(p.read_text())["episodes"]) >= len(PB.KEYS)


AVAILABLE = [m for m in NEW if complete(m)]
assert "infotaxis_sa" in AVAILABLE, "the space-aware infotaxis record is incomplete"
_method = R.method
R.method = lambda name: R.load(EXTRA / f"{name}__ch6.json") if name in NEW else _method(name)
PB.METHODS = PB.METHODS + AVAILABLE
REFS = [m for m in ("infotaxis_sa", "infotaxis", "nested_search", "extremum_seeking") if m in AVAILABLE]   # paired references of the policies
PB.PATTERNS = PB.PATTERNS + REFS
for m in AVAILABLE:
    PB.ROW_TAG[m] = NEW[m][0]


def write_table_extra(res: dict) -> None:
    """tab:benchmark with the new rows: paper_bench.write_table_proposal (cells, shading, All-sites columns, training-path
    row names, caption) on the rows of the proposal plus the published methods."""
    rows = [(h, list(r)) for h, r in PB.TABLE_ROWS_PROPOSAL]
    for h, r in rows:
        if h == "Sonar-guided rules":
            r += [(m, n) for m, n in (("extremum_seeking", "Extremum seeking"), ("nested_search", "Nested survey after detection")) if m in AVAILABLE]
    belief = [(m, n) for m, n in (("infotaxis", "Infotaxis"), ("infotaxis_sa", "Space-aware infotaxis")) if m in AVAILABLE]
    rows.insert(len(rows) - 1, ("Belief-based search (given the forecast field and source parameters)", belief))
    PB.TABLE_ROWS = PB.TABLE_ROWS_PROPOSAL = rows
    PB.TABLE = HERE / "output" / "paper_extra_bench_table_long.tex"           # write_table's long form: kept out of the paper
    PB.TABLE_PROPOSAL = TABLE_EXTRA
    PB.write_table_proposal(res, PB.write_table(res))
    t = TABLE_EXTRA.read_text().replace("experiments/paper_c/paper_bench.py (write_table_proposal)", "experiments/paper_c/paper_extra_bench.py (paper_bench.write_table_proposal, new rows)")
    t = t.replace("Cells: the macros of numbers_paper_bench.tex.", "Cells: the macros of numbers_paper_bench.tex and numbers_paper_extra_bench.tex.")
    n = t.count("\n  Success columns are shaded")
    assert n == 1, f"the caption of write_table_proposal has {n} shading sentences: the belief-based sentence has no place"
    t = t.replace("\n  Success columns are shaded", "\n  Belief-based searchers are given the forecast propagation field and the source level and depth.\n  Success columns are shaded")
    TABLE_EXTRA.write_text(t)


def table_only() -> int:
    """6 Dec 2026: --table-only writes paper_bench_table_extra.tex from output/paper_extra_bench.json as stored (the
    analysis of the last full run); no record is read and numbers_paper_extra_bench.tex is not touched."""
    res = json.loads(OUT.read_text())
    assert sorted(res["available"]) == sorted(AVAILABLE), f"stored methods {res['available']} differ from the complete records {AVAILABLE}: run without --table-only"
    write_table_extra(res)
    print("wrote", TABLE_EXTRA, "from", OUT)
    return 0


def main() -> int:
    if "--table-only" in sys.argv[1:]:
        return table_only()
    res = PB.analyse()
    rec, st = res["records"], res["stages"]
    pol = st["pol"]
    assert pol["n"] == 20 and pol["n_final"] == 20, f"expected 20 final multi-location records, found {pol['n']} ({pol['n_final']} final)"
    M: list[tuple[str, str, str]] = []

    def put(name, body, comment=""):
        if body is not None:
            M.append((name, str(body), comment))

    def cell(d):
        lower = d["median_is_lower_bound"]
        t = PB.pct(d["median_multiple"])
        if t == "--":                        # 7 Dec 2026: P_o over successful episodes; none, no time
            return "--"
        return "$" + ("{\\geq}\\," if lower else "") + "\\text{" + t + "}$"

    put("pxbMethods", len(AVAILABLE), "new reference strategies with a complete record")
    scopes = PB.GROUP_SCOPES + [s for s in R.SITES if s != "grand_banks"]   # the Grand Banks group is its one site
    for m in AVAILABLE:
        for sc in scopes:
            d = rec[m]["scopes"][sc]
            T = f"pxb{PB.SCOPE_TAG.get(sc, SITE_TAG.get(sc))}{NEW[m][0]}"
            put(f"{T}Cap", PB.num(d["capture_pct"]), "benchmark capture rate (%)")
            put(f"{T}CapCI", f"{PB.num(d['wilson_lo'])}--{PB.num(d['wilson_hi'])}", "Wilson 95 % interval")
            put(f"{T}Med", PB.pct(d["median_multiple"]), "median oracle time percentage (%)")
            put(f"{T}MedCell", cell(d), "the same for the table; >= marks a lower bound")
            put(f"{T}MedH", PB.num(d["median_steps"] * PB.STEP_S / 3600.0), "median search time (h), uncaptured at 120 h")
            put(f"{T}CapHTwentyFour", PB.num(d["capture_pct_at_h"][24]), "capture rate at 24 h (%)")
            put(f"{T}Det", PB.num(d["steps_with_detection_pct"]), "steps with a detection (%)")
            put(f"{T}NoDetEp", PB.num(d["episodes_without_detection_pct"]), "episodes without any detection (%)")

    # ---- the 20 multi-location policies against space-aware infotaxis
    for sc in PB.GROUP_SCOPES:
        S = PB.SCOPE_TAG[sc]
        d = pol["scopes"][sc]
        for ref in REFS:
            T, a = f"pxb{S}Pol{NEW[ref][0]}", d[f"against_{ref}"]
            put(f"{T}Below", a["n_below_holm"], f"policies with capture below {ref} (exact McNemar, Holm over 20, p < 0.05)")
            put(f"{T}Above", a["n_above_holm"], "policies with capture above")
            put(f"{T}Level", pol["n"] - a["n_below_holm"] - a["n_above_holm"], "policies not distinguished")
            put(f"{T}Faster", a["n_time_below"], "policies with a lower time multiple (bootstrap 95 % interval below zero)")
            put(f"{T}Slower", a["n_time_above"], "policies with a higher time multiple")
            put(f"{T}DiffMin", PB.num(a["capture_diff_points"]["min"]), f"capture difference policy minus {ref}, smallest (points)")
            put(f"{T}DiffMax", PB.num(a["capture_diff_points"]["max"]), "largest")
            put(f"{T}TimeDiffMin", PB.signed_pct(a["time_multiple_diff"]["min"]), "mean paired P_o difference, smallest (points)")
            put(f"{T}TimeDiffMax", PB.signed_pct(a["time_multiple_diff"]["max"]), "largest")
            o = a.get("overtake_of_mean_curve")
            if o and o["hours"] is not None:
                put(f"{T}Cross", PB.num(o["hours"], 0), f"{ref} curve above the mean policy curve from this time on (h)")
            put(f"{T}CrossN", a["n_overtaken"], f"policies whose capture curve the {ref} curve overtakes")
        T = f"pxb{S}Pol"
        put(f"{T}CapMin", PB.num(d["capture_pct"]["min"]), "capture rate over the 20 policies, lowest (%)")
        put(f"{T}CapMax", PB.num(d["capture_pct"]["max"]), "highest")
        put(f"{T}MedMin", PB.pct(d["median_multiple"]["min"]), "median P_o over the 20 policies, lowest (%)")
        put(f"{T}MedMax", PB.pct(d["median_multiple"]["max"]), "highest")
        put(f"{T}DetMin", PB.num(d["steps_with_detection_pct"]["min"], 0), "steps with a detection over the 20 policies, lowest (%)")
        put(f"{T}DetMax", PB.num(d["steps_with_detection_pct"]["max"], 0), "highest")
        sq = [(rec[r]["scopes"][sc]["failed_episodes_squares"] or {}).get("entered_by_limit")
              for r in pol["labels"]]
        sq = [v for v in sq if v is not None]
        if sq:
            put(f"{T}SqMin", PB.num(min(sq), 0), "failed episodes: 3 km squares entered by 120 h, of 225, fewest over policies")
            put(f"{T}SqMax", PB.num(max(sq), 0), "most")
        for m_ in REFS + ["spiral", "crw"]:
            F = rec[m_]["scopes"][sc]["failed_episodes_squares"]
            if F:
                put(f"pxb{S}{PB.ROW_TAG[m_]}Sq", PB.num(F["entered_by_limit"], 0), f"{m_}, failed episodes: squares entered by 120 h, of 225")
        h = d["capture_pct_at_h"][24]
        put(f"{T}CapHTwentyFourMin", PB.num(h["min"]), "capture rate at 24 h over the 20 policies, lowest (%)")
        put(f"{T}CapHTwentyFourMax", PB.num(h["max"]), "highest")

    # deep water, by episode: how often each policy captures sooner than space-aware infotaxis (uncaptured at the limit)
    sai = PB.Rec("infotaxis_sa", R.method("infotaxis_sa"), None, {})
    m = PB.MASK["deep"]
    faster = []
    for lab, r in rec.items():
        if r.get("kind") == "policy" and r.get("arm") in PB.STAGE_ARMS:
            pr = PB.Rec(lab, R.load(r["path"]), None, {})
            faster.append(int(((pr.T < sai.T) & m).sum()))
    assert len(faster) == 20
    put("pxbDeepPolFasterEpMin", min(faster), "deep-water episodes (of 300) captured sooner than by space-aware infotaxis, fewest over policies")
    put("pxbDeepPolFasterEpMax", max(faster), "most")
    put("pxbDeepEp", int(m.sum()), "deep-water episodes")

    # ---- random search against Koopman's law (sweep width twice the capture distance, 44 km domain, 1 m/s)
    for h in (24, 120):
        p = 100.0 * float(koopman_random_search(h * 3600.0, SWEEP_W_M, SPEED_MS, DOMAIN_M ** 2))
        put(f"pxbKoopman{'TwentyFour' if h == 24 else 'Limit'}", PB.num(p, 0), f"Koopman random-search law at {h} h (%)")
    for name, tag in (("random_search", "RandLegs"), ("random_search_20km", "RandLong")):
        if name not in rec:
            continue
        for sc in PB.GROUP_SCOPES:
            d = rec[name]["scopes"][sc]
            T = f"pxb{PB.SCOPE_TAG[sc]}{tag}"
            put(f"{T}KoopTwentyFour", PB.num(d["capture_pct_at_h"][24]), "capture rate at 24 h (%)")
            put(f"{T}KoopLimit", PB.num(d["capture_pct"]), "capture rate at 120 h (%)")

    # ---- tab:benchmark with the new rows (a copy of paper_bench.py's table; its own files are not touched)
    for m in AVAILABLE:                       # the table cells name \pb<scope><tag>Cap and ...MedCell
        for sc in PB.GROUP_SCOPES:
            T = f"{PB.SCOPE_TAG[sc]}{NEW[m][0]}"
            for suf in ("Cap", "MedCell"):
                put(f"pb{T}{suf}", f"\\pxb{T}{suf}", "alias for the table")
    write_table_extra(res)

    lines = ["% generated by experiments/paper_c/paper_extra_bench.py; do not edit",
             f"% published search methods on the held-out benchmark ({', '.join(AVAILABLE)}), and the 20 multi-location",
             "% policies against space-aware infotaxis (paired by episode; Holm over the 20 policies of a scope)"]
    for name, body, comment in M:
        lines.append(rf"\newcommand{{\{name}}}{{{body}\xspace}}" + (f"  % {comment}" if comment else ""))
    MACROS.write_text("\n".join(lines) + "\n")
    keep = {k: v for k, v in res.items() if k not in ("curves",)}
    keep["available"] = AVAILABLE
    keep["deep_policy_faster_episodes"] = faster
    keep["curves"] = {sc: {"methods": {m: res["curves"][sc]["methods"][m] for m in AVAILABLE}} for sc in PB.GROUP_SCOPES}
    OUT.write_text(json.dumps(keep, indent=1, default=lambda o: None))
    for name, body, _ in M:
        print(name, body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
