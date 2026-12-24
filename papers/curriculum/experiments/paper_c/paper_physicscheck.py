#!/usr/bin/env python3
"""Paper C revision of 22 Nov 2026, topic "physicscheck": seabed and solver-grid checks of the benchmark.

Reads only the records pulled from the cluster nodes binky (output/benchmark_cur5_hex/binky/records/, see the README there)
and writes
    output/paper_physicscheck.json                   everything below
    <manuscript>/numbers_paper_physicscheck.tex      the macros (prefix \\ppc, each with \\xspace) and the \\newif flags
No arguments. Re-runnable: every number follows from the records that are complete when it runs; a record that is
still being written is left out, and a comparison is made only when both of its arms are complete.

Records (all on binky; no node record is ever paired with a record of the Mac mini)
  seabed/cur5_s3_seed<S>_final__{handbook,shelf_table,sand_field_both}.json    600 episodes, the six shelf sites
  grid/cur5_s3_seed<S>_final__{standard,dz1p5625_dr25,dz1p5625_dr100}.json     200 episodes, Celtic Sea, North-west Australia
  seabed_deep/cur5_s3_seed45_final__{handbook,shelf_table,sand_field_both}.json 300 episodes, the three deep-water sites
  A seabed set is paired with the handbook record of the same policy; a fine grid with the standard-grid record.

Checks per record (as output/benchmark_cur5_hex/check_records.py): episode count; host binky; sediment table read back
in the workers equals the values in force; no-data default is the clay row in force; solver grid of every solve equals
the grid requested (or the configured one); every episode paired; reference arm as planned (node for a set or a fine
grid, the mini's nominal record for handbook and standard) and, for a node reference, the reference record named in the
header is the handbook or standard record of the same label; sum of n_fallback 0; snr stored at every step. Added here:
exact pairing (tolerance 0, no episode differing in start, source or profile draw) for a node reference.

Definitions
  capture rate        share of the episodes of a site that end in capture (%).
  paired difference   set minus handbook (or fine grid minus standard), same policy, same episodes; exact McNemar test on
                      the discordant episodes (paper_bench.mcnemar_exact), Newcombe interval (paper_bench.newcombe_paired);
                      Holm correction within one seed over the tests of one check (12 site-set pairs; 4 site-grid pairs).
  over seeds          mean over the seeds with both arms complete, 95 % t interval (paper_bench.over_seeds; n >= 2).
  time multiple       steps to capture over the direct-transit steps of the same episode (record of the method `oracle`,
                      the geometry of the start and source; its start range is asserted equal to the node record's to
                      1e-3 m), a failed episode counted at the 865-step limit (paper_bench definition). Statistic: the
                      mean over the episodes of a site of the paired difference of the multiple; the median multiple of
                      each arm is reported beside it (flagged as a lower bound when a failed episode lies at or below it).
  detection share     steps with a signal-to-noise ratio above the 10 dB threshold over all steps (%), as n_detected
                      (benchmark_cur5_physics.py counts snr > 10); at or above 30 dB: snr >= 30, the input ceiling.
  blind captures      captures in episodes without any step above 10 dB, over all captures (%).
  first-step ratio    snr[0], the ratio after the first step. The start position is identical under both grids (asserted
                      from start_m and pos4[0]); the first action follows from the reset observation, which holds the
                      ratio at the start position and so can differ between grids. The first-step comparison therefore
                      uses the episodes in which the stored position after four steps (pos4[1], to 1 m) is identical,
                      and the share of such episodes is reported. "Common prefix": all steps before the first stored
                      position that differs.
  unchanged site      a site at which a seabed set changes no class present (sand_field_both changes sand only): the
                      environment is the handbook one, and every outcome must equal the handbook record (asserted).
The correlated random walk uses no sonar and captures by distance only, so it does not depend on the seabed; its rate
per site is quoted from the Mac mini's record (output/benchmark_cur5/crw__ch6.json) and is never paired with a node record.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import math
import re
import time
from pathlib import Path

import numpy as np

import paper_bench as PB
import paper_records as R

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
OUT_JSON = HERE / "output" / "paper_physicscheck.json"
MACROS = PAPER / "numbers_paper_physicscheck.tex"
NODE = "binky"
REC = HERE / "output" / "benchmark_cur5_hex" / NODE / "records"

LIMIT = R.LIMIT
SEEDS = [42, 43, 44, 45, 46]
DEEP_SEED = 45
SHELF = ["grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
GRID_SITES = ["celtic_sea", "nw_australia"]
DEEP = ["atl3", "ne_pacific", "indian_ocean"]
SETS = ["shelf_table", "sand_field_both"]
GRIDS = {"dz1p5625_dr25": [1.5625, 25.0], "dz1p5625_dr100": [1.5625, 100.0]}
N_EP = 100
DET_DB, CLIP_DB = 10.0, 30.0
MIN_SEEDS_TEXT = 3

SITE_TAG = {"grand_banks": "Grb", "celtic_sea": "Cel", "nw_australia": "Nwa", "north_sea": "Nse", "persian_gulf": "Pgu",
            "yellow_sea": "Yse", "atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind",
            "shelf": "Shelf", "gravel": "Gravel", "highloss": "Hl", "deep": "Deep", "both": "Both"}
SCOPES_SEABED = {**{s: [s] for s in SHELF}, "shelf": SHELF, "gravel": ["celtic_sea", "nw_australia"],
                 "highloss": ["north_sea", "persian_gulf", "yellow_sea"]}
SCOPES_GRID = {**{s: [s] for s in GRID_SITES}, "both": GRID_SITES}
SCOPES_DEEP = {**{s: [s] for s in DEEP}, "deep": DEEP}
TEXT_NAMES = {"grand_banks": "the Grand Banks", "celtic_sea": "the Celtic Sea", "nw_australia": "North-west Australia",
              "north_sea": "the North Sea", "persian_gulf": "the Persian Gulf", "yellow_sea": "the Yellow Sea"}
SET_TAG = {"handbook": "Book", "shelf_table": "Table", "sand_field_both": "Field"}
GRID_TAG = {"dz1p5625_dr25": "FineShort", "dz1p5625_dr100": "FineLong", "standard": "Std"}
PB_SITE = {"grand_banks": "Gb", "celtic_sea": "Cel", "nw_australia": "Nwa", "north_sea": "Ns", "persian_gulf": "Pg",
           "yellow_sea": "Ys", "atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind"}
OUTCOME = ("steps", "success", "reason", "first_detection_step", "n_detected")

# ---- machine comparison (added 22 Nov 2026): node handbook records against the Mac mini's stored nominal records
MINI_REC = R.MM                                            # benchmark_cur5_mismatch/<label>__nominal.json, the paper's record
MINI_SNR = HERE / "output" / "benchmark_cur5_seabed" / "cur5_s3_seed45_final__handbook.json"   # the mini's 24 episodes with snr
MINI_PY = Path(paths.PYTHON)            # the mini's interpreter (logs)
DRAW_COMPUTED = ("realised_mean", "realised_rms")          # draw statistics computed from the fields; the rest are indices, dates, flags
TRACK_TOL_M = 1                                            # pos4 is rounded to 1 m: a last-digit difference can flip one rounding
MACHINE_GROUPS = {"grand_banks": ["grand_banks"], "gravel": ["celtic_sea", "nw_australia"],
                  "highloss": ["north_sea", "persian_gulf", "yellow_sea"]}                      # the shelf groups of paper_records.GROUPS

CLAIMS: list[dict] = []


def claim(text: str, holds: bool, detail: str = "") -> None:
    CLAIMS.append({"claim": text, "holds": bool(holds), "detail": detail})


# ------------------------------------------------------------------------------------------------ records
def read(path: Path) -> dict | None:
    for _ in range(5):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            time.sleep(3.0)
        except FileNotFoundError:
            return None
    return None


def check_record(d: dict, n_want: int, node_ref: bool, ref_name: str | None) -> list[str]:
    """The per-record checks of check_records.py, plus the exact pairing of a node reference. [] = passes."""
    e, why = d["episodes"], []
    if len(e) != n_want:
        why.append(f"{len(e)} of {n_want} episodes")
    if d["host"] != NODE:
        why.append(f"host {d['host']}")
    if d["sediment_readback"]["classes"] != d["sediment_values_in_force"]:
        why.append("sediment read back differs from the values in force")
    if any(v != d["sediment_values_in_force"]["clay"] for v in d["sediment_readback"]["no_data_default"].values()):
        why.append("no-data default is not the clay row in force")
    want = d["pe_grid_requested_m"]
    for site, used in d["pe_grid_used_m_by_site"].items():
        ok = used == [want] if want else all(u in (d["pe_grid_configured"]["default_m"], d["pe_grid_configured"]["shallow_m"]) for u in used)
        if not ok:
            why.append(f"grid used at {site}: {used}")
    pr = d["pairing"]
    if pr["episodes_paired"] != len(e):
        why.append("not every episode is paired")
    if sum(r["n_fallback"] for r in e):
        why.append("fallback solves")
    if any(len(r["snr"]) != r["steps"] for r in e):
        why.append("snr not stored at every step")
    if bool(d["reference_is_node_run"]) != node_ref:
        why.append("reference arm is not the planned one")
    if node_ref:
        if Path(d["reference_record"]).name != ref_name or d.get("reference_host") != d["host"]:
            why.append(f"node reference {Path(d['reference_record']).name} on {d.get('reference_host')}")
        if pr.get("pair_tolerance", None) != 0.0 or pr.get("episodes_not_bit_identical_in_start_source_or_draw", 1) != 0:
            why.append("pairing with the node reference not exact")
    return why


def load_arm(path: Path, n_want: int, node_ref: bool, ref_name: str | None, status: dict) -> dict | None:
    d = read(path)
    key = str(path.relative_to(REC))
    if d is None:
        status[key] = {"state": "absent"}
        return None
    why = check_record(d, n_want, node_ref, ref_name)
    n = len(d["episodes"])
    if n < n_want:
        status[key] = {"state": "incomplete", "episodes": n, "of": n_want}
        return None
    if why:
        status[key] = {"state": "check failed", "episodes": n, "why": why}
        print(f"  CHECK FAILED {key}: {'; '.join(why)}")
        return None
    status[key] = {"state": "complete", "episodes": n, "episodes_with_another_outcome_than_reference": d["pairing"]["episodes_with_another_outcome"],
                   "reference_is_node_run": bool(d["reference_is_node_run"])}
    d["_by"] = {(r["site"], r["episode"]): r for r in d["episodes"]}
    return d


# ------------------------------------------------------------------------------------------------ statistics
def multiple(r: dict, direct: dict) -> float:
    k = (r["site"], r["episode"])
    return (r["steps"] if r["success"] else LIMIT) / direct[k]


def arm_stats(d: dict, keys: list, direct: dict) -> dict:
    rs = [d["_by"][k] for k in keys]
    succ = np.array([r["success"] for r in rs])
    mult = np.array([multiple(r, direct) for r in rs])
    snr = np.concatenate([np.asarray(r["snr"], dtype=float) for r in rs])
    ndet = np.array([r["n_detected"] for r in rs])
    med = float(np.median(mult))
    cap = int(succ.sum())
    return {"n": len(rs), "captured": cap, "capture_pct": 100.0 * cap / len(rs),
            "median_multiple": med, "median_is_lower_bound": bool((~succ & (mult <= med)).any()),
            "mean_multiple": float(mult.mean()),
            "det_pct": 100.0 * float((snr > DET_DB).mean()), "clip_pct": 100.0 * float((snr >= CLIP_DB).mean()),
            "median_snr_db": float(np.median(snr)),
            "blind_capture_pct": (100.0 * float((succ & (ndet == 0)).sum()) / cap) if cap else None,
            "_succ": succ, "_mult": mult}


def paired(a: dict, b: dict) -> dict:
    """a (set or fine grid) against b (handbook or standard) on the same episodes."""
    sa, sb = a["_succ"], b["_succ"]
    a_only, b_only = int((sa & ~sb).sum()), int((sb & ~sa).sum())
    both, neither = int((sa & sb).sum()), int((~sa & ~sb).sum())
    lo, hi = PB.newcombe_paired(both, a_only, b_only, neither)
    dm = a["_mult"] - b["_mult"]
    return {"capture_diff_points": 100.0 * (a_only - b_only) / len(sa), "newcombe_lo": lo, "newcombe_hi": hi,
            "a_only": a_only, "b_only": b_only, "both": both, "neither": neither,
            "mcnemar_p": PB.mcnemar_exact(a_only, b_only), "mean_multiple_diff": float(dm.mean())}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def resolved(o: dict) -> bool:
    return o["n"] >= 2 and o["lo"] is not None and (o["lo"] > 0 or o["hi"] < 0)


def summarise(per_seed: dict, scope: str, arm_names: tuple[str, str]) -> dict:
    """Over the seeds of a comparison, one scope."""
    seeds = sorted(per_seed)
    a, b = arm_names
    rows = [per_seed[s]["scopes"][scope] for s in seeds]
    out = {"seeds": seeds, "n": len(seeds)}
    for arm in (a, b):
        for m in ("capture_pct", "median_multiple", "mean_multiple", "det_pct", "clip_pct", "median_snr_db", "blind_capture_pct"):
            out[f"{arm}_{m}"] = PB.over_seeds([r[arm][m] for r in rows])
        out[f"{arm}_median_is_lower_bound"] = any(r[arm]["median_is_lower_bound"] for r in rows)
    out["capture_diff_points"] = PB.over_seeds([r["pair"]["capture_diff_points"] for r in rows])
    out["mean_multiple_diff"] = PB.over_seeds([r["pair"]["mean_multiple_diff"] for r in rows])
    out["seeds_resolved_mcnemar_holm"] = sum(r["pair"].get("mcnemar_p_holm", 1.0) < PB.ALPHA for r in rows)
    out["capture_resolved"] = resolved(out["capture_diff_points"])
    out["time_resolved"] = resolved(out["mean_multiple_diff"])
    return out


# ------------------------------------------------------------------------------------------------ analysis
def first_apart(a: list, b: list, tol: float) -> int | None:
    """Index of the first stored position (pos4, every fourth step) at which two tracks differ by more than tol (m) in any
    coordinate; None if they never do. A track that ends while equal to the other one so far differs at its end."""
    n = min(len(a), len(b))
    for j in range(n):
        if max(abs(u - v) for u, v in zip(a[j], b[j])) > tol:
            return j
    return None if len(a) == len(b) else n


def compare_episodes(node: dict, mini_by: dict, tol: float) -> list[dict]:
    """Episode by episode, a node record against the Mac mini's record of the same policy. Asserts that each episode is the
    same one: seed, and every profile-draw entry other than the computed statistics, exactly equal; start, source and the
    computed draw statistics within tol (the node's pair tolerance)."""
    out = []
    for k, x in sorted(node["_by"].items()):
        y = mini_by[k]
        assert x["seed"] == y["seed"], k
        dx = {f: v for f, v in x["profile_draw"].items() if f not in DRAW_COMPUTED}
        dy = {f: v for f, v in y["profile_draw"].items() if f not in DRAW_COMPUTED}
        assert dx == dy, ("profile draw (date, index, member) differs", k)
        assert set(x["profile_draw"]) == set(y["profile_draw"]), k
        g_pos = max(abs(u - v) for f in ("start_m", "source_m") for u, v in zip(x[f], y[f]))
        g_draw = max([abs(x["profile_draw"][f] - y["profile_draw"][f]) for f in DRAW_COMPUTED if f in x["profile_draw"]], default=0.0)
        assert len(x["start_m"]) == len(y["start_m"]) == 3 and g_pos <= tol and g_draw <= tol, (k, g_pos, g_draw)
        j = first_apart(x["pos4"], y["pos4"], TRACK_TOL_M)
        other = any(x[f] != y[f] for f in OUTCOME)
        out.append({"site": k[0], "episode": k[1],
                    "start_bit": x["start_m"] == y["start_m"], "source_bit": x["source_m"] == y["source_m"],
                    "draw_bit": x["profile_draw"] == y["profile_draw"], "gap_pos_m": g_pos, "gap_draw": g_draw,
                    "outcome_differs": other, "capture_differs": x["success"] != y["success"],
                    "capture_step_differs": bool(x["success"] and y["success"] and x["steps"] != y["steps"]),
                    "track_exact": x["pos4"] == y["pos4"], "apart_index": j,
                    "node_success": bool(x["success"]), "mini_success": bool(y["success"])})
    return out


def summarise_machine(eps: list[dict]) -> dict:
    n = len(eps)
    apart = [e for e in eps if e["apart_index"] is not None]
    steps = np.asarray([4 * e["apart_index"] for e in apart], dtype=float)   # pos4[j] is the position after 4 j steps
    exact = [e for e in eps if e["start_bit"] and e["source_bit"] and e["draw_bit"]]
    inexact = [e for e in eps if not (e["start_bit"] and e["source_bit"] and e["draw_bit"])]
    return {
        "episodes": n,
        "outcome_differs": sum(e["outcome_differs"] for e in eps),
        "capture_differs": sum(e["capture_differs"] for e in eps),
        "capture_step_differs_both_captured": sum(e["capture_step_differs"] for e in eps),
        "outcome_differs_in_other_fields_only": sum(e["outcome_differs"] and not e["capture_differs"] and not e["capture_step_differs"] for e in eps),
        "tracks_identical_exact": sum(e["track_exact"] for e in eps),
        "tracks_identical_within_1m": sum(e["apart_index"] is None for e in eps),
        "tracks_apart": len(apart),
        "outcome_differs_with_tracks_within_1m": sum(e["outcome_differs"] and e["apart_index"] is None for e in eps),
        "apart_first_stored_step": {"n": len(apart), "median": float(np.median(steps)) if len(steps) else None,
                                    "min": float(steps.min()) if len(steps) else None, "max": float(steps.max()) if len(steps) else None,
                                    "note": "step 4 j of the first stored position (pos4[j]) more than 1 m apart; the tracks part at a step in (4 j - 4, 4 j]"},
        "start_bit_identical": sum(e["start_bit"] for e in eps),
        "source_bit_identical": sum(e["source_bit"] for e in eps),
        "start_and_source_bit_identical": sum(e["start_bit"] and e["source_bit"] for e in eps),
        "draw_bit_identical": sum(e["draw_bit"] for e in eps),
        "dates_indices_members_identical": n,                                  # asserted in compare_episodes
        "start_source_and_draw_bit_identical": len(exact),
        "largest_difference_start_source_m": max(e["gap_pos_m"] for e in eps),
        "largest_difference_draw_statistics": max(e["gap_draw"] for e in eps),
        "among_bit_identical_inputs": {"episodes": len(exact), "tracks_apart": sum(e["apart_index"] is not None for e in exact),
                                       "outcome_differs": sum(e["outcome_differs"] for e in exact)},
        "among_inputs_not_bit_identical": {"episodes": len(inexact), "tracks_apart": sum(e["apart_index"] is not None for e in inexact),
                                           "outcome_differs": sum(e["outcome_differs"] for e in inexact)},
    }


def snr_subset(node45: dict) -> dict | None:
    """The mini's 24-episode handbook record (benchmark_cur5_physics.py on the mini, snr at every step) against the node's
    handbook record of the same policy. snr is stored rounded to 0.01 dB in both, so 'identical' means equal at 0.01 dB."""
    ms = read(MINI_SNR)
    if ms is None or node45 is None:
        return None
    assert "host" not in ms and ms["label"] == node45["label"] and ms["sediment_set"] == "handbook" and ms["pe_grid_requested_m"] is None
    mini_nom = read(MINI_REC / f"{ms['label']}__nominal.json")
    nb = {(r["site"], r["episode"]): r for r in mini_nom["episodes"]}
    same_machine_bit = sum(all(r[f] == nb[(r["site"], r["episode"])][f] for f in ("seed", "start_m", "source_m", "profile_draw", "pos4") + OUTCOME)
                           for r in ms["episodes"])
    rows = []
    for r in ms["episodes"]:
        k = (r["site"], r["episode"])
        x = node45["_by"][k]
        a, b = np.asarray(r["snr"], dtype=float), np.asarray(x["snr"], dtype=float)
        n = min(len(a), len(b))
        dif = np.flatnonzero(a[:n] != b[:n])
        first = int(dif[0]) + 1 if len(dif) else None                       # 1-based step
        j = first_apart(r["pos4"], x["pos4"], TRACK_TOL_M)
        rows.append({"site": k[0], "episode": k[1], "step1_identical": bool(a[0] == b[0]), "step1_abs_diff_db": float(abs(a[0] - b[0])),
                     "steps_with_another_snr": int(len(dif)), "first_snr_difference_step": first,
                     "abs_diff_at_first_difference_db": float(abs(a[first - 1] - b[first - 1])) if first else None,
                     "max_abs_diff_db": float(np.abs(a[:n] - b[:n]).max()), "track_within_1m": j is None,
                     "apart_first_stored_step": 4 * j if j is not None else None,
                     "start_source_draw_bit_identical": r["start_m"] == x["start_m"] and r["source_m"] == x["source_m"] and r["profile_draw"] == x["profile_draw"]})
    same = [r for r in rows if r["track_within_1m"] and r["steps_with_another_snr"]]
    apart = [r for r in rows if not r["track_within_1m"]]
    fs = [r["first_snr_difference_step"] for r in rows if r["first_snr_difference_step"]]
    return {"record_mini": str(MINI_SNR.relative_to(HERE)), "record_node": f"seabed/{node45['label']}__handbook.json",
            "episodes": len(rows), "mini_rerun_bit_identical_to_mini_nominal": same_machine_bit,
            "first_step_snr_identical": sum(r["step1_identical"] for r in rows),
            "first_step_snr_max_abs_diff_db": max(r["step1_abs_diff_db"] for r in rows),
            "episodes_with_another_snr": sum(1 for r in rows if r["steps_with_another_snr"]),
            "episodes_another_snr_on_tracks_within_1m": len(same),
            "max_abs_diff_on_tracks_within_1m_db": max([r["max_abs_diff_db"] for r in same], default=0.0),
            "episodes_tracks_apart": len(apart),
            "first_snr_difference_step": {"median": float(np.median(fs)) if fs else None, "min": min(fs, default=None), "max": max(fs, default=None)},
            "note": "snr[0] is the ratio after the first step; snr is stored rounded to 0.01 dB; the mini's nominal records store no snr, action or observation",
            "rows": rows}


def environment_mini() -> dict:
    """The Mac mini's interpreter as found when this script runs (not stored in the mini's records)."""
    import subprocess
    code = ("import json,platform;from importlib import metadata as m;import numpy as np;import torch;"
            "c=np.show_config(mode='dicts')['Build Dependencies'];"
            "print(json.dumps({'machine':platform.machine(),'python':platform.python_version(),'platform':platform.platform(),"
            "'packages':{p:m.version(p) for p in ('numpy','numba','torch','stable-baselines3','gymnasium','pyram','scipy')},"
            "'numpy_blas':c['blas']['name'],'numpy_lapack':c['lapack']['name'],"
            "'torch_blas':[s.split('=')[1] for s in torch.__config__.show().replace(',', ' ').split() if s.startswith('BLAS_INFO=')]}))")
    try:
        p = subprocess.run([str(MINI_PY), "-c", code], capture_output=True, text=True, timeout=120)
        return {"queried_at_analysis_time": True, "interpreter": str(MINI_PY), **json.loads(p.stdout.strip().splitlines()[-1])}
    except Exception as exc:                                                  # noqa: BLE001
        return {"queried_at_analysis_time": False, "error": repr(exc)}


def machine_vs_mini(hbs: dict, dh: dict | None) -> dict:
    """The node's handbook records against the Mac mini's stored nominal records of the same policies and episodes."""
    eps, per_seed, heads = [], {}, []
    for seed, hb in sorted(hbs.items()):
        mini = read(MINI_REC / Path(hb["reference_record"]).name)
        assert mini is not None and "host" not in mini and Path(mini["model"]).name == Path(hb["model"]).name
        mb = {(r["site"], r["episode"]): r for r in mini["episodes"]}
        assert set(hb["_by"]) <= set(mb)
        e = compare_episodes(hb, mb, hb["pair_tolerance"])
        assert sum(x["outcome_differs"] for x in e) == hb["pairing"]["episodes_with_another_outcome"], seed
        eps += e
        caps = {}
        for g, sites in {**MACHINE_GROUPS, "shelf": SHELF}.items():
            sub = [x for x in e if x["site"] in sites]
            caps[g] = {"node": 100.0 * sum(x["node_success"] for x in sub) / len(sub), "mini": 100.0 * sum(x["mini_success"] for x in sub) / len(sub),
                       "episodes": len(sub)}
        per_seed[seed] = caps
        heads.append({f: hb[f] for f in ("host", "machine", "python", "packages", "thread_env")})
    assert all(h == heads[0] for h in heads), "the node records differ in host, python or packages"
    groups = {}
    for g in [*MACHINE_GROUPS, "shelf"]:
        node = PB.over_seeds([per_seed[s][g]["node"] for s in sorted(per_seed)])
        mini = PB.over_seeds([per_seed[s][g]["mini"] for s in sorted(per_seed)])
        groups[g] = {"node": node, "mini": mini, "diff_of_means_points": node["mean"] - mini["mean"],
                     "per_seed_diff_points": [per_seed[s][g]["node"] - per_seed[s][g]["mini"] for s in sorted(per_seed)]}
    out = {"seeds": sorted(per_seed), "shelf": summarise_machine(eps), "capture_by_group": groups,
           "largest_abs_group_diff_of_means_points": max(abs(groups[g]["diff_of_means_points"]) for g in MACHINE_GROUPS),
           "largest_abs_group_diff_one_seed_points": max(abs(v) for g in MACHINE_GROUPS for v in groups[g]["per_seed_diff_points"]),
           "snr_subset": snr_subset(hbs.get(45)),
           "node_environment_from_headers": heads[0] if heads else None,
           "mini_record_header_keys": sorted(k for k in read(MINI_REC / f"cur5_s3_seed{sorted(per_seed)[0]}_final__nominal.json") if k != "episodes") if per_seed else None,
           "mini_environment": environment_mini(),
           "per_step_data_in_both": "pos4 (every fourth position, rounded to 1 m) and the outcome fields; the mini's nominal records store no snr, action or observation"}
    if dh is not None:                                                           # the deep-water handbook record, one policy
        mini = read(MINI_REC / Path(dh["reference_record"]).name)
        e = compare_episodes(dh, {(r["site"], r["episode"]): r for r in mini["episodes"]}, dh["pair_tolerance"])
        assert sum(x["outcome_differs"] for x in e) == dh["pairing"]["episodes_with_another_outcome"]
        out["deep_seed45"] = {**summarise_machine(e), "capture_node_pct": 100.0 * sum(x["node_success"] for x in e) / len(e),
                              "capture_mini_pct": 100.0 * sum(x["mini_success"] for x in e) / len(e)}
    return out


def seabed_env(d: dict, site: str) -> list:
    return sorted((tuple(x["categories"]), x["ratio"], x["density"], x["attenuation"], round(x["share_pct"], 6)) for x in d["seabed_by_site"][site])


def analyse() -> dict:
    status: dict = {}
    direct_rec = R.method("oracle")
    direct = {k: float(r["steps"]) for k, r in direct_rec.items()}
    geom = {k: float(r["start_range_m"]) for k, r in direct_rec.items()}

    def geom_ok(d: dict) -> None:
        bad = [k for k, r in d["_by"].items() if abs(r["start_range_m"] - geom[k]) > 1e-3]
        assert not bad, f"start range differs from the direct-transit record: {bad[:3]}"

    # ---- seabed, six shelf sites
    seabed: dict = {st: {"per_seed": {}} for st in SETS}
    machine: dict = {"records": {}}
    hbs: dict = {}                                               # complete handbook records by seed, for the machine comparison
    unchanged_checks = []
    for seed in SEEDS:
        lab = f"cur5_s3_seed{seed}_final"
        hb = load_arm(REC / "seabed" / f"{lab}__handbook.json", 600, False, None, status)
        if hb is None:
            continue
        geom_ok(hb)
        hbs[seed] = hb
        machine["records"][f"seabed/{lab}__handbook"] = {"episodes": len(hb["episodes"]), "another_outcome": hb["pairing"]["episodes_with_another_outcome"]}
        for st in SETS:
            d = load_arm(REC / "seabed" / f"{lab}__{st}.json", 600, True, f"{lab}__handbook.json", status)
            if d is None:
                continue
            geom_ok(d)
            assert set(d["_by"]) == set(hb["_by"])
            row = {"scopes": {}, "unchanged_sites": []}
            for site in SHELF:
                if seabed_env(d, site) == seabed_env(hb, site):
                    row["unchanged_sites"].append(site)
                    keys = [k for k in hb["_by"] if k[0] == site]
                    same = all(all(d["_by"][k][f] == hb["_by"][k][f] for f in OUTCOME) and d["_by"][k]["snr"] == hb["_by"][k]["snr"] for k in keys)
                    unchanged_checks.append((seed, st, site, same))
                    assert same, f"{lab} {st} {site}: the set changes no class here, yet an episode differs from handbook"
            for sc, sites in SCOPES_SEABED.items():
                keys = sorted(k for k in hb["_by"] if k[0] in sites)
                a, b = arm_stats(d, keys, direct), arm_stats(hb, keys, direct)
                row["scopes"][sc] = {st: a, "handbook": b, "pair": paired(a, b)}
            seabed[st]["per_seed"][seed] = row
    # Holm within a seed over the 12 site-set tests
    for seed in SEEDS:
        tests = [(st, site) for st in SETS for site in SHELF if seed in seabed[st]["per_seed"]]
        if not tests:
            continue
        adj = PB.holm([seabed[st]["per_seed"][seed]["scopes"][site]["pair"]["mcnemar_p"] for st, site in tests])
        for (st, site), p in zip(tests, adj):
            seabed[st]["per_seed"][seed]["scopes"][site]["pair"]["mcnemar_p_holm"] = p
            seabed[st]["per_seed"][seed]["scopes"][site]["pair"]["holm_family"] = len(tests)
    # the text and the macros use the seeds on which handbook and both sets are complete (one handbook arm for both sets)
    joint = sorted(set.intersection(*(set(seabed[st]["per_seed"]) for st in SETS)))
    for st in SETS:
        ps = seabed[st]["per_seed"]
        seabed[st]["seeds_own"] = sorted(ps)
        seabed[st]["over_seeds_own"] = {sc: summarise(ps, sc, (st, "handbook")) for sc in SCOPES_SEABED} if ps else {}
        pj = {s: ps[s] for s in joint}
        seabed[st]["seeds"] = joint
        seabed[st]["n"] = len(joint)
        seabed[st]["unchanged_sites"] = sorted({s for r in ps.values() for s in r["unchanged_sites"]})
        seabed[st]["over_seeds"] = {sc: summarise(pj, sc, (st, "handbook")) for sc in SCOPES_SEABED} if pj else {}

    # ---- grid, Celtic Sea and North-west Australia
    grid: dict = {g: {"per_seed": {}} for g in GRIDS}
    for seed in SEEDS:
        lab = f"cur5_s3_seed{seed}_final"
        sd = load_arm(REC / "grid" / f"{lab}__standard.json", 200, False, None, status)
        if sd is None:
            continue
        geom_ok(sd)
        machine["records"][f"grid/{lab}__standard"] = {"episodes": len(sd["episodes"]), "another_outcome": sd["pairing"]["episodes_with_another_outcome"]}
        hbp = REC / "seabed" / f"{lab}__handbook.json"          # the same environment twice on the node (check_records.py)
        hb = read(hbp)
        if hb is not None and len(hb["episodes"]) == 600:
            b = {(r["site"], r["episode"]): r for r in hb["episodes"]}
            diff = [k for k in sd["_by"] if any(sd["_by"][k][f] != b[k][f] for f in OUTCOME) or sd["_by"][k]["snr"] != b[k]["snr"] or sd["_by"][k]["pos4"] != b[k]["pos4"]]
            machine.setdefault("same_environment_twice", {})[lab] = {"episodes": len(sd["_by"]), "differ": len(diff)}
        for g, cell in GRIDS.items():
            d = load_arm(REC / "grid" / f"{lab}__{g}.json", 200, True, f"{lab}__standard.json", status)
            if d is None:
                continue
            geom_ok(d)
            assert d["pe_grid_requested_m"] == cell and all(u == [cell] for u in d["pe_grid_used_m_by_site"].values())
            assert set(d["_by"]) == set(sd["_by"])
            row = {"scopes": {}, "first_step": {}}
            for sc, sites in SCOPES_GRID.items():
                keys = sorted(k for k in sd["_by"] if k[0] in sites)
                a, b = arm_stats(d, keys, direct), arm_stats(sd, keys, direct)
                row["scopes"][sc] = {g: a, "standard": b, "pair": paired(a, b)}
                first, prefix, same4, track_same = [], [], 0, 0
                for k in keys:
                    x, y = d["_by"][k], sd["_by"][k]
                    assert x["start_m"] == y["start_m"] and x["pos4"][0] == y["pos4"][0] == [round(v) for v in x["start_m"]], (g, k)
                    if len(x["pos4"]) > 1 and len(y["pos4"]) > 1 and x["pos4"][1] == y["pos4"][1]:
                        same4 += 1
                        first.append(x["snr"][0] - y["snr"][0])
                    j = 0
                    while j < min(len(x["pos4"]), len(y["pos4"])) and x["pos4"][j] == y["pos4"][j]:
                        j += 1
                    n_steps = min(4 * (j - 1), len(x["snr"]), len(y["snr"]))   # steps whose end position is bracketed by identical stored ones
                    prefix.extend(np.asarray(x["snr"][:n_steps]) - np.asarray(y["snr"][:n_steps]))
                    track_same += x["pos4"] == y["pos4"]
                f, p = np.asarray(first, dtype=float), np.asarray(prefix, dtype=float)
                row["first_step"][sc] = {
                    "episodes": len(keys), "same_position_after_four_steps": same4, "tracks_identical": track_same,
                    "first_step_n": len(f), "first_step_rms_db": float(np.sqrt(np.mean(f ** 2))) if len(f) else None,
                    "first_step_mean_db": float(f.mean()) if len(f) else None,
                    "first_step_max_abs_db": float(np.abs(f).max()) if len(f) else None,
                    "prefix_steps": len(p), "prefix_rms_db": float(np.sqrt(np.mean(p ** 2))) if len(p) else None,
                    "prefix_max_abs_db": float(np.abs(p).max()) if len(p) else None, "_first": f.tolist(), "_prefix": p.tolist()}
            grid[g]["per_seed"][seed] = row
    for seed in SEEDS:
        tests = [(g, site) for g in GRIDS for site in GRID_SITES if seed in grid[g]["per_seed"]]
        if not tests:
            continue
        adj = PB.holm([grid[g]["per_seed"][seed]["scopes"][site]["pair"]["mcnemar_p"] for g, site in tests])
        for (g, site), p in zip(tests, adj):
            grid[g]["per_seed"][seed]["scopes"][site]["pair"]["mcnemar_p_holm"] = p
            grid[g]["per_seed"][seed]["scopes"][site]["pair"]["holm_family"] = len(tests)
    for g in GRIDS:
        ps = grid[g]["per_seed"]
        grid[g]["seeds"], grid[g]["n"] = sorted(ps), len(ps)
        grid[g]["over_seeds"] = {sc: summarise(ps, sc, (g, "standard")) for sc in SCOPES_GRID} if ps else {}
        fs = {}
        for sc in SCOPES_GRID:
            f = np.asarray([v for r in ps.values() for v in r["first_step"][sc]["_first"]], dtype=float)
            p = np.asarray([v for r in ps.values() for v in r["first_step"][sc]["_prefix"]], dtype=float)
            ep = sum(r["first_step"][sc]["episodes"] for r in ps.values())
            fs[sc] = {"episodes": ep, "first_step_n": len(f),
                      "same_position_after_four_steps_pct": 100.0 * len(f) / ep if ep else None,
                      "tracks_identical": sum(r["first_step"][sc]["tracks_identical"] for r in ps.values()),
                      "first_step_rms_db": float(np.sqrt(np.mean(f ** 2))) if len(f) else None,
                      "first_step_mean_db": float(f.mean()) if len(f) else None,
                      "first_step_median_abs_db": float(np.median(np.abs(f))) if len(f) else None,
                      "first_step_max_abs_db": float(np.abs(f).max()) if len(f) else None,
                      "prefix_steps": len(p), "prefix_rms_db": float(np.sqrt(np.mean(p ** 2))) if len(p) else None,
                      "prefix_max_abs_db": float(np.abs(p).max()) if len(p) else None}
        grid[g]["first_step_all_seeds"] = fs

    # ---- deep-water control, one policy
    deep: dict = {"seed": DEEP_SEED, "sets": {}}
    lab = f"cur5_s3_seed{DEEP_SEED}_final"
    dh = load_arm(REC / "seabed_deep" / f"{lab}__handbook.json", 300, False, None, status)
    if dh is not None:
        geom_ok(dh)
        machine["records"][f"seabed_deep/{lab}__handbook"] = {"episodes": len(dh["episodes"]), "another_outcome": dh["pairing"]["episodes_with_another_outcome"]}
        for st in SETS:
            d = load_arm(REC / "seabed_deep" / f"{lab}__{st}.json", 300, True, f"{lab}__handbook.json", status)
            if d is None:
                continue
            geom_ok(d)
            deep["sets"][st] = {}
            for sc, sites in SCOPES_DEEP.items():
                keys = sorted(k for k in dh["_by"] if k[0] in sites)
                a, b = arm_stats(d, keys, direct), arm_stats(dh, keys, direct)
                deep["sets"][st][sc] = {st: a, "handbook": b, "pair": paired(a, b)}
            deep["sets"][st]["unchanged_sites"] = [s for s in DEEP if seabed_env(d, s) == seabed_env(dh, s)]
    deep["complete"] = sorted(deep["sets"])

    # ---- the walk, from the Mac mini's record (reference only)
    crw = R.method("crw")
    walk = {s: 100.0 * sum(crw[(s, i)]["success"] for i in range(N_EP)) / N_EP for s in SHELF + DEEP}
    walk["shelf"] = float(np.mean([walk[s] for s in SHELF]))
    walk["gravel"] = float(np.mean([walk[s] for s in ("celtic_sea", "nw_australia")]))
    walk["highloss"] = float(np.mean([walk[s] for s in ("north_sea", "persian_gulf", "yellow_sea")]))

    # ---- machine effect
    hbrecs = {k: v for k, v in machine["records"].items() if k.startswith("seabed/")}
    machine["handbook_records"] = len(hbrecs)
    machine["handbook_episodes"] = sum(v["episodes"] for v in hbrecs.values())
    machine["handbook_another_outcome"] = sum(v["another_outcome"] for v in hbrecs.values())
    machine["all_reference_records_episodes"] = sum(v["episodes"] for v in machine["records"].values())
    machine["all_reference_records_another_outcome"] = sum(v["another_outcome"] for v in machine["records"].values())
    machine["node_vs_mini"] = machine_vs_mini(hbs, dh) if hbs else None
    if hbs:
        assert machine["node_vs_mini"]["shelf"]["episodes"] == machine["handbook_episodes"]
        assert machine["node_vs_mini"]["shelf"]["outcome_differs"] == machine["handbook_another_outcome"]

    return {"node": NODE, "status": status, "seabed": seabed, "grid": grid, "deep": deep, "walk_mini_record": walk,
            "machine": machine, "unchanged_checks": unchanged_checks}


# ------------------------------------------------------------------------------------------------ statements
def statements(res: dict) -> None:
    sb, gr = res["seabed"], res["grid"]
    for st in SETS:
        n = sb[st]["n"]
        if not n:
            claim(f"seabed {st}: no comparison complete", False, "")
            continue
        o = sb[st]["over_seeds"]
        g = o["grand_banks"]
        c = g["capture_diff_points"]
        claim(f"seabed {st}, Grand Banks: capture lower than with handbook values ({n} seeds)",
              (c["hi"] < 0) if n >= 2 else (c["mean"] < 0),
              f"{c['mean']:+.1f} points" + (f" [{c['lo']:+.1f}, {c['hi']:+.1f}]" if n >= 2 else ""))
        claim(f"seabed {st}, Grand Banks: detection share lower than with handbook values ({n} seeds)",
              g[f"{st}_det_pct"]["mean"] < g["handbook_det_pct"]["mean"],
              f"{g['handbook_det_pct']['mean']:.1f} -> {g[f'{st}_det_pct']['mean']:.1f} %")
        claim(f"seabed {st}, Grand Banks: search slower (mean paired difference of the time multiple > 0, {n} seeds)",
              (g["mean_multiple_diff"]["lo"] > 0) if n >= 2 else g["mean_multiple_diff"]["mean"] > 0,
              f"{g['mean_multiple_diff']['mean']:+.2f}")
        for site in SHELF[1:]:
            c = o[site]["capture_diff_points"]
            claim(f"seabed {st}, {R.SITE_NAMES[site]}: capture change not resolved ({n} seeds)",
                  not o[site]["capture_resolved"], f"{c['mean']:+.1f} points" + (f" [{c['lo']:+.1f}, {c['hi']:+.1f}]" if n >= 2 else ""))
        un = sb[st]["unchanged_sites"]
        claim(f"seabed {st}: sites with no class changed give outcomes identical to handbook ({', '.join(un) or 'none'})", True, "asserted")
    for g in GRIDS:
        n = gr[g]["n"]
        if not n:
            claim(f"grid {g}: no comparison complete", False, "")
            continue
        for site in GRID_SITES:
            c = gr[g]["over_seeds"][site]["capture_diff_points"]
            claim(f"grid {g}, {R.SITE_NAMES[site]}: capture change not resolved ({n} seeds)", not gr[g]["over_seeds"][site]["capture_resolved"],
                  f"{c['mean']:+.1f} points")
        f = gr[g]["first_step_all_seeds"]["both"]
        claim(f"grid {g}: policy tracks differ between grids", f["tracks_identical"] < f["episodes"],
              f"{f['tracks_identical']} of {f['episodes']} tracks identical")
    m = res["machine"]
    claim("machine: handbook outcome on the node differs from the mini's record in under 5 % of episodes",
          m["handbook_episodes"] > 0 and m["handbook_another_outcome"] < 0.05 * m["handbook_episodes"],
          f"{m['handbook_another_outcome']} of {m['handbook_episodes']}")
    for lab, v in m.get("same_environment_twice", {}).items():
        claim(f"the same environment twice on the node agrees step for step ({lab})", v["differ"] == 0, f"{v['differ']} of {v['episodes']} differ")
    # the walk rates quoted from paper_bench macros must equal the record
    pbf = PAPER / "numbers_paper_bench.tex"
    if pbf.exists():
        txt = pbf.read_text()
        for s in SHELF:
            mm = re.search(r"\\newcommand\{\\pb" + PB_SITE[s] + r"CrwCap\}\{([0-9.]+)\\xspace\}", txt)
            claim(f"walk capture at {R.SITE_NAMES[s]} equals \\pb{PB_SITE[s]}CrwCap", bool(mm) and abs(float(mm.group(1)) - res["walk_mini_record"][s]) < 0.05,
                  f"{res['walk_mini_record'][s]:.1f} %")


# ------------------------------------------------------------------------------------------------ macros
def write_macros(res: dict) -> int:
    M: list[tuple[str, str, str]] = []
    F: dict[str, bool] = {}
    num, signed, words = PB.num, PB.signed, PB.words

    def put(name, body, comment=""):
        if body is None:
            return
        assert re.fullmatch(r"[A-Za-z]+", name), name
        M.append((name, str(body), comment))

    def tn(v, nd=1):
        try:
            return num(v, nd)
        except (ValueError, TypeError):
            return None

    def ts(v, nd=1):
        return None if v is None else signed(v, nd)

    def iv(lo: float, hi: float, nd: int = 1) -> tuple[str, str, int]:
        """A signed interval for the page. Whether it excludes zero is decided from the unrounded bounds (as resolved());
        if the bound nearer zero of an interval that excludes zero would print as 0.0 or -0.0, both bounds get more
        decimals (two, or as many as needed) so that the page shows what the flag says. A zero-width interval at zero and
        an interval that includes zero print at nd decimals, as before."""
        # 22 Nov 2026 (seventh review): only the bound nearer zero gets the extra decimals; the other keeps nd.
        k = nd
        if lo > 0 or hi < 0:
            near = lo if lo > 0 else hi
            while float(f"{near:.{k}f}") == 0:
                k += 1
        kl, kh = (k, nd) if lo > 0 else (nd, k) if hi < 0 else (nd, nd)
        return signed(lo, kl), signed(hi, kh), k

    def over(prefix: str, o: dict, nd: int, comment: str, sign: bool = False):
        f = ts if sign else tn
        put(prefix, f(o["mean"], nd), comment + ", mean over seeds")
        if o["n"] >= 2 and sign:
            lo_t, hi_t, k = iv(o["lo"], o["hi"], nd)
            put(prefix + "Lo", lo_t, "95 % t interval over seeds, lower" + (f" ({k} decimals: excludes zero, would print as zero at {nd})" if k != nd else ""))
            put(prefix + "Hi", hi_t, "upper")
        elif o["n"] >= 2:
            put(prefix + "Lo", f(o["lo"], nd), "95 % t interval over seeds, lower")
            put(prefix + "Hi", f(o["hi"], nd), "upper")
        put(prefix + "Min", f(o["min"], nd), "lowest seed")
        put(prefix + "Max", f(o["max"], nd), "highest seed")

    sb, gr, dp, m = res["seabed"], res["grid"], res["deep"], res["machine"]
    # every flag exists whatever the records (an undefined \if inside a skipped branch would unbalance \fi): false first
    for T in [SET_TAG[s] for s in SETS]:
        for x in ("Any", "Three", "Five", "OtherNoneResolved", "HasUnchanged"):
            F[f"{T}{x}"] = False
        for S in [SITE_TAG[s] for s in SCOPES_SEABED]:
            for x in ("CapResolved", "CapLower", "TimeResolved", "Slower", "MedLowerBound"):
                F[f"{T}{S}{x}"] = False
        for S in [SITE_TAG[s] for s in SCOPES_DEEP]:
            F[f"Deep{T}{S}CapResolved"] = False
    for x in ("SeabedThree", "SeabedFive", "GrbBothLower", "GrbDetLower", "OtherNoneResolved", "TableGravelClipLower", "DeepAny", "DeepDone", "MachineAny",
              "MachineStepZeroSame", "MachineInputsExactDepart"):
        F[x] = False
    for T in [GRID_TAG[g] for g in GRIDS]:
        for x in ("Any", "Three", "Five"):
            F[f"{T}{x}"] = False
        for S in [SITE_TAG[s] for s in SCOPES_GRID]:
            for x in ("CapResolved", "CapLower", "TimeResolved", "TracksDiffer"):
                F[f"{T}{S}{x}"] = False
    put("DetDb",num(DET_DB, 0), "detection threshold (dB)")
    put("ClipDb", num(CLIP_DB, 0), "input ceiling of the signal-to-noise ratio (dB)")
    put("ShelfEpisodes", N_EP * len(SHELF), "episodes per seabed record (six shelf sites)")
    put("GridEpisodes", N_EP * len(GRID_SITES), "episodes per grid record (two sites)")
    put("SiteEpisodes", N_EP, "episodes per site")
    # ---- seabed
    for st in SETS:
        T, n = SET_TAG[st], sb[st]["n"]
        put(f"{T}N", n, f"seeds with both the {st} and the handbook record complete")
        put(f"{T}NWord", words(n), "the same, as a word")
        F[f"{T}Any"] = n >= 1
        F[f"{T}Three"] = n >= MIN_SEEDS_TEXT
        F[f"{T}Five"] = n == len(SEEDS)
        if not n:
            continue
        for sc in SCOPES_SEABED:
            o, S = sb[st]["over_seeds"][sc], SITE_TAG[sc]
            over(f"{T}{S}Cap", o[f"{st}_capture_pct"], 1, f"{st}, {sc}: capture rate (%)")
            over(f"{T}{S}BookCap", o["handbook_capture_pct"], 1, f"handbook arm of the same seeds, {sc}: capture rate (%)")
            over(f"{T}{S}CapDiff", o["capture_diff_points"], 1, f"{st} minus handbook, {sc}: capture (points)", sign=True)
            if o["n"] >= 2:
                lo_t, hi_t, _ = iv(o["capture_diff_points"]["lo"], o["capture_diff_points"]["hi"])
                put(f"{T}{S}CapDiffCI", f"{lo_t} to {hi_t}", "the interval for a table")
            over(f"{T}{S}MultDiff", o["mean_multiple_diff"], 2, f"{st} minus handbook, {sc}: mean paired difference of the time multiple", sign=True)
            over(f"{T}{S}Med", o[f"{st}_median_multiple"], 1, f"{st}, {sc}: median time multiple")
            over(f"{T}{S}BookMed", o["handbook_median_multiple"], 1, f"handbook, {sc}: median time multiple")
            for arm, A in ((st, ""), ("handbook", "Book")):
                for key, Mn in (("det_pct", "Det"), ("clip_pct", "Clip"), ("blind_capture_pct", "Blind"), ("median_snr_db", "SnrMed")):
                    if o[f"{arm}_{key}"]["n"]:
                        put(f"{T}{S}{A}{Mn}", tn(o[f"{arm}_{key}"]["mean"], 1),
                            f"{arm}, {sc}: " + {"det_pct": "steps above the threshold (%)", "clip_pct": "steps at or above 30 dB (%)",
                                                "blind_capture_pct": "captures without any detection (%)", "median_snr_db": "median ratio (dB)"}[key])
            put(f"{T}{S}SigSeeds", o["seeds_resolved_mcnemar_holm"], "seeds with the McNemar test resolved (Holm within the seed, p < 0.05)")
            F[f"{T}{S}CapResolved"] = bool(o["capture_resolved"])
            F[f"{T}{S}CapLower"] = bool(o["capture_diff_points"]["mean"] < 0)
            F[f"{T}{S}TimeResolved"] = bool(o["time_resolved"])
            F[f"{T}{S}Slower"] = bool(o["mean_multiple_diff"]["mean"] > 0)
            F[f"{T}{S}MedLowerBound"] = bool(o[f"{st}_median_is_lower_bound"])
            for arm, A in ((st, ""), ("handbook", "Book")):
                if o[f"{arm}_median_multiple"]["n"]:
                    put(f"{T}{S}{A}MedCell", ("${\\geq}\\,$" if o[f"{arm}_median_is_lower_bound"] else "") + num(o[f"{arm}_median_multiple"]["mean"]),
                        "median time multiple for the text; >= marks a lower bound (a failure at or below the median)")
        others = [s for s in SHELF if s != "grand_banks" and s not in sb[st]["unchanged_sites"]]
        diffs = [sb[st]["over_seeds"][s]["capture_diff_points"]["mean"] for s in others]
        if diffs:
            put(f"{T}OtherDiffMin", signed(min(diffs)), "lowest mean capture change over the other changed shelf sites (points)")
            put(f"{T}OtherDiffMax", signed(max(diffs)), "highest (points)")
        res_sites = [s for s in others if sb[st]["over_seeds"][s]["capture_resolved"]]
        put(f"{T}OtherResolvedNames", " and ".join(", ".join(TEXT_NAMES[s] for s in res_sites).rsplit(", ", 1)) if res_sites else "none",
            "their names")
        for s in SHELF + ["shelf"]:                       # cells of tab:seabedbench
            o, S = sb[st]["over_seeds"][s], SITE_TAG[s]
            c = o["capture_diff_points"]
            cell = {"set": st, "scope": s, "mean": c["mean"], "lo": c["lo"], "hi": c["hi"], "excludes_zero": bool(o["capture_resolved"])}
            if s in sb[st]["unchanged_sites"]:
                put(f"{T}{S}DiffCell", "0", "table cell: the set changes no class at this site")
                put(f"{T}{S}CICell", "(identical)", "table cell: every outcome equals the handbook run")
                cell.update(diff_cell="0", ci_cell="(identical)", decimals=None)
            else:
                put(f"{T}{S}DiffCell", signed(c["mean"]), "table cell" + (", six sites" if s == "shelf" else ": mean paired change (points)"))
                cell["diff_cell"] = signed(c["mean"])
                if o["n"] >= 2:
                    lo_t, hi_t, k = iv(c["lo"], c["hi"])
                    put(f"{T}{S}CICell", f"({lo_t} to {hi_t})", "table cell" + (", six sites" if s == "shelf" else ": 95 % t interval")
                        + (f"; {k} decimals: the interval excludes zero and would print a zero bound at one" if k != 1 else ""))
                    cell.update(ci_cell=f"({lo_t} to {hi_t})", decimals=k)
                    assert (c["lo"] > 0 or c["hi"] < 0) == cell["excludes_zero"], cell
            res.setdefault("seabedbench_cells", []).append(cell)
        put(f"{T}OtherResolvedN", len(res_sites), "other changed shelf sites with a resolved capture change (t interval over seeds)")
        put(f"{T}OtherResolvedNWord", words(len(res_sites)), "the same as a word")
        put(f"{T}OtherN", len(others), "other shelf sites at which the set changes a class present")
        put(f"{T}OtherNWord", words(len(others)), "the same as a word")
        F[f"{T}OtherNoneResolved"] = not res_sites
        un = sb[st]["unchanged_sites"]
        names = [TEXT_NAMES[s] for s in un]
        put(f"{T}UnchangedN", len(un), "shelf sites with no class changed by the set")
        put(f"{T}UnchangedNames", " and ".join(names) if names else "none", "their names")
        F[f"{T}HasUnchanged"] = bool(un)
    F["SeabedThree"] = F["TableThree"] and F["FieldThree"]
    F["SeabedFive"] = F["TableFive"] and F["FieldFive"]
    nb = min(sb[st]["n"] for st in SETS)
    put("SeabedN", nb, "seeds with both sets and handbook complete (the smaller count)")
    put("SeabedNWord", words(nb), "the same as a word")
    # Grand Banks: the two sets together
    if all(sb[st]["n"] for st in SETS):
        g = [sb[st]["over_seeds"]["grand_banks"] for st in SETS]
        put("GrbCapSetMin", num(min(x[f"{st}_capture_pct"]["mean"] for x, st in zip(g, SETS))), "Grand Banks: lower of the two set means (%)")
        put("GrbCapSetMax", num(max(x[f"{st}_capture_pct"]["mean"] for x, st in zip(g, SETS))), "Grand Banks: higher of the two set means (%)")
        put("GrbDiffMin", signed(min(x["capture_diff_points"]["mean"] for x in g)), "Grand Banks: larger fall (points)")
        put("GrbDiffMax", signed(max(x["capture_diff_points"]["mean"] for x in g)), "Grand Banks: smaller fall (points)")
        put("GrbDetSetMax", num(max(x[f"{st}_det_pct"]["mean"] for x, st in zip(g, SETS))), "Grand Banks: higher detection share of the two sets (%)")
        F["GrbBothLower"] = all(x["capture_resolved"] and x["capture_diff_points"]["mean"] < 0 for x in g)
        F["GrbDetLower"] = all(x[f"{st}_det_pct"]["mean"] < x["handbook_det_pct"]["mean"] for x, st in zip(g, SETS))
        F["OtherNoneResolved"] = F["TableOtherNoneResolved"] and F["FieldOtherNoneResolved"]
        o = sb["shelf_table"]["over_seeds"]["gravel"]
        F["TableGravelClipLower"] = o["shelf_table_clip_pct"]["mean"] < o["handbook_clip_pct"]["mean"]
    # ---- the walk (Mac mini record)
    for s in SHELF + DEEP + ["shelf", "gravel", "highloss"]:
        put(f"Walk{SITE_TAG[s]}Cap", num(res["walk_mini_record"][s], 0 if s in SHELF + DEEP else 1),
            "correlated random walk, Mac mini record benchmark_cur5/crw__ch6.json: capture rate (%)" + (" (mean over sites)" if s not in SHELF + DEEP else ""))
    # ---- grid
    for g in GRIDS:
        T, n = GRID_TAG[g], gr[g]["n"]
        put(f"{T}N", n, f"seeds with both the {g} and the standard-grid record complete")
        put(f"{T}NWord", words(n), "the same as a word")
        F[f"{T}Any"], F[f"{T}Three"], F[f"{T}Five"] = n >= 1, n >= MIN_SEEDS_TEXT, n == len(SEEDS)
        put(f"{T}DzM", num(GRIDS[g][0], 4).rstrip("0"), "depth step (m)")
        put(f"{T}DrM", num(GRIDS[g][1], 0), "range step (m)")
        if not n:
            continue
        for sc in SCOPES_GRID:
            o, S = gr[g]["over_seeds"][sc], SITE_TAG[sc]
            over(f"{T}{S}Cap", o[f"{g}_capture_pct"], 1, f"{g}, {sc}: capture rate (%)")
            over(f"{T}{S}StdCap", o["standard_capture_pct"], 1, f"standard grid, {sc}: capture rate (%)")
            over(f"{T}{S}CapDiff", o["capture_diff_points"], 1, f"{g} minus standard, {sc}: capture (points)", sign=True)
            over(f"{T}{S}MultDiff", o["mean_multiple_diff"], 2, f"{g} minus standard, {sc}: mean paired difference of the time multiple", sign=True)
            for arm, A in ((g, ""), ("standard", "Std")):
                for key, Mn in (("det_pct", "Det"), ("clip_pct", "Clip"), ("median_snr_db", "SnrMed")):
                    put(f"{T}{S}{A}{Mn}", tn(o[f"{arm}_{key}"]["mean"], 1), f"{arm}, {sc}: {key}")
            F[f"{T}{S}CapResolved"] = bool(o["capture_resolved"])
            F[f"{T}{S}CapLower"] = bool(o["capture_diff_points"]["mean"] < 0)
            F[f"{T}{S}TimeResolved"] = bool(o["time_resolved"])
            f = gr[g]["first_step_all_seeds"][sc]
            put(f"{T}{S}FirstN", f["first_step_n"], "episodes with the same stored position after four steps (first-step comparison)")
            put(f"{T}{S}FirstEpisodes", f["episodes"], "episodes compared")
            put(f"{T}{S}SamePosPct", tn(f["same_position_after_four_steps_pct"], 0), "share of episodes with the same position after four steps (%)")
            put(f"{T}{S}TracksSame", f["tracks_identical"], "episodes with identical stored tracks")
            put(f"{T}{S}FirstRms", tn(f["first_step_rms_db"], 1), "root-mean-square first-step difference of the ratio (dB)")
            put(f"{T}{S}FirstMean", ts(f["first_step_mean_db"], 1), "mean first-step difference, fine minus standard (dB)")
            put(f"{T}{S}FirstMax", tn(f["first_step_max_abs_db"], 1), "largest absolute first-step difference (dB)")
            put(f"{T}{S}PrefixRms", tn(f["prefix_rms_db"], 1), "root-mean-square difference over the steps before the tracks part (dB)")
            put(f"{T}{S}PrefixSteps", f["prefix_steps"], "steps in that comparison")
            F[f"{T}{S}TracksDiffer"] = f["tracks_identical"] < f["episodes"]
    # ---- deep control
    F["DeepAny"] = bool(dp["complete"])
    F["DeepDone"] = len(dp["complete"]) == len(SETS)
    put("DeepSeedNote", "one policy", "the deep-water control uses the Stage 3 policy of one seed")
    for st in dp["complete"]:
        T = SET_TAG[st]
        for sc in SCOPES_DEEP:
            x = dp["sets"][st][sc]
            S = SITE_TAG[sc]
            put(f"Deep{T}{S}Cap", num(x[st]["capture_pct"]), f"deep control, {st}, {sc}: capture rate (%)")
            put(f"Deep{T}{S}BookCap", num(x["handbook"]["capture_pct"]), "handbook arm (%)")
            put(f"Deep{T}{S}CapDiff", signed(x["pair"]["capture_diff_points"]), "difference (points)")
            put(f"Deep{T}{S}CapP", PB.pval(x["pair"]["mcnemar_p"]), "exact McNemar test")
            put(f"Deep{T}{S}Med", num(x[st]["median_multiple"]), "median time multiple")
            put(f"Deep{T}{S}BookMed", num(x["handbook"]["median_multiple"]), "handbook median time multiple")
            put(f"Deep{T}{S}MultDiff", signed(x["pair"]["mean_multiple_diff"], 2), "mean paired difference of the time multiple")
            F[f"Deep{T}{S}CapResolved"] = x["pair"]["mcnemar_p"] < PB.ALPHA
    # ---- machine
    put("MachineEpisodes", m["handbook_episodes"], "handbook episodes on the node compared with the Mac mini's record")
    put("MachineOther", m["handbook_another_outcome"], "of these, episodes with another outcome (steps, capture, reason, first detection or detected steps)")
    put("MachinePct", tn(100.0 * m["handbook_another_outcome"] / m["handbook_episodes"], 1) if m["handbook_episodes"] else None, "the same (%)")
    put("MachineRecords", m["handbook_records"], "handbook records complete")
    F["MachineAny"] = m["handbook_records"] >= 1
    nv = m.get("node_vs_mini")
    if nv:                                     # added 22 Nov 2026: what differs between the node and the Mac mini
        x = nv["shelf"]
        put("MachineCapDiffer", x["capture_differs"], "of the MachineEpisodes, episodes captured on one machine only")
        put("MachineStepDiffer", x["capture_step_differs_both_captured"], "episodes captured on both machines at another step")
        put("MachineOtherFieldOnly", x["outcome_differs_in_other_fields_only"], "episodes uncaptured on both with another end step, end reason, first detection or detected-step count")
        put("MachineTracksSame", x["tracks_identical_within_1m"], "episodes whose stored tracks (every fourth position, 1 m) agree within 1 m at every stored step")
        put("MachineTracksExact", x["tracks_identical_exact"], "episodes whose stored tracks are equal exactly (a last-digit difference can flip a 1 m rounding)")
        put("MachineTrackTolM", TRACK_TOL_M, "tolerance for stored positions (m): pos4 is rounded to 1 m")
        put("MachineTracksApart", x["tracks_apart"], "episodes whose stored tracks differ by more than 1 m at some stored step")
        a = x["apart_first_stored_step"]
        if a["n"]:
            put("MachineApartMedStep", num(a["median"], 0), "median over those episodes of the first stored step more than 1 m apart (stored every fourth step)")
            put("MachineApartMinStep", num(a["min"], 0), "lowest such step")
            put("MachineApartMaxStep", num(a["max"], 0), "highest such step")
        put("MachineStartSourceExact", x["start_and_source_bit_identical"], "episodes whose start and source positions are bit-identical on the two machines")
        put("MachineStartSourceInexact", x["episodes"] - x["start_and_source_bit_identical"], "episodes whose start or source position differs in the last digits")
        put("MachineInputsExact", x["start_source_and_draw_bit_identical"], "episodes with start, source and every profile-draw entry bit-identical")
        put("MachineInputsExactApart", x["among_bit_identical_inputs"]["tracks_apart"], "of these, episodes whose stored tracks differ by more than 1 m")
        put("MachineInputsExactOther", x["among_bit_identical_inputs"]["outcome_differs"], "of these, episodes with another outcome")
        g = x["largest_difference_start_source_m"]
        e = math.floor(math.log10(g))
        put("MachineInputGap", f"\\ensuremath{{{g / 10 ** e:.1f}\\times10^{{{e}}}}}", "largest absolute difference in a start or source coordinate (m)")
        for grp, Sg in (("grand_banks", "Grb"), ("gravel", "Gravel"), ("highloss", "Hl"), ("shelf", "Shelf")):
            c = nv["capture_by_group"][grp]
            put(f"Machine{Sg}CapNode", num(c["node"]["mean"]), f"capture rate on the node, {grp}, mean over seeds (%)")
            put(f"Machine{Sg}CapMini", num(c["mini"]["mean"]), f"capture rate in the Mac mini's record, {grp}, mean over seeds (%)")
            put(f"Machine{Sg}CapDiff", signed(c["diff_of_means_points"]), "node minus Mac mini (points)")
        put("MachineGroupDiffMax", num(nv["largest_abs_group_diff_of_means_points"]), "largest absolute node-minus-mini difference of the seed-mean capture rate over the three shelf groups (points)")
        put("MachineGroupDiffMaxSeed", num(nv["largest_abs_group_diff_one_seed_points"]), "largest absolute difference in one seed and one shelf group (points)")
        put("MachineSeedsN", len(nv["seeds"]), "policies compared")
        env = nv["node_environment_from_headers"]
        put("MachineNodeArch", env["machine"].replace("_", "\\_"), "processor architecture of the node (record header)")
        put("MachineNodePython", env["python"], "Python on the node (record header)")
        assert nv["mini_environment"].get("machine", "arm64") == "arm64", nv["mini_environment"]
        put("MachineMiniArch", "arm64", "processor architecture of the Mac mini (README of benchmark_cur5_hex and its interpreter now; not in the mini's record header)")
        q = nv["snr_subset"]
        if q:
            put("MachineSnrEpisodes", q["episodes"], "episodes with the ratio stored at every step on both machines (the mini's 24-episode handbook record)")
            put("MachineSnrStepZeroSame", q["first_step_snr_identical"], "of these, episodes with the ratio of the first step equal at the stored 0.01 dB")
            put("MachineSnrDiffer", q["episodes_with_another_snr"], "of these, episodes with another ratio at some step")
            put("MachineSnrSameTrackEp", q["episodes_another_snr_on_tracks_within_1m"], "of these, episodes whose stored tracks agree within 1 m")
            put("MachineSnrSameTrackMax", num(q["max_abs_diff_on_tracks_within_1m_db"], 2), "largest absolute difference of the ratio in those episodes (dB)")
            put("MachineSnrApartEp", q["episodes_tracks_apart"], "episodes of the 24 whose stored tracks differ by more than 1 m")
            F["MachineStepZeroSame"] = q["first_step_snr_identical"] == q["episodes"]
        F["MachineInputsExactDepart"] = x["among_bit_identical_inputs"]["tracks_apart"] > 0

    names = [n for n, _, _ in M]
    assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1][:5]
    lines = ["% Generated by experiments/paper_c/paper_physicscheck.py; do not edit by hand.",
             "% Seabed and solver-grid checks of the Stage 3 policies, all arms on one cluster node (output/benchmark_cur5_hex).",
             "% Names: \\ppc<Set|Grid><Scope><Measure>. Set: Table (shelf table), Field (sand ratio and attenuation from field inversions);",
             "% Grid: FineShort (1.5625 m by 25 m), FineLong (1.5625 m by 100 m). Scope: Grb, Cel, Nwa, Nse, Pgu, Yse, Shelf (six sites),",
             "% Gravel (Cel, Nwa), Hl (Nse, Pgu, Yse), Both (the two grid sites). Measure: Cap (set or fine grid), BookCap/StdCap (reference arm),",
             "% CapDiff (paired difference, points; Lo/Hi = 95 % t interval over seeds; Min/Max = seeds), MultDiff (mean paired difference of",
             "% the time multiple, failures at the limit), Med (median multiple), Det (steps above 10 dB, %), Clip (at or above 30 dB, %), Blind",
             "% (captures without any detection, %). Walk*: the correlated random walk, from the Mac mini's record."]
    for name, body, comment in M:
        lines.append(f"\\newcommand{{\\ppc{name}}}{{{body}\\xspace}}" + (f"  % {comment}" if comment else ""))
    lines.append("% Flags: <T>Three = the comparison is complete on at least three seeds; <T>Five = on all five; ...CapResolved = the t interval")
    lines.append("% over seeds excludes zero; ...CapLower = the mean change is negative; ...Slower = the mean time-multiple change is positive.")
    for name, value in F.items():
        lines.append(f"\\newif\\ifppc{name}\\ppc{name}{'true' if value else 'false'}")
    tmp = MACROS.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(MACROS)
    res["flags"] = F
    return len(M)


# ------------------------------------------------------------------------------------------------ report
def report(res: dict) -> None:
    print("records:")
    for k, v in sorted(res["status"].items()):
        print(f"  {k:62s} {v['state']}" + (f" {v.get('episodes', '')}/{v.get('of', '')}" if v["state"] == "incomplete" else ""))
    sb, gr = res["seabed"], res["grid"]
    for st in SETS:
        print(f"seabed {st}: {sb[st]['n']} seeds {sb[st]['seeds']}; unchanged sites {sb[st]['unchanged_sites']}")
        for sc in SCOPES_SEABED:
            if not sb[st]["n"]:
                continue
            o = sb[st]["over_seeds"][sc]
            c, t = o["capture_diff_points"], o["mean_multiple_diff"]
            iv = f" [{c['lo']:+.1f}, {c['hi']:+.1f}]" if c["lo"] is not None else ""
            ivt = f" [{t['lo']:+.2f}, {t['hi']:+.2f}]" if t["lo"] is not None else ""
            print(f"  {sc:13s} cap {o['handbook_capture_pct']['mean']:5.1f} -> {o[f'{st}_capture_pct']['mean']:5.1f} ({c['mean']:+.1f}{iv}; "
                  f"Holm-resolved seeds {o['seeds_resolved_mcnemar_holm']}) | mult diff {t['mean']:+.2f}{ivt} | med "
                  f"{o['handbook_median_multiple']['mean']:.1f} -> {o[f'{st}_median_multiple']['mean']:.1f} | det "
                  f"{o['handbook_det_pct']['mean']:.1f} -> {o[f'{st}_det_pct']['mean']:.1f} % | >=30 dB {o['handbook_clip_pct']['mean']:.1f} -> "
                  f"{o[f'{st}_clip_pct']['mean']:.1f} % | blind {o['handbook_blind_capture_pct']['mean'] or 0:.1f} -> {o[f'{st}_blind_capture_pct']['mean'] or 0:.1f} % "
                  f"| walk {res['walk_mini_record'][sc]:.0f}")
    for g in GRIDS:
        print(f"grid {g}: {gr[g]['n']} seeds {gr[g]['seeds']}")
        for sc in SCOPES_GRID:
            if not gr[g]["n"]:
                continue
            o, f = gr[g]["over_seeds"][sc], gr[g]["first_step_all_seeds"][sc]
            c = o["capture_diff_points"]
            print(f"  {sc:13s} cap {o['standard_capture_pct']['mean']:5.1f} -> {o[f'{g}_capture_pct']['mean']:5.1f} ({c['mean']:+.1f}) | mult diff "
                  f"{o['mean_multiple_diff']['mean']:+.2f} | det {o['standard_det_pct']['mean']:.1f} -> {o[f'{g}_det_pct']['mean']:.1f} | "
                  f">=30 {o['standard_clip_pct']['mean']:.1f} -> {o[f'{g}_clip_pct']['mean']:.1f} | median snr {o['standard_median_snr_db']['mean']:.1f} -> "
                  f"{o[f'{g}_median_snr_db']['mean']:.1f} dB | first step n {f['first_step_n']}/{f['episodes']} rms {f['first_step_rms_db']} max "
                  f"{f['first_step_max_abs_db']} | prefix rms {f['prefix_rms_db']} | identical tracks {f['tracks_identical']}")
    dp = res["deep"]
    for st in dp["complete"]:
        for sc in SCOPES_DEEP:
            x = dp["sets"][st][sc]
            print(f"deep {st} {sc}: cap {x['handbook']['capture_pct']:.0f} -> {x[st]['capture_pct']:.0f} (p {x['pair']['mcnemar_p']:.3f}); "
                  f"med {x['handbook']['median_multiple']:.1f} -> {x[st]['median_multiple']:.1f}")
    m = res["machine"]
    print(f"machine: {m['handbook_another_outcome']} of {m['handbook_episodes']} handbook episodes with another outcome than the mini "
          f"({m['handbook_records']} records); all reference records {m['all_reference_records_another_outcome']} of {m['all_reference_records_episodes']}")
    nv = m.get("node_vs_mini")
    if nv:
        x, q = nv["shelf"], nv["snr_subset"] or {}
        print(f"node vs mini, {x['episodes']} handbook episodes: outcome {x['outcome_differs']}, capture {x['capture_differs']}, capture step "
              f"{x['capture_step_differs_both_captured']}, tracks apart {x['tracks_apart']} (first stored step median "
              f"{x['apart_first_stored_step']['median']}, {x['apart_first_stored_step']['min']} to {x['apart_first_stored_step']['max']}); "
              f"start and source bit-identical {x['start_and_source_bit_identical']}, all inputs {x['start_source_and_draw_bit_identical']} "
              f"(tracks apart {x['among_bit_identical_inputs']['tracks_apart']}); largest group difference "
              f"{nv['largest_abs_group_diff_of_means_points']:.2f} points; snr subset: first step identical {q.get('first_step_snr_identical')} of "
              f"{q.get('episodes')}, up to {q.get('max_abs_diff_on_tracks_within_1m_db')} dB on tracks within 1 m")
    print("statements:")
    for c in CLAIMS:
        print(("  HOLDS  " if c["holds"] else "  FAILS  ") + c["claim"] + (" :: " + c["detail"] if c["detail"] else ""))


def main() -> int:
    t0 = time.time()
    res = analyse()
    statements(res)
    n = write_macros(res)
    res["claims"] = CLAIMS
    out = strip(res)
    out["unchanged_checks"] = [list(x) for x in res["unchanged_checks"]]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    tmp.replace(OUT_JSON)
    report(res)
    frag = PAPER / "sections_new" / "physicscheck.tex"
    if frag.exists():
        defined = set(re.findall(r"\\newcommand\{\\(ppc[A-Za-z]+)\}", MACROS.read_text())) | {f"ppc{k}" for k in res["flags"]}
        used = set(re.findall(r"\\(?:if)?(ppc[A-Za-z]+)", frag.read_text()))
        for u in sorted(used - defined):
            print(f"  not defined now (guarded by a flag, or a record is missing): \\{u}")
    print(f"wrote {OUT_JSON} and {MACROS} ({n} macros) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
