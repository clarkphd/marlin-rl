"""Search behaviour and failure modes on the held-out benchmark (Paper C, main text; 3 Nov 2026).

(a-c) Cumulative share of the 300 benchmark episodes per regime captured against elapsed steps, for the Spherical
      Baseline (S3), Multi-Site Flat (C2), Delayed-Estimate (C4lag) and the Single-Stage Baseline at 18M (D18M), read
      from the seed-44 held-out cells hf_s44_<tag>_<site>_eval_rd_lag90.json exactly as fig_pcv4_behaviour.py reads them;
      the lawnmower and the spiral flown on the same episodes without acoustics (and the lawnmower with gradient homing
      once its nine sites are in), from output/baselines_numbers.json (capture = first step within 3 km of the source,
      5-step grid); and the straight-run reference of fig_pcv4_behaviour.py (ceil((r0 - 3 km) / 500 m) steps).
(d)   How the benchmark episodes end, per policy and regime: captured / failed with contact (at least one detection
      step, SNR >= 10 dB) / failed without contact, from output/typology_numbers.json ("benchmark").
(e)   Four recorded tracks: one per failure mode and one coverage pattern, picked from the real-mode tracks of
      fig_pcv4_paths.py (episodes 0-3) by the fixed rules in pick_examples(); the lawnmower's blind track is cut at
      its first step with 3-D range < 3 km. Each policy track is coloured per step by detection state.
Writes figures/generated/pcv4_search.{pdf,png} and pcv4_search_numbers.json. No training or evaluation is run.
Run from the repository root, without -I.

Layout (figure-sizing audit, 5 Nov 2026; data unchanged): the three regime columns of (a-c) and of (d) share their y
axis (tick labels and y title on the first column only) with a gap of 0.08 of a column, each row has one centred x
label, the regime names of (d) are column titles, the four maps of (e) share their y axis and sit 0.06 in apart with
(i)'s box starting at the left edge of (a) and (iv)'s at the right edge of (c), and each map's contact / closest-approach
note is part of its title instead of a text box inside the map.

Subfigures: every panel is its own LaTeX subfigure, lettered by subcaption, so no panel letter or numeral is drawn
in the image. The four maps that were (e)(i)-(iv) are the subfigures (e)-(h); the curves are (a)-(c) and the outcome
bars (d). Each panel is saved as pcv4_search_<a-h>.{pdf,png}, the two legends as the strips
pcv4_search_legend_curves (of (a-c)) and pcv4_search_legend_tracks (of (e-h)). So that each subfigure reads on its
own and a row prints at one height, each of (a-c) carries its own "Elapsed steps" and each map its own "Easting
(km)", at the height of the row's former single label.
"""
from __future__ import annotations

import json
import math
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
from style import CLASS_LABEL, COLORS, DIRECT_COLOR, INK, MIN_TEXT_PT, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels
from pcv4_macros import display_code  # noqa: E402  (the codes shown: P1-P7, P5s, P7t, P7c; 4 Nov 2026)

NAME = "pcv4_search"
SEED = 44
HELD = PAPER_C / "output" / "heldout"
TRACKS = PAPER_C / "output" / "tracks"
BASELINES_JSON = PAPER_C / "output" / "baselines_numbers.json"
TYPOLOGY_JSON = PAPER_C / "output" / "typology_numbers.json"
REGIMES = ("deep", "shelf", "shallow")
SITES = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "shelf": ["celtic_sea", "nw_australia", "grand_banks"],
         "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}
SITE_TEXT = {"atl3": "ATL3", "celtic_sea": "Celtic Sea", "north_sea": "Southern North Sea"}  # full names (5 Nov 2026)
CAPTURE_M, STEP_M, MAX_STEPS = 3000.0, 500.0, 865   # battery ends an episode at step 865 (864 + 1 from float rounding)
DETECT_DB = 10.0                                     # a detection step: SNR >= 10 dB
EDGE_M = 250.0                                       # "at the edge": within 250 m of a box wall (typology_numbers.py rule, <=)

# --- (a-c): the learned policies, with fig_pcv4_behaviour.py's colours, and the classical patterns in a grey family
CURVE_POLICIES = [("S3", f"{display_code('S3')} Spherical Baseline"), ("C2", f"{display_code('C2')} Multi-Site Flat"),
                  ("C4lag", f"{display_code('C4lag')} Delayed-Estimate"), ("D18M", "D18M Single-Stage Baseline")]
#: the straight run to the capture radius: the shortest possible time to capture, so an upper bound on every curve
STRAIGHT_LABEL = "Straight run to success radius (bound)"
RAMP = {"S3": "#8c8c8c", "C2": COLORS["success"], "C4lag": "#1c3434", "D18M": DIRECT_COLOR}   # fig_pcv4_behaviour.RAMP
BASE_GREY = "#3d3d3d"
#: baseline id -> (legend label, dash pattern); drawn only when complete in baselines_numbers.json
CURVE_BASELINES = [("lawnmower", "Lawnmower, no acoustics", (0, (3.6, 1.6))),
                   ("spiral", "Spiral, no acoustics", (0, (1.0, 1.3))),
                   ("lawnmower_gradient", "Lawnmower, gradient homing", (0, (6.0, 1.4, 1.0, 1.4, 1.0, 1.4)))]

# --- (d): every policy of the typology, curriculum order, then the control arms, then the Single-Stage Baseline
BAR_GROUPS = [["S3", "C1", "C2", "C3", "C4lag"], ["C2single", "C4true", "C4clim"], ["D18M"]]
CAPTURED = "#0072B2"   # Okabe-Ito blue
CONTACT = "#D55E00"    # Okabe-Ito vermillion: a failed episode with contact, and a track step in contact
NO_CONTACT = "#ABABAB"  # grey: a failed episode without contact, and a track step without contact
SEGMENTS = [("share_captured", "captured", "Captured", CAPTURED),
            ("share_fail_contact", "fail_contact", "Failed with a detection", CONTACT),
            ("share_fail_no_contact", "fail_no_contact", "Failed without a detection", NO_CONTACT)]

# --- (e)
PAD_KM = 1.5
MAP_LIM_KM = 45.0   # the Celtic Sea box is 43 x 45 km, the others 44 x 44 km: one scale for all four maps

# --- layout (5 Nov 2026)
COL_WSPACE = 0.08      # gap between the regime columns of (a-d), as a fraction of a column's width
MAP_GAP_IN = 0.06      # gap between the axes of the four maps of (e), inches
D_COL_DY = 3.0         # (d): baseline of the regime titles above the bars, points
D_HEAD_DY = 14.0       # (d): baseline of the panel heading and its legend above the bars, points
E_BASE_DY = 1.5        # (e): baseline of the lowest possible title line above a map's axes, points
E_PITCH = 9.4          # (e): line pitch of the map titles, points


# ------------------------------------------------------------------------------------------------ data: (a-c)
def oracle_steps(r0: float) -> int:
    return max(1, math.ceil(max(r0 - CAPTURE_M, 0.0) / STEP_M))


def cells(tag: str, regime: str) -> list[dict]:
    eps = []
    for site in SITES[regime]:
        d = json.loads((HELD / f"hf_s{SEED}_{tag}_{site}_eval_rd_lag90.json").read_text())
        eps += [dict(e, key=(site, int(e["seed"]))) for e in d["episodes"]]   # seeds repeat across sites
    return eps


def arrival_curve(eps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, MAX_STEPS + 1)
    caught = np.array([e["steps"] for e in eps if e["success"]])
    return t, np.array([(caught <= k).sum() for k in t]) / len(eps)


# ------------------------------------------------------------------------------------------------ data: (e)
def track_file(tag: str, site: str):
    return TRACKS / f"hf_s44_{tag}_{site}_eval_rd_lag90_15hz_real_ep0-3.json"


def lawnmower_file(site: str):
    return TRACKS / "baselines" / f"lawnmower_fixed_{site}_eval_rd_lag90_15hz_blind.json"


def cell_episode(tag: str, site: str, ep: int) -> dict:
    c = json.loads((HELD / f"hf_s{SEED}_{tag}_{site}_eval_rd_lag90.json").read_text())
    return next(e for e in c["episodes"] if e["episode"] == ep)


def track_stats(e: dict, domain_m, cut: int | None = None) -> dict:
    """Numbers of one recorded episode; ``cut`` = number of steps kept (blind tracks are cut at the capture step)."""
    steps = int(e["steps"]) if cut is None else cut
    p = np.asarray(e["pos"], float)[: steps + 1]
    X, Y = (float(v) for v in domain_m)
    edge = np.minimum.reduce([p[:, 0], X - p[:, 0], p[:, 1], Y - p[:, 1]]) <= EDGE_M
    move = np.hypot(*np.diff(p[:, :2], axis=0).T)
    src = np.asarray(e["source_m"], float)
    snr = np.asarray(e["snr"], float)[:steps]
    det = snr >= DETECT_DB
    moving = np.flatnonzero(move >= 50.0)
    return {"steps": steps, "n_detected": int(det.sum()), "n_detected_recorded": int(e["n_detected"]) if cut is None else None,
            "edge_share": float(edge.mean()), "path_length_km": float(move.sum()) / 1e3,
            "start_range_km": float(e["start_range_m"]) / 1e3,
            "closest_approach_km": float(np.hypot(*(p[:, :2] - src[:2]).T).min()) / 1e3,
            "end_3d_range_km": float(np.linalg.norm(p[-1] - src)) / 1e3,
            "share_steps_moving_lt_50m": float((move < 50.0).mean()),
            "last_step_moving_ge_50m": int(moving[-1]) + 1 if moving.size else 0,
            "_pos": p, "_det": det}


def load_tracks(tag: str, site: str) -> tuple[dict, list[dict]]:
    """A recorded real-mode file with the pairing check of fig_pcv4_paths.py against the held-out cell."""
    t = json.loads(track_file(tag, site).read_text())
    if t["status"] != "ok" or t["pairing"]["mismatches"] or not t["same_policy_as_cell"]:
        raise SystemExit(f"{tag}/{site}: track file failed its pairing guard")
    rows = []
    for e in t["episodes"]:
        r = cell_episode(tag, site, e["episode"])
        ok = (int(e["seed"]) == int(r["seed"]) and bool(e["success"]) == bool(r["success"]) and int(e["steps"]) == int(r["steps"])
              and e["reason"] == r["reason"] and not e["cut_by_max_steps"]
              and np.allclose(e["start_m"], r["start_m"], atol=1e-6) and np.allclose(e["source_m"], r["source_m"], atol=1e-6))
        if not ok:
            raise SystemExit(f"{tag}/{site} episode {e['episode']}: track does not match the cell episode")
        s = track_stats(e, t["domain_m"])
        assert s["n_detected"] == s["n_detected_recorded"], "per-step SNR and the recorded detection count disagree"
        rows.append(dict(s, policy=tag, site=site, episode=int(e["episode"]), seed=int(e["seed"]), success=bool(e["success"]),
                         reason=e["reason"], _e=e, _domain=t["domain_m"], _file=track_file(tag, site)))
    return t, rows


def pick_examples() -> list[dict]:
    """The four example episodes, by fixed rules over the recorded episodes 0-3 (no hand-picking by appearance)."""
    _, c4_atl = load_tracks("C4lag", "atl3")
    _, d_atl = load_tracks("D18M", "atl3")
    _, d_cel = load_tracks("D18M", "celtic_sea")
    _, c4_ns = load_tracks("C4lag", "north_sea")
    # (i) contact held without closing: the C4lag ATL3 failure with the most detection steps among those off the walls
    pool = [r for r in c4_atl if not r["success"] and r["edge_share"] < 0.10]
    ex1 = max(pool, key=lambda r: (r["n_detected"], -r["edge_share"]))
    rule1 = "C4lag ATL3 recorded failures (episodes 0-3) with edge share < 0.10: the most detection steps"
    # (ii) parked at the edge: a D18M failure with contact at ATL3 or the Celtic Sea, edge share >= 0.95; the most parked
    pool = [r for r in d_atl + d_cel if not r["success"] and r["n_detected"] > 0 and r["edge_share"] >= 0.95]
    ex2 = min(pool, key=lambda r: r["path_length_km"])
    rule2 = ("D18M recorded failures with contact at ATL3 and the Celtic Sea (episodes 0-3) with edge share >= 0.95: "
             "the shortest path (the most stationary)")
    # (iii) no contact: a C4lag battery-exhausted episode in the southern North Sea with no detection step; the same
    # episode as (i) when it qualifies (same start and source in the 44 km box), so (i) and (iii) differ only in the water
    pool = [r for r in c4_ns if not r["success"] and r["n_detected"] == 0]
    same = [r for r in pool if r["episode"] == ex1["episode"]]
    ex3 = same[0] if same else min(pool, key=lambda r: r["edge_share"])
    rule3 = ("C4lag southern North Sea recorded failures (episodes 0-3) with n_detected = 0: the episode of (i) if it "
             "qualifies, else the lowest edge share")
    # (iv) the lawnmower on the episode of (i), cut at its capture (first step with 3-D range < 3 km)
    lf = lawnmower_file(ex1["site"])
    lt = json.loads(lf.read_text())
    if lt["status"] != "ok" or lt["pairing"]["mismatches"]:
        raise SystemExit(f"{lf.name}: pairing guard failed")
    le = next(e for e in lt["episodes"] if int(e["seed"]) == ex1["seed"])
    assert np.allclose(le["start_m"], ex1["_e"]["start_m"]) and np.allclose(le["source_m"], ex1["_e"]["source_m"])
    hit = np.flatnonzero(np.asarray(le["range"], float) < float(lt["capture_radius_m"]))
    cap = int(hit[0]) + 1 if hit.size else None
    s = track_stats(le, lt["domain_m"], cut=cap if cap is not None else int(le["steps"]))
    s["n_detected"] = None   # flown without propagation: no detection state
    ex4 = dict(s, policy="lawnmower", site=ex1["site"], episode=int(le["episode"]), seed=int(le["seed"]),
               success=cap is not None and cap <= MAX_STEPS, reason="reached_source (first step within 3 km)" if cap else "battery_exhausted",
               _e=le, _domain=lt["domain_m"], _file=lf)
    rule4 = "the lawnmower (blind, capture off) on the episode of (i), cut at its first step with 3-D range < 3 km"
    out = []
    for key, ex, rule, mode, title in (
            ("i", ex1, rule1, "detections without an approach", "Detections, no approach"),
            ("ii", ex2, rule2, "stationary at the domain edge", "Stationary at the domain edge"),
            ("iii", ex3, rule3, "no detection", "No detection"),
            ("iv", ex4, rule4, "coverage pattern", "Lawnmower, no acoustics")):   # (iv)'s title is built in main()
        out.append(dict(ex, panel=key, mode=mode, title=title, rule=rule))
    return out


# ------------------------------------------------------------------------------------------------ figure helpers
class HandlerCircle(HandlerPatch):
    """Draws a legend Patch as the dashed capture circle (fig_pcv4_paths.py)."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        r = 0.62 * height
        return [Circle((width / 2 - xdescent, height / 2 - ydescent), r, fill=False, ls=(0, (2.2, 1.4)), lw=0.7, ec=INK,
                       transform=trans)]


def panel_text(ex: dict) -> tuple[str, str, str | None]:
    """The map's title lines (head, sub) and its note: contact steps and closest approach (or the step from which the
    vehicle stays at the wall). Since 5 Nov 2026 the note is drawn as the last title lines, not inside the map."""
    if ex["policy"] == "lawnmower":
        # the pattern covers the box: its site, episode and capture step are the title, with no note
        head = f"Lawnmower, {SITE_TEXT[ex['site']]}, episode {ex['episode']}"
        sub = f"no acoustics, captured at step {ex['steps']}"
        return head, sub, None
    head = ex["title"]   # no "(i)" ahead of it: the maps are subfigures, lettered by subcaption (5 Nov 2026)
    sub = f"{display_code(ex['policy'])}, {SITE_TEXT[ex['site']]}, episode {ex['episode']}"
    note = f"detection on {ex['n_detected']}/{ex['steps']} steps"
    if ex["panel"] == "ii":
        note += f"\nat the edge from step {ex['last_step_moving_ge_50m']}"
    else:
        note += f"\nclosest {ex['closest_approach_km']:.1f} km"
    return head, sub, note


def compact_json(obj) -> str:
    """indent=1 JSON with every list of numbers (or of short number lists) on one line."""
    s = json.dumps(obj, indent=1)
    num = r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|null|true|false"
    s = re.sub(r"\[\s*((?:" + num + r")(?:,\s*(?:" + num + r"))*)\s*\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", s)
    s = re.sub(r"\[\s*((?:\[[^\[\]]*\])(?:,\s*\[[^\[\]]*\])*)\s*\]", lambda m: "[" + re.sub(r"\s+", "", m.group(1)) + "]", s)
    return s


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    apply_style()
    base = json.loads(BASELINES_JSON.read_text())
    typo = json.loads(TYPOLOGY_JSON.read_text())
    assert base["seed"] == SEED and typo["seed"] == SEED and base["max_steps"] == MAX_STEPS
    examples = pick_examples()
    titles = [panel_text(ex) for ex in examples]
    n_title = max(2 + (len(note.split("\n")) if note else 0) for _, _, note in titles)   # title lines of the tallest map

    W = TEXT_WIDTH_IN
    # every position in inches from the top-left corner, converted below
    Lm, Rm = 0.40, 0.10                               # left margin (tick labels, y label), right margin
    cw = (W - Lm - Rm) / (3 + 2 * COL_WSPACE)         # arrival / outcome column width
    gc = COL_WSPACE * cw                              # column gap
    # (e): one km scale for the four maps, so that (i)'s box starts at the left edge of (a) and (iv)'s box ends at the
    # right edge of (c); each map's axes run PAD_KM beyond the 0..MAP_LIM_KM range on every side
    span_km = MAP_LIM_KM + 2 * PAD_KM
    box_iv = examples[-1]["_domain"][0] / 1e3
    km = (W - Lm - Rm - 3 * MAP_GAP_IN) / (4 * span_km - PAD_KM - (MAP_LIM_KM + PAD_KM - box_iv))   # inches per km
    pw = span_km * km                                 # map width (square)
    xm = Lm - PAD_KM * km                             # left edge of the first map's axes
    y_leg = 0.02                                      # top legend
    y1, h1 = 0.52, 1.17                               # (a-c) axes top, height
    y2, h2 = y1 + h1 + 0.63, 0.96                     # (d) axes top (above it: row x label, heading, regime titles), height
    y3 = y2 + h2 + 0.345 + (E_BASE_DY + (n_title - 1) * E_PITCH + 7.0) / 72   # (e) map top: row x label, map titles
    H = y3 + pw + 0.50
    fig = plt.figure(figsize=(W, H))

    def axes_at(x, top, w, h, **kw):
        return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H], **kw)

    nums = {"figure": NAME, "script": "experiments/paper_c/figures/fig_pcv4_search.py", "seed": SEED,
            "benchmark": "seed-44 held-out benchmark: 9 sites x 100 episodes, identical episode seeds for every policy and pattern",
            "capture_rule": "within 3 km (3-D) of the source; battery ends an episode at step 865",
            "contact_rule": f"a detection step has SNR >= {DETECT_DB:g} dB; contact = at least one detection step",
            "sources": {"policies": "experiments/paper_c/output/heldout/hf_s44_<tag>_<site>_eval_rd_lag90.json",
                        "patterns": "experiments/paper_c/output/baselines_numbers.json",
                        "outcomes": "experiments/paper_c/output/typology_numbers.json (benchmark)",
                        "tracks": "experiments/paper_c/output/tracks/hf_s44_<TAG>_<SITE>_eval_rd_lag90_15hz_real_ep0-3.json, "
                                  "tracks/baselines/lawnmower_fixed_<SITE>_eval_rd_lag90_15hz_blind.json"}}

    # ---------------------------------------------------------------- (a-c) arrival curves
    baselines_drawn = [(bid, lab, ls) for bid, lab, ls in CURVE_BASELINES
                       if bid in base["baselines"] and base["baselines"][bid].get("complete")]
    nums["patterns_drawn"] = [b for b, *_ in baselines_drawn]
    nums["patterns_not_drawn"] = {b: ("absent from baselines_numbers.json" if b not in base["baselines"] else "incomplete")
                                  for b, *_ in CURVE_BASELINES if b not in nums["patterns_drawn"]}
    nums["arrival"] = {}
    axes_a = []
    for i, regime in enumerate(REGIMES):
        ax = axes_at(Lm + i * (cw + gc), y1, cw, h1, sharey=axes_a[0] if axes_a else None)
        axes_a.append(ax)
        rec = {"n_episodes": 300, "step": "0..865 for the policies and the straight run; arrival_step_grid for the patterns",
               "policies": {}, "patterns": {}}
        orc = None
        for tag, label in CURVE_POLICIES:
            eps = cells(tag, regime)
            assert len(eps) == 300
            t, c = arrival_curve(eps)
            # cross-check against the policy summary in baselines_numbers.json
            ref = base["policies"][tag][regime]
            assert abs(c[200] - ref["captured_by_200"]) < 1e-9 and abs(c[-1] - ref["p"]) < 1e-9, (tag, regime)
            ax.plot(t, 100 * c, color=RAMP[tag], ls="-", lw=1.3, zorder=4, solid_joinstyle="miter")
            rec["policies"][tag] = {"name": label, "percent_captured_by_step": [round(100 * v, 3) for v in c],
                                    "captured_by_200": float(c[200]), "captured_by_432": float(c[432]), "captured_by_865": float(c[-1])}
            if tag == "C4lag":
                orc = np.array([oracle_steps(e["start_range_m"]) for e in eps])
        for bid, label, ls in baselines_drawn:
            b = base["baselines"][bid]
            grid = np.asarray(b["arrival_step_grid"])
            a = np.asarray(b["arrival"][regime])
            ax.plot(grid, 100 * a, color=BASE_GREY, ls=ls, lw=1.05, zorder=3)
            rec["patterns"][bid] = {"name": b["name"], "step_grid": grid.tolist(), "percent_captured": [round(100 * v, 3) for v in a],
                                    "captured_by_200": b["groups"][regime]["captured_by_200"], "captured_by_865": float(a[-1])}
        t = np.arange(0, MAX_STEPS + 1)
        straight = np.array([(orc <= k).mean() for k in t])
        ax.plot(t, 100 * straight, color=MUTED, lw=0.8, ls="-.", zorder=2)
        rec["straight_run"] = {"rule": "ceil((r0 - 3 km) / 500 m) steps, r0 the 3-D start range (fig_pcv4_behaviour.py)",
                               "percent_by_step": [round(100 * v, 3) for v in straight]}
        nums["arrival"][regime] = rec
        ax.set_xlim(0, MAX_STEPS)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 200, 400, 600, 865])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(length=2.5, pad=2)
        if i == 0:
            ax.set_ylabel("Episodes captured (%)", labelpad=2)
        else:
            ax.tick_params(axis="y", labelleft=False)   # shared y axis: tick labels and title on the first column only
        ax.set_xlabel("Elapsed steps", labelpad=2)   # on each column, a subfigure of its own (the row had one, centred)
        # the regime title, drawn as the panel label was but without the letter (subcaption letters the subfigure)
        ax.text(0.0, 1.03, f"{CLASS_LABEL[regime]} sites", transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT,
                fontweight="bold", color=INK)

    # legend: the policies on the first row, the patterns and the straight run on the second (column-major order); the
    # straight run always takes the last column, a blank entry filling any column between it and the patterns
    row1 = [Line2D([], [], color=RAMP[t], lw=1.4, label=lab) for t, lab in CURVE_POLICIES]
    row2 = [Line2D([], [], color=BASE_GREY, ls=ls, lw=1.1, label=lab) for _, lab, ls in baselines_drawn]
    row2 += [Line2D([], [], ls="none", label=" ") for _ in range(len(row1) - 1 - len(row2))]
    row2.append(Line2D([], [], color=MUTED, ls="-.", lw=0.9, label=STRAIGHT_LABEL))
    ncol = max(len(row1), len(row2))
    handles = []
    for k in range(ncol):
        handles += [h for h in (row1[k] if k < len(row1) else None, row2[k] if k < len(row2) else None) if h is not None]
    leg_curves = fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False,
                            bbox_to_anchor=(0.5 * (Lm + W - Rm) / W, 1 - y_leg / H),
                            handlelength=2.3, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.35)

    # ---------------------------------------------------------------- (d) how episodes end
    ypos, labels, yy = [], [], 0.0
    for gi, group in enumerate(BAR_GROUPS):
        for tag in group:
            ypos.append(yy)
            labels.append(tag)
            yy += 1.0
        yy += 0.45
    nums["outcomes"] = {"rule": "captured / failed with contact (>= 1 detection step) / failed without contact; share of the "
                                "300 benchmark episodes of the regime", "policies": {}}
    axes_d = []
    for i, regime in enumerate(REGIMES):
        ax = axes_at(Lm + i * (cw + gc), y2, cw, h2, sharey=axes_d[0] if axes_d else None)
        axes_d.append(ax)
        ax.grid(False)
        for y, tag in zip(ypos, labels):
            r = typo["benchmark"][tag][regime]
            assert r["n"] == 300 and r["captured"] + r["fail_contact"] + r["fail_no_contact"] == 300
            left = 0.0
            for key, ckey, _, col in SEGMENTS:
                v = 100 * r[key]
                ax.barh(y, v, left=left, height=0.78, color=col, ec="none", zorder=2)
                left += v
            nums["outcomes"]["policies"].setdefault(tag, {})[regime] = {
                "percent_captured": round(100 * r["share_captured"], 3), "percent_fail_contact": round(100 * r["share_fail_contact"], 3),
                "percent_fail_no_contact": round(100 * r["share_fail_no_contact"], 3), "n": r["n"], "captured": r["captured"],
                "fail_contact": r["fail_contact"], "fail_no_contact": r["fail_no_contact"],
                "contact_failures_median_detected_fraction": r["contact_failures_median_detected_fraction"]}
        for xv in (25, 50, 75):   # reading lines over the bars
            ax.axvline(xv, color="white", lw=0.6, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_ylim(max(ypos) + 0.6, -0.6)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "", "50", "", "100"])
        ax.set_yticks(ypos)
        if i == 0:
            ax.set_yticklabels([display_code(t) for t in labels])
        else:
            ax.tick_params(axis="y", labelleft=False)   # shared y axis: the policy codes on the first column only
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", length=2.5, pad=2)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        if i == 1:
            ax.set_xlabel("Episodes (%)", labelpad=2)   # one x label for the row; the regime is the column title
        ax.annotate(f"{CLASS_LABEL[regime]} sites", xy=(0, 1), xycoords="axes fraction", xytext=(0, D_COL_DY),
                    textcoords="offset points", ha="left", va="baseline", color=INK)
    axes_d[0].annotate("How the episodes end", xy=(0, 1), xycoords="axes fraction", xytext=(0, D_HEAD_DY),
                       textcoords="offset points", ha="left", va="baseline", fontweight="bold", color=INK)
    # the legend on the heading's line, centred on its text (baseline + 2.7 pt)
    axes_d[-1].legend(handles=[Patch(color=c, label=lab) for *_, lab, c in SEGMENTS], loc="center right",
                      bbox_to_anchor=(1.0, 1.0 + (D_HEAD_DY + 2.7) / (72 * h2)), ncol=3, frameon=False, handlelength=1.1,
                      handleheight=0.8, handletextpad=0.4, columnspacing=1.1, borderaxespad=0.0)

    # ---------------------------------------------------------------- (e) example tracks
    nums["examples"] = []
    maps = []
    for k, (ex, (head, sub, note)) in enumerate(zip(examples, titles)):
        ax = axes_at(xm + k * (pw + MAP_GAP_IN), y3, pw, pw, sharey=maps[0] if maps else None)
        maps.append(ax)
        ax.grid(False)
        e, (X, Y) = ex["_e"], (v / 1e3 for v in ex["_domain"])
        p = ex["_pos"][:, :2] / 1e3
        sx, sy = (v / 1e3 for v in e["source_m"][:2])
        ax.add_patch(Rectangle((0, 0), X, Y, fill=False, ec=MUTED, lw=0.5, zorder=1))
        ax.add_patch(Circle((sx, sy), CAPTURE_M / 1e3, fill=False, ls=(0, (2.2, 1.4)), lw=0.7, ec=INK, zorder=2))
        if ex["policy"] == "lawnmower":
            ax.plot(p[:, 0], p[:, 1], color=BASE_GREY, lw=0.6, zorder=3, solid_joinstyle="miter", solid_capstyle="butt")
        else:
            # one continuous line per run of steps with the same detection state (segment k: position k -> k+1),
            # the runs in contact drawn above the grey ones
            det = ex["_det"]
            cut = np.flatnonzero(np.diff(det.astype(int))) + 1
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(det)]):
                ax.plot(p[a:b + 1, 0], p[a:b + 1, 1], color=CONTACT if det[a] else NO_CONTACT, lw=0.65,
                        zorder=3.5 if det[a] else 3, solid_joinstyle="miter", solid_capstyle="butt")
        ax.plot(p[0, 0], p[0, 1], ls="none", marker="s", ms=3.8, mfc="white", mec=INK, mew=0.7, zorder=6)
        ax.plot(sx, sy, ls="none", marker="*", ms=7.5, mfc=INK, mec="white", mew=0.4, zorder=7)
        if ex["success"]:
            ax.plot(p[-1, 0], p[-1, 1], ls="none", marker="o", ms=3.6, mfc=INK, mec="white", mew=0.5, zorder=8)
        else:
            ax.plot(p[-1, 0], p[-1, 1], ls="none", marker="X", ms=5.0, mfc=INK, mec="white", mew=0.4, zorder=8)
        ax.set_xlim(-PAD_KM, MAP_LIM_KM + PAD_KM)
        ax.set_ylim(-PAD_KM, MAP_LIM_KM + PAD_KM)
        ax.set_aspect("equal", anchor="C")
        ax.set_xticks([0, 20, 40])
        ax.set_yticks([0, 20, 40])
        ax.tick_params(length=2.0, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        if k == 0:
            ax.set_ylabel("Northing (km)", labelpad=1.5)
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)   # shared y axis: ticks and title on (i) only
        # the x title on each map (a subfigure of its own), its top 0.16 in below the axes, where the row's single
        # centred "Easting (km)" stood
        ax.set_xlabel("Easting (km)")
        ax.xaxis.set_label_coords(0.5, -0.16 / pw)
        # the title lines, left-aligned on the box's left edge and top-aligned across the maps: head, sub, then the note
        # (contact steps, and the closest approach or the step from which the vehicle stays at the wall), which used to
        # be a text box inside the map; no "(e)" or "(i)" ahead of them (subcaption letters the maps, 5 Nov 2026)
        lines = [head, sub] + (note.split("\n") if note else [])
        dy0 = E_BASE_DY + (n_title - 1) * E_PITCH
        for n, txt in enumerate(lines):
            ax.annotate(txt, xy=(0, 1), xycoords=("data", "axes fraction"), xytext=(0.0, dy0 - n * E_PITCH),
                        textcoords="offset points", ha="left", va="baseline", color=INK)
        row = {k2: v for k2, v in ex.items() if not k2.startswith("_")}
        row.update({"policy_name": {"C4lag": "Delayed-Estimate", "D18M": "Single-Stage Baseline (18M)", "lawnmower": "Lawnmower (blind)"}[ex["policy"]],
                    "outcome": "captured" if ex["success"] else "battery_exhausted", "panel_title_lines": [head, sub], "panel_note": note,
                    "domain_km": [X, Y], "start_km": [round(v / 1e3, 3) for v in e["start_m"]], "source_km": [round(v / 1e3, 3) for v in e["source_m"]],
                    "track_file": str(ex["_file"].relative_to(PAPER_C.parents[1])),
                    "track_km": [[round(a, 3), round(b, 3)] for a, b in p],
                    "contact_per_step": None if ex["policy"] == "lawnmower" else "".join("1" if d else "0" for d in ex["_det"])})
        for key in ("edge_share", "path_length_km", "start_range_km", "closest_approach_km", "end_3d_range_km", "share_steps_moving_lt_50m"):
            row[key] = round(row[key], 4)
        nums["examples"].append(row)
    nums["examples_note"] = ("edge_share: share of the recorded positions within 250 m of a box wall; path_length_km: horizontal "
                             "length of the plotted track; closest_approach_km: smallest horizontal platform-source distance; "
                             "n_detected: steps with SNR >= 10 dB (null for the blind lawnmower); last_step_moving_ge_50m: the "
                             "last step with a horizontal move of at least 50 m; track_km: the plotted positions; "
                             "contact_per_step: 1 where the step's SNR >= 10 dB (segment k runs from position k to k+1)")

    handles = [
        Line2D([], [], ls="none", marker="s", ms=3.8, mfc="white", mec=INK, mew=0.7, label="Start"),
        Line2D([], [], ls="none", marker="*", ms=7.5, mfc=INK, mec="white", mew=0.4, label="Source"),
        Patch(fill=False, label="3 km capture circle"),
        Line2D([], [], color=CONTACT, lw=1.4, label="Detection"),
        Line2D([], [], color=NO_CONTACT, lw=1.4, label="No detection"),
        Line2D([], [], color=BASE_GREY, lw=1.0, label="Lawnmower"),
        Line2D([], [], ls="none", marker="X", ms=5.0, mfc=INK, mec="white", mew=0.4, label="Battery exhausted"),
        Line2D([], [], ls="none", marker="o", ms=3.6, mfc=INK, mec="white", mew=0.5, label="Captured"),
    ]
    leg_tracks = fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                            bbox_to_anchor=(0.5 * (Lm + W - Rm) / W, 0.03 / H), handler_map={Patch: HandlerCircle()},
                            handlelength=1.5, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.0)

    save(fig, NAME, exts=("pdf", "png"))
    # the subfigures: (a-c) the curves of a regime, (d) the outcome bars of all three regimes (one panel with its legend),
    # (e-h) the four maps; the two legends are strips without a letter
    save_panels(fig, [("legend_curves", [leg_curves])] + [(k, [a]) for k, a in zip("abc", axes_a)] + [("d", axes_d)]
                + [(k, [a]) for k, a in zip("efgh", maps)] + [("legend_tracks", [leg_tracks])], NAME)
    (OUT / f"{NAME}_numbers.json").write_text(compact_json(nums) + "\n")
    print("wrote", OUT / f"{NAME}_numbers.json")
    for r in nums["examples"]:
        print(f"  ({r['panel']}) {r['policy']} {r['site']} ep{r['episode']} seed {r['seed']} {r['outcome']} steps {r['steps']} "
              f"n_detected {r['n_detected']} edge {r['edge_share']:.3f} path {r['path_length_km']:.1f} km "
              f"closest {r['closest_approach_km']:.2f} km")


if __name__ == "__main__":
    main()
