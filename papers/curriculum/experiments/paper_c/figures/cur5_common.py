"""Shared by fig_cur5_results.py, fig_cur5_mismatch.py and make_cur5_table.py: one definition of every statistic, the
display style of every arm and pattern, the command line, and the marking of SYNTHETIC (mock) output.

Statistics (main text, Section IV-F). Seeds are the unit of analysis.
* IQM: the interquartile mean over seeds, scipy.stats.trim_mean(x, 0.25) (the middle three of five seeds).
* A group of sites (a regime, or all nine): each seed's score is the mean over the group's sites of its success at
  each site (each site counts once; with 100 episodes per site this is the pooled success), and the IQM is taken over
  those per-seed scores. Its 95 % interval is the stratified bootstrap of rliable (Agarwal et al., 2021): seeds are
  resampled with replacement independently within each site (stratum), the per-seed site means recomputed and the IQM
  taken, BOOT_REPS times; percentile interval. One site: the plain bootstrap over seeds.
  (rliable's default IQM pools the seed x site scores before trimming, which would trim whole sites, the hardest
  shallow sites first; the per-seed site mean keeps every site in every score.)
* Time to capture of an episode: its length if captured, else the 865-step limit. A seed's median time over a group
  is the median over the group's episodes; the IQM is over seeds.
* Cumulative share captured by step t: share of the group's episodes captured within t steps, per seed; the IQM over
  seeds at each t (non-decreasing, since each order statistic of non-decreasing curves is).
* Cost: a route's wall-clock hours = steps x seconds per step of each setting, summed over the arm and every earlier
  arm of its route up to the hand-over checkpoint (cost model of cur5_results_schema).
"""
from __future__ import annotations

import argparse
import math
import zlib
from pathlib import Path

import numpy as np

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
from style import DIRECT_COLOR, INK, MUTED
import cur5_results_schema as S

BOOT_REPS = 10_000
BOOT_SEED = 20261105

# ------------------------------------------------------------------------------------------------ display styles one
# colour and marker per arm in every panel of both figures; learned policies are always drawn with solid lines,
# classical patterns in grey with broken lines. Anchors from the earlier figures: S2 the paper's Range-independent
# green, S3d the Single-Stage Baseline red (style.DIRECT_COLOR), S4a the dark teal of the final curriculum policy. The
# other hues (Okabe-Ito and Tol) were chosen so that every pair of final policies differs by >= 25 CIELAB units in
# normal vision and in simulated deuteranopia and protanopia (Machado et al. 2009), each colour has >= 2:1 contrast on
# white, and every policy also differs from the patterns' grey; markers repeat the identity. 1 Dec 2026. ONE palette for
# the whole paper, read by every figure script from here: * colour is kept for the learned multi-site policies (stages
# and ablations); every reference method is neutral (grey or black, told apart by dash pattern and lightness); * Stage 0
# and Stage 1 (pre-training stages) are greys; Stage 2 teal green, Stage 3 blue, Stage 4A violet, Stage 4B magenta (no
# longer a lighter blue of Stage 3; was #56B4E9), Stage 4A no longer near-black (was #1C3434, which matched the black of
# the direct transit); * all ablations (random initialisation) share the vermilion ABLATION_COLOR, S3 (from S2-ablation)
# a dark rust. Checked with the dataviz validate_palette.js (--mode light --pairs all) on S2, S3, S4A, S4B, ablation,
# S3f2d: lightness band, chroma floor, CVD separation (worst all-pairs dE 10.1, deutan, S3/S4A) and normal-vision floor
# (worst 15.9) all pass; S2 is below 3:1 contrast on white (2.98), relieved by markers and direct labels.
ABLATION_COLOR = "#D55E00"       # S2-ablation and S3 (from S2-ablation) (Okabe-Ito vermilion); S3-ablation and S4-ablation
#                                  have their own colours since 6 Dec 2026 (ARM_STYLE)
ARM_STYLE = {
    "S0": {"color": "#8A8A8A", "marker": None, "thin_alpha": 0.65},
    "S1": {"color": "#3F3F3F", "marker": None},
    "S1d": {"color": "#8C564B", "marker": None},
    "S2": {"color": "#2CA58D", "marker": "o"},
    "S2d": {"color": ABLATION_COLOR, "marker": "v", "thin_alpha": 0.5},
    "S3": {"color": "#0072B2", "marker": "s"},
    "S3f2d": {"color": ABLATION_COLOR, "marker": "^"},   # 1 Dec 2026 (h): ablation family, own dash; was #8E3B00 (= gravel brown)
    "S3d": {"color": "#DDAA33", "marker": "X"},
    "S4a": {"color": "#5B21B6", "marker": "D"},
    "S4b": {"color": "#AA3377", "marker": "P", "thin_alpha": 0.55},
    "S4ad": {"color": "#7A1022", "marker": "d"},         # 6 Dec 2026: maroon. S2-ablation and S3 (from S2-ablation), one
    # line of training, keep the vermilion. Lightness L* 72 / 54 / 26; worst pair in simulated deuteranopia dE 16
    # (vermilion and yellow), each >= 2:1 contrast on white.
}
MARKER_SIZE = {"o": 4.6, "v": 5.0, "s": 4.2, "^": 5.0, "X": 5.2, "D": 3.9, "P": 5.2, "d": 4.6}
#: Reference methods (no training): neutral, told apart by lightness and dash pattern.
PATTERN_GREY = "#8C8C8C"         # lawnmower, spiral, expanding square (was #707070)
CRW_COLOR = "#4D4D4D"            # correlated random walk (was Tol purple #AA3377 in three figures, grey in two)
CRW_DASH = (0, (4.5, 1.3, 1.0, 1.3))   # its dash-dot pattern in every figure
TRANSIT_COLOR = INK              # direct transit to the source (oracle)
SUITE_COLOR = INK                # the domain-specific suites (nine policies, one per site)

#: 1 Dec 2026. Site groups in earth tones, apart from every stage colour: slate blue (deep water), ochre (sand shelf),
#: brown (gravel shelves), olive (shallow seas). validate_palette.js --mode light --pairs all: the four alone and with
#: S2, S3, S4A, S4B pass lightness, chroma, CVD (worst dE 9.9 deutan, olive/brown) and normal vision (worst 15.6,
#: S2/olive); slate blue and ochre are under 3:1 on white (markers carry a white edge and a shape per group). The groups
#: never share a figure with the ablation vermilion (olive and vermilion look alike to deuteranopes, dE 0.7; normal
#: vision 18.4).
GROUP_COLOR = {"deep": "#869AE3", "sand": "#E8A03D", "gravel": "#7F3D1F", "shallow": "#6C761E"}
#: Sound speed estimates (the estimate sets, the estimate of a pictogram) and measured values (observed profiles):
#: their own pair, used in Figs. 1 ("design"), "forecastcheck" and "sampling". Validator: both pass band, chroma and
#: contrast; CVD dE 7.7 (floor band: the measured curve also carries dots), normal 26.2.
ESTIMATE_COLOR = "#06899D"       # teal (was COLORS["primary"] #2E86AB, the old deep-water group colour)
MEASURED_COLOR = "#D163C8"       # orchid (was COLORS["warning"] #F18F01, the old sand-shelf group colour)
PATTERN_STYLE = {
    "lawnmower": {"ls": (0, (3.6, 1.6)), "marker": "s"},
    "spiral": {"ls": (0, (1.0, 1.3)), "marker": "o"},
    "expanding_square": {"ls": (0, (6.0, 1.5, 1.0, 1.5)), "marker": "D"},
    "lawnmower_gradient": {"ls": (0, (6.0, 1.4, 1.0, 1.4, 1.0, 1.4)), "marker": "^"},
}
BOUND_LABEL = "Straight run to success radius (bound)"   # fig_pcv4_search.STRAIGHT_LABEL
BOUND_STYLE = {"color": MUTED, "ls": "-.", "lw": 0.8}

#: 6 Dec 2026: ONE naming of stages and training paths for every figure and table. * Stage 4A (range-dependent, forecast
#: observed, from Stage 3) is now Stage 3B, and Stage 4B (range-independent, forecast observed, from Stage 2) is now
#: Stage 2B: each B stage branches from the stage it is named after. * Legends and table rows name the stages a policy
#: was trained through ("Stages 0 -> 1 -> 2", "Stage 2 only"), not "curriculum", "ablation" or "S2-ablation"; the word
#: "ablation" stays in captions and the text. * Marker SHAPE means the site group (regime) everywhere, as in the map of
#: the sites figure; colour means the policy (ARM_STYLE). The all-sites value has its own shape, ALL_SITES_MARKER,
#: filled; per-group values are hollow.
STAGE_NAME = {"S0": "Stage 0", "S1": "Stage 1", "S2": "Stage 2", "S3": "Stage 3", "S4a": "Stage 3B", "S4b": "Stage 2B"}
STAGE_PATH = {"S0": ("0",), "S1": ("0", "1"), "S1d": ("1",),
              "S2": ("0", "1", "2"), "S2n": ("1", "2"), "S2d": ("2",),
              "S3": ("0", "1", "2", "3"), "S3n": ("1", "2", "3"), "S3f2d": ("2", "3"), "S3d": ("3",),
              "S4a": ("0", "1", "2", "3", "3B"), "S4b": ("0", "1", "2", "2B"), "S4ad": ("3B",)}


def path_label(arm: str, tex: bool = False) -> str:
    """The training path of an arm: "Stages 0 -> 1 -> 2" or "Stage 2 only" (matplotlib mathtext arrows, or LaTeX with
    tex=True, for the generated tables)."""
    p = STAGE_PATH[arm]
    if len(p) == 1:
        return f"Stage~{p[0]} only" if tex else f"Stage {p[0]} only"
    arrow = "\\,$\\to$\\," if tex else " $\\rightarrow$ "
    return ("Stages~" if tex else "Stages ") + arrow.join(p)


REGIME_MARKER = {"deep": "o", "sand": "s", "gravel": "^", "shallow": "D"}   # = fig_paper_regimes.GROUPS
REGIME_LABEL = {"deep": "Deep water", "sand": "Sand shelf", "gravel": "Gravel shelf", "shallow": "Shallow sea"}
ALL_SITES_MARKER = "p"            # pentagon: all nine sites together
ALL_SITES_LABEL = "All sites"


def msize(marker: str | None, scale: float = 1.0) -> float:
    return MARKER_SIZE.get(marker, 4.5) * scale


def label_color(color: str) -> str:
    """The colour for a direct label of an arm: the arm's colour, darkened just enough (hue kept) when it is lighter
    than relative luminance 0.35, about 2.6:1 contrast on white, the floor used for 8 pt labels here."""
    from matplotlib.colors import to_hex, to_rgb

    rgb = np.array(to_rgb(color))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lum = float(lin @ [0.2126, 0.7152, 0.0722])
    if lum <= 0.35:
        return color
    k = 1.0 - math.sqrt(0.35 / lum)   # darken towards black until the luminance is about 0.35
    return to_hex(rgb * (1 - k))


# ------------------------------------------------------------------------------------------------ command line, mock
def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--mock", action="store_true", help="draw from the SYNTHETIC mock data (watermarked)")
    ap.add_argument("--results", metavar="JSON", help=f"real results file (default {S.REAL_PATH})")
    ap.add_argument("--out", metavar="DIR", help="write here instead of the paper's folder (testing)")


def banner(what: str) -> None:
    bar = "!" * 100
    print(f"{bar}\n!!  {S.MOCK_WARNING}\n!!  {what} is drawn from mock_results(): INVENTED numbers for layout only.\n"
          f"!!  Every figure is watermarked and every table number wrapped in \\mockval; never cite any of it.\n{bar}")


def prepare(args, what: str) -> dict:
    """Load the data the command line asks for; in mock mode print the warning and dump the mock JSON."""
    if args.out:
        style.OUT = Path(args.out)
    if args.mock:
        banner(what)
        print("wrote", S.write_mock_dump(), "(mock data, for inspection)")
    return S.load_results(args.mock, args.results)


def add_mock_watermark(fig, axes=()) -> None:
    """The guard on mock output: one large diagonal 'ILLUSTRATIVE SYNTHETIC DATA - NOT RESULTS' across the whole
    figure, semi-transparent in front of everything, plus a faint 'SYNTHETIC DATA' behind the data of each axes in
    ``axes`` so that a cropped panel still carries the mark. Drawn as vector text paths, not Text objects, so the
    layout checks of style.save() are not disturbed."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    prop = FontProperties(family="serif", weight="bold")
    W, H = fig.get_size_inches()
    # Inches from the lower left of the figure, through transFigure rather than fig.dpi_scale_trans: a cropped save
    # (bbox_inches, as style.save_panels writes each subfigure; 5 Nov 2026) shifts transFigure but not dpi_scale_trans,
    # which would move the stamps off their panel. The same mapping in the whole figure.
    inches = Affine2D().scale(1.0 / W, 1.0 / H) + fig.transFigure

    def stamp(text, cx, cy, w, h, fill, frac, zorder, ax=None):
        tp = TextPath((0, 0), text, size=1.0, prop=prop)
        bb = tp.get_extents()
        ang = math.atan2(h, w)
        c, s = math.cos(ang), math.sin(ang)
        k = frac * min(w / (bb.width * c + bb.height * s), h / (bb.width * s + bb.height * c))
        tr = (Affine2D().translate(-(bb.x0 + bb.width / 2), -(bb.y0 + bb.height / 2)).scale(k).rotate(ang)
              .translate(cx, cy) + inches)
        patch = PathPatch(tp, transform=tr, facecolor=fill, edgecolor="none", zorder=zorder, clip_on=False)
        (ax.add_artist if ax is not None else fig.add_artist)(patch)

    for ax in axes:
        p = ax.get_position()
        stamp("SYNTHETIC DATA", (p.x0 + p.width / 2) * W, (p.y0 + p.height / 2) * H, p.width * W, p.height * H,
              (0.85, 0.10, 0.10, 0.07), 0.80, 0.4, ax)
    stamp(S.MOCK_WARNING, W / 2, H / 2, W, H, (0.85, 0.10, 0.10, 0.20), 0.93, 1000)


def output_name(name: str, mock: bool, kind: str = "numbers") -> str:
    """The figure and table keep their names in both modes (the paper does not change); the numbers file of a mock
    run is suffixed so it can never be read as results."""
    return f"{name}_{kind}_MOCK.json" if mock else f"{name}_{kind}.json"


def write_numbers(nums: dict, name: str, mock: bool) -> Path:
    """Every plotted or tabulated value: figures/generated/<name>_numbers.json for real data; for mock data
    experiments/paper_c/output/<name>_numbers_MOCK.json, beside the mock dump and outside the paper's folder."""
    if mock:
        nums = {"_WARNING": S.MOCK_WARNING, "mock": True, **nums}
    path = (S.MOCK_DUMP_PATH.parent if mock else style.OUT) / output_name(name, mock)
    path.write_text(S.compact_json(jsonable(nums)) + "\n")
    print("wrote", path)
    return path


# ------------------------------------------------------------------------------------------------ statistics
def iqm(x, axis: int = -1):
    """Interquartile mean along ``axis``: trim floor(n/4) values from each end (scipy.stats.trim_mean(x, 0.25))."""
    x = np.sort(np.asarray(x, dtype=float), axis=axis)
    n = x.shape[axis]
    k = int(math.floor(0.25 * n))
    return np.take(x, np.arange(k, n - k), axis=axis).mean(axis=axis)


def _rng(label: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([BOOT_SEED, zlib.crc32(label.encode())]))


def strat_boot_iqm(matrix, label: str, reps: int = BOOT_REPS) -> tuple[float, float, float]:
    """IQM over seeds of the per-seed mean over strata (columns), with the stratified bootstrap 95 % interval.

    ``matrix`` is (n_seeds, n_strata); one column gives the plain bootstrap over seeds.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim == 1:
        m = m[:, None]
    if m.size == 0:
        return float("nan"), float("nan"), float("nan")
    n, T = m.shape
    if n == 0 or T == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(iqm(m.mean(axis=1)))
    if n < 2:
        return point, float("nan"), float("nan")
    idx = _rng(label).integers(0, n, size=(reps, n, T))
    boots = iqm(m[idx, np.arange(T)[None, None, :]].mean(axis=2), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


# ------------------------------------------------------------------------------------------------ benchmark
def max_steps(R: dict) -> int:
    return int(R["episode"]["max_steps"])


def regime_sites(R: dict, regime: str | None) -> list[str]:
    """The sites of a regime, or all nine (None), in display order."""
    return [s for s in S.SITES if regime is None or R["sites"][s]["regime"] == regime]


def policy_seeds(R: dict, policy: str, cond: str | None = None) -> list[str]:
    """Seeds with benchmark data for the policy (and, given ``cond``, that condition at every site)."""
    cells = R["benchmark"]["policies"].get(policy, {})
    return [s for s in R["seeds"] if s in cells and (cond is None or all(cond in cells[s][site] for site in S.SITES))]


def cell_rate(cell: dict) -> float:
    return cell["captures"] / cell["n"]


def cell_times(cell: dict, limit: int) -> np.ndarray:
    """Time to capture per episode, a failure counted at the step limit."""
    s, L = np.asarray(cell["success"], bool), np.asarray(cell["length"], float)
    return np.where(s, L, float(limit))


def policy_cells(R: dict, policy: str, seed: str, cond: str, sites: list[str]) -> list[dict]:
    return [R["benchmark"]["policies"][policy][seed][s][cond] for s in sites]


def pattern_cells(R: dict, pid: str, sites: list[str]) -> list[dict]:
    return [R["benchmark"]["patterns"][pid]["sites"][s] for s in sites]


def success_matrix(R: dict, policy: str, cond: str, sites: list[str]) -> np.ndarray:
    """(n_seeds, n_sites) success rates."""
    return np.array([[cell_rate(c) for c in policy_cells(R, policy, seed, cond, sites)]
                     for seed in policy_seeds(R, policy, cond)])


def success_iqm(R: dict, policy: str, cond: str, regime: str | None) -> tuple[float, float, float]:
    """IQM success (0-1) over seeds for a regime (None: all nine sites), with the stratified bootstrap interval."""
    sites = regime_sites(R, regime)
    return strat_boot_iqm(success_matrix(R, policy, cond, sites), f"success/{policy}/{cond}/{regime}")


def delta_iqm(R: dict, policy: str, sites: list[str], label: str) -> tuple[float, float, float]:
    """IQM over seeds of success(estimate observed) - success(true observed), paired on the same episodes."""
    seeds = [s for s in policy_seeds(R, policy, "estimate") if s in policy_seeds(R, policy, "true")]
    d = np.array([[cell_rate(R["benchmark"]["policies"][policy][seed][site]["estimate"])
                   - cell_rate(R["benchmark"]["policies"][policy][seed][site]["true"]) for site in sites] for seed in seeds])
    return strat_boot_iqm(d, f"delta/{policy}/{label}")


def pattern_success(R: dict, pid: str, regime: str | None) -> float:
    cells = pattern_cells(R, pid, regime_sites(R, regime))
    return float(np.mean([cell_rate(c) for c in cells]))


def arrival(cells: list[dict], limit: int) -> np.ndarray:
    """Share of the cells' episodes captured within t steps, t = 0..limit."""
    L = np.concatenate([np.asarray(c["length"])[np.asarray(c["success"], bool)] for c in cells])
    n = sum(c["n"] for c in cells)
    counts = np.bincount(np.clip(L.astype(int), 0, limit), minlength=limit + 1)
    return np.cumsum(counts) / n


def policy_arrival_iqm(R: dict, policy: str, cond: str, regime: str | None) -> np.ndarray:
    sites, lim = regime_sites(R, regime), max_steps(R)
    curves = np.array([arrival(policy_cells(R, policy, seed, cond, sites), lim) for seed in policy_seeds(R, policy, cond)])
    return iqm(curves, axis=0)


def pattern_arrival(R: dict, pid: str, regime: str | None) -> np.ndarray:
    return arrival(pattern_cells(R, pid, regime_sites(R, regime)), max_steps(R))


def straight_arrival(R: dict, regime: str | None) -> np.ndarray:
    """Share of the episodes a straight run would have captured by step t: the bound on every curve."""
    sites, lim = regime_sites(R, regime), max_steps(R)
    k = np.concatenate([S.straight_steps(R["benchmark"]["episodes"][s]["start_range_m"]) for s in sites])
    counts = np.bincount(np.clip(k, 0, lim), minlength=lim + 1)
    return np.cumsum(counts) / k.size


def median_time_per_seed(R: dict, policy: str, cond: str, regime: str | None) -> np.ndarray:
    sites, lim = regime_sites(R, regime), max_steps(R)
    return np.array([np.median(np.concatenate([cell_times(c, lim) for c in policy_cells(R, policy, seed, cond, sites)]))
                     for seed in policy_seeds(R, policy, cond)])


def pattern_median_time(R: dict, pid: str, regime: str | None) -> float:
    lim = max_steps(R)
    return float(np.median(np.concatenate([cell_times(c, lim) for c in pattern_cells(R, pid, regime_sites(R, regime))])))


def captured_within(cells: list[dict], steps: int, limit: int) -> float:
    """Share of the cells' episodes captured within ``steps`` (``limit``: the episode step limit)."""
    return float(arrival(cells, limit)[steps])


# ------------------------------------------------------------------------------------------------ training and cost
def arm_seed_records(R: dict, arm: str) -> dict:
    return R["arms"].get(arm, {}).get("seeds", {})


def route_cost_hours(R: dict, arm: str, seed: str, upto: int | None = None) -> float:
    """Wall-clock hours of the route to ``arm`` at cumulative step ``upto`` (default: its end), every earlier arm up to
    its hand-over checkpoint included."""
    a = R["arms"][arm]
    r = a["seeds"][seed]
    upto = r["end_step"] if upto is None else upto
    own = (upto - r["start_step"]) * R["cost_model"]["seconds_per_step"][a["setting"]] / 3600.0
    return own + (route_cost_hours(R, a["parent"], seed, r["start_step"]) if a["parent"] else 0.0)


def cost_iqm(R: dict, arm: str) -> tuple[float, float, float]:
    seeds = list(arm_seed_records(R, arm))
    return strat_boot_iqm(np.array([route_cost_hours(R, arm, s) for s in seeds]), f"cost/{arm}")


def promotion_summary(R: dict, arm: str) -> dict:
    """Cumulative steps to promotion per seed; a seed without promotion is counted at its end step (censored)."""
    recs = arm_seed_records(R, arm)
    steps = {s: r["promotion_step"] for s, r in recs.items()}
    vals = np.array([v if v is not None else recs[s]["end_step"] for s, v in steps.items()], dtype=float)
    n_prom = sum(v is not None for v in steps.values())
    return {"per_seed": steps, "n_seeds": len(steps), "n_promoted": n_prom, "censored": n_prom < len(steps),
            "iqm": float(iqm(vals)) if vals.size else float("nan")}


def arm_curves(R: dict, arm: str) -> list[dict]:
    out = []
    for seed, r in arm_seed_records(R, arm).items():
        c = np.array([[e[0], e[1]] for e in r["curve"]], dtype=float)
        promo = r["promotion_step"]
        ps = float(c[np.searchsorted(c[:, 0], promo), 1]) if promo is not None else None
        out.append({"seed": seed, "steps": c[:, 0], "success": c[:, 1], "start": r["start_step"], "end": r["end_step"],
                    "promotion_step": promo, "promotion_success": ps})
    return out


def arm_iqm_curve(R: dict, arm: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The IQM training curve of an arm: each seed's curve on its own steps (since its start), interpolated to the
    evaluation grid, IQM over seeds at each step, drawn from the IQM of the seeds' start steps. A seed whose arm has
    ended holds its last evaluation, so the curve runs to the longest seed (a plateau stays at its level), except that
    an arm whose every seed ends at promotion stops at the IQM promotion step: the curve then reaches the level its
    seeds promoted at instead of stopping at the first seed's promotion, without implying training after promotion."""
    curves = arm_curves(R, arm)
    if len(curves) < 2:
        return None
    interval = R["evaluation"]["interval_steps"][R["arms"][arm]["setting"]]
    t0 = max(float(c["steps"][0] - c["start"]) for c in curves)
    t1 = max(float(c["steps"][-1] - c["start"]) for c in curves)
    if t1 <= t0:
        return None
    grid = np.arange(t0, t1 + 0.5 * interval, interval)
    y = iqm(np.array([np.interp(grid, c["steps"] - c["start"], c["success"]) for c in curves]), axis=0)  # np.interp holds the last value
    x = float(iqm([c["start"] for c in curves])) + grid
    recs = arm_seed_records(R, arm)
    if all(r["end_reason"] == "promotion" and r["promotion_step"] is not None for r in recs.values()):
        keep = x <= float(iqm([r["promotion_step"] for r in recs.values()])) + 0.5 * interval
        x, y = x[keep], y[keep]
    return x, y


# ------------------------------------------------------------------------------------------------ direct labels
#: candidate label offsets (points) around an anchor, in order of preference: (dx, dy, ha, va)
AROUND = [(5, 0, "left", "center"), (-5, 0, "right", "center"), (0, 5, "center", "bottom"), (0, -5, "center", "top"),
          (4, 4, "left", "bottom"), (4, -4, "left", "top"), (-4, 4, "right", "bottom"), (-4, -4, "right", "top"),
          (9, 0, "left", "center"), (-9, 0, "right", "center"), (0, 9, "center", "bottom"), (0, -9, "center", "top"),
          (8, 8, "left", "bottom"), (8, -8, "left", "top"), (-8, 8, "right", "bottom"), (-8, -8, "right", "top")]


def place_labels(ax, items: list[dict], avoid_pts=None, avoid_boxes=(), candidates=AROUND, halo: bool = True) -> list:
    """Greedy direct labels: each item {x, y (data), text, color[, candidates]} takes the first candidate offset whose
    box stays inside the axes and clears the labels already placed, ``avoid_boxes`` (display Bboxes: markers, other
    text) and the display points ``avoid_pts`` (sampled lines); if none is clear, the least-obstructed one."""
    import matplotlib.patheffects as pe

    fig = ax.figure
    rend = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(rend)
    pts = np.zeros((0, 2)) if avoid_pts is None or len(avoid_pts) == 0 else np.asarray(avoid_pts, dtype=float)
    placed, texts = [], []
    for it in items:
        best = None
        for k, (dx, dy, ha, va) in enumerate(it.get("candidates", candidates)):
            t = ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            color=it["color"], zorder=9, annotation_clip=False)
            if halo:
                t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
            bb = t.get_window_extent(rend).padded(1.0)
            pen = 0.0
            if bb.x0 < axbb.x0 or bb.x1 > axbb.x1 or bb.y0 < axbb.y0 or bb.y1 > axbb.y1:
                pen += 1000
            pen += 1000 * sum(bb.overlaps(p) for p in placed) + 100 * sum(bb.overlaps(b) for b in avoid_boxes)
            if pts.size:
                pen += 4 * int(((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum())
            score = pen + 0.5 * k
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, t, bb, pen)
            else:
                t.remove()
            if pen == 0:
                break
        placed.append(best[2])
        texts.append(best[1])
        if best[3] >= 100:
            print(f"  note: label {it['text']!r} placed with obstruction score {best[3]:g}")
    return texts


def marker_box(ax, x, y, size_pt: float):
    """Display box of a marker of ``size_pt`` points at data (x, y)."""
    from matplotlib.transforms import Bbox

    px, py = ax.transData.transform((x, y))
    h = 0.5 * size_pt * ax.figure.dpi / 72.0 + 1.0
    return Bbox([[px - h, py - h], [px + h, py + h]])


def line_points(ax, x, y, spacing_px: float = 3.0) -> np.ndarray:
    """Display points every ``spacing_px`` along a data polyline (obstacles for place_labels)."""
    P = ax.transData.transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.hypot(*(b - a)) // spacing_px))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def jsonable(x):
    """Numbers JSON helper: numpy scalars and arrays to plain Python, floats rounded to 6 digits."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x

