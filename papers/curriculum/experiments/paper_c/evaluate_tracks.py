#!/usr/bin/env python
"""Track-recording evaluation on the held-out episodes (claim D: grid search in shallow water, homing in deep).

Builds the environment exactly as experiments/paper_c/evaluate_heldout.py:96-100 does (the site ocean of
sites.ocean_block, build_v32_configs.cached_pe with mode 'full' in the Range-dependent setting,
DummyVecEnv(Monitor(gym.make('Marlin-v3'))), episode i reset by env.seed(seed_base + i); env.reset(),
deterministic predict), so every episode pairs with the same episode of a held-out cell. The code of
evaluate_heldout.py is copied here, not imported, and that file is not modified. The one addition is an
info-copying wrapper between gym.make and Monitor that puts the post-step platform position and the
action into info, so the terminal position is recorded before the VecEnv auto-reset; it draws no random
numbers.

Modes
  real   the policy as evaluated in the held-out cell (capture on, real PE);
  blind  the "B track": the env instance's _run_propagation is stubbed to return PL = 1000 dB (SNR far
         below 0, observed as 0) and termination.min_range_m = 0 disables capture (termination.py:39),
         through the load_config overrides; the start rule max(3 min_range, 0.25 min(X, Y)) is unchanged
         (asserted), so the episode draws are the cell's. The policy runs all 864 steps without hearing;
  mask   real PE but the SNR history entries of the observation are zeroed before the policy sees them,
         capture off. Gate T0c: mask and blind must give identical actions and positions. Learned policies
         only: baselines are refused (contact_investigation*, gradient, lawnmower_gradient and bayes_myopic
         read platform.info_history, which mask mode does not zero).
Blind and mask mode also refuse the privileged oracle and greedy_pd (they read the source position), the
stock lawnmower without an explicit track_spacing_m and lawnmower_gradient (their spacing would follow the
overridden min_range_m = 0).
In every mode the SNR history entries of each observation are checked against the normalised info['snr']
history before the policy acts (they sit at indices obs_dim - 4h + 3 + 4j; 46, 50, ..., 82 for the 83-D
and 14, ..., 50 for the 51-D observation).

Policies: --model <PPO zip> (default: the cell's model) or --baseline NAME with --param k=v (and the
shorthands --track-spacing-m, --margin-m, --sweep-axis). NAME is any marlin.baselines create_baseline
name (oracle, random, lawnmower, spiral, gradient, contact_investigation, random_search, expanding_square,
sector_search, barrier_patrol, greedy_pd, bayes_myopic, lawnmower_gradient) or one defined here:
  lawnmower_fixed              LawnmowerPolicy with the ocean's own extent (the stock class reads the stale
                               40 km cfg.ocean.domain, src/marlin/baselines/policies.py:291-300); defaults
                               corner_start=True, sweep_axis='y', margin 5 % of the extent, spacing
                               S* = (L - 2m) / ceil((L - 2m) / W), W = 2 sqrt(3000^2 - dz^2);
  contact_investigation_fixed  ContactInvestigationPolicy with its sweep replaced by lawnmower_fixed;
  crw                          correlated random walk, heading-bin steps 0 / +-1 / +-2 with p 0.5 / 0.2 / 0.05,
                               level, heading redrawn at walls;
  transit                      one constant level heading (param heading_bin 0..15).
Stochastic baselines (random, random_search, gradient, crw) get a fresh instance per episode seeded
1000 r + episode for each r of --rng-seeds.

LawnmowerFixed's automatic margin is per axis (0.05 X, 0.05 Y), the edges of the source box.

Output: <out>/<label>.json, label <policy>_<site>_<block>_<rd|ri>_<observed/lag>_<freq>hz[_sl<dB>][_noseabed]_<mode>
[_ep<a>-<b>][_r<a>-<b>], with per-episode tracks (pos[0..T] incl. the terminal position, snr, action,
3-D range, reward), the reset reading, first-contact steps and outcome, plus the site's water-depth grid
(250 m) for experiments/paper_c/track_metrics.py.

Usage (run from the repository root):
  python -I experiments/paper_c/evaluate_tracks.py --cell s44_M2_persian_gulf_eval_rd_lag90 --mode real --episodes 0-9
  python -I experiments/paper_c/evaluate_tracks.py --cell s44_M2_persian_gulf_eval_rd_lag90 --mode blind
  python -I experiments/paper_c/evaluate_tracks.py --cell s44_M2_persian_gulf_eval_rd_lag90 --baseline lawnmower_fixed \
      --param track_spacing_m=5657 --param margin_m=2200 --param sweep_axis=y --param corner_start=true --mode real
  python -I experiments/paper_c/evaluate_tracks.py --cell s44_M2_persian_gulf_eval_rd_lag90 --mode blind --rng-seeds 0-2 \
      --spec lawnmower_fixed:track_spacing_m=5657,margin_m=2200,sweep_axis=x --spec spiral:track_spacing_m=5657,centre_on_domain=true \
      --spec expanding_square:track_spacing_m=6000,margin_m=1500 --spec random_search:leg_m=20000 --spec crw --spec random \
      --spec transit:heading_bin=0
  (several --spec run one after the other on one environment, one output file each; the cell's model is not loaded)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "paper_b" / "configs"))
import sites  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("paper_c.tracks")

HELDOUT = HERE / "output" / "heldout"
GRID_CELL_M = 250.0
SEEDED_BASELINES = {"random", "random_search", "gradient", "crw"}
BLIND_PL_DB = 1000.0
# Baselines that read detections or SNR from platform.info_history (patterns.py:447-449, 615;
# policies.py:444, 517): mask mode zeroes only the observation, so they would still hear.
INFO_HISTORY_BASELINES = {"contact_investigation", "contact_investigation_fixed", "gradient", "lawnmower_gradient", "bayes_myopic"}
# Baselines that read the true source position (policies.py:185; patterns.py:759): they have no B track.
PRIVILEGED_BASELINES = {"oracle", "greedy_pd"}
# Waypoint patterns whose default spacing is termination.min_range_m `or` 3000 (patterns.py:131-132).
CAPTURE_DEFAULT_PATTERNS = {"spiral", "expanding_square", "sector_search", "barrier_patrol"}


def env_tag(observed: str, lag_max, freq: float, sl, real_seabed: bool) -> str:
    """Observed-profile, lag, frequency (and source level / seabed) tags of the output label, so cells that
    differ only in those (e.g. s44_SHLAG_grand_banks_50hz_sl170_lag30 and _lag7) cannot overwrite each other."""
    ot = (f"lag{float(lag_max):g}" if lag_max is not None else "lagged") if observed == "lagged" else str(observed)
    t = f"{ot}_{float(freq):g}hz"
    if sl is not None:
        t += f"_sl{float(sl):g}"
    if not real_seabed:
        t += "_noseabed"
    return t


def check_mode_policies(mode: str, specs: list[dict], base_min_range: float) -> str | None:
    """Why a (mode, baseline) combination is invalid, or None. Mask mode is defined for learned policies
    only (gate T0c). In blind and mask mode termination.min_range_m is overridden to 0, so a baseline that
    derives its geometry from it would not run its real plan."""
    if mode not in ("blind", "mask"):
        return None
    for sp in specs:
        b, prm = sp["baseline"], sp["params"]
        if not b:
            continue
        if mode == "mask":
            why = (f"{b} reads detections / SNR from platform.info_history, which mask mode does not zero, so it would still hear"
                   if b in INFO_HISTORY_BASELINES else "baselines get their B track from --mode blind")
            return f"--mode mask is for learned policies only (T0c): {why}"
        if b in PRIVILEGED_BASELINES:
            return f"{b} reads the true source position: it has no blind (B) track"
        if b == "lawnmower_gradient":
            return ("lawnmower_gradient builds a stock LawnmowerPolicy without track_spacing_m (policies.py:502), whose spacing "
                    "max(3 min_range, turn_steps step) would follow the B override min_range_m = 0 (1 km instead of 9 km)")
        if b == "lawnmower" and prm.get("track_spacing_m") in (None, "auto"):
            return ("the stock lawnmower without track_spacing_m derives its spacing from termination.min_range_m, which "
                    "blind/mask mode sets to 0: give --param track_spacing_m=<m> (or use lawnmower_fixed)")
        if b in CAPTURE_DEFAULT_PATTERNS and prm.get("track_spacing_m") is None and abs(base_min_range - 3000.0) > 1e-6:
            return (f"{b} without track_spacing_m falls back to 3000 m under the B override, but this environment's "
                    f"min_range_m is {base_min_range:.0f} m: give --param track_spacing_m=<m>")
    return None


# ── copied from experiments/paper_c/evaluate_heldout.py:40-60 (not imported) ───────────────────────
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


def site_ocean(site: str, block: str, scale: float, range_dependent: bool = False, observed: str = "median",
               lag_days_max: float | None = None, real_seabed: bool = False) -> dict:
    from build_v32_configs import atl3_ocean

    pool_key = {"train": "pool_train", "eval": "pool_eval", "full": "pool_full"}[block]
    if site == "atl3" and not range_dependent and not real_seabed and observed == "median":
        o = atl3_ocean(scale)
        o["ssp_mismatch"]["profile_cache"] = str(Path(sites.SITES["atl3"][pool_key]).resolve().relative_to(sites.REPO))
        return o
    return sites.ocean_block(site, scale, pool=pool_key, range_dependent=range_dependent, observed=observed,
                             lag_days_max=lag_days_max, real_seabed=real_seabed)
# ── end of copied code ────────────────────────────────────────────────────────────────────────────────


def free_memory_gb() -> float | None:
    """Free + inactive + speculative pages (macOS vm_stat), the figure of the run rules."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page = int(m.group(1))
    tot = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative"):
        m = re.search(rf"{key}:\s+(\d+)\.", out)
        if m:
            tot += int(m.group(1))
    return tot * page / 1e9


def peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def parse_list(spec: str | None, default: list[int]) -> list[int]:
    if spec is None:
        return default
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def parse_params(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v.strip()
    return out


def load_cell(label: str | None) -> dict | None:
    if not label:
        return None
    p = Path(label)
    if not p.exists():
        p = HELDOUT / (label if label.endswith(".json") else f"{label}.json")
    return json.loads(p.read_text())


# ── baselines defined for claim D ─────────────────────────────────────────────────────────────────────
_CLASSES: dict = {}


def _baseline_classes() -> dict:
    if _CLASSES:
        return _CLASSES
    from marlin.baselines.patterns import ContactInvestigationPolicy
    from marlin.baselines.policies import BasePolicy, LawnmowerPolicy, _closest_heading_action

    class LawnmowerFixed(LawnmowerPolicy):
        """LawnmowerPolicy whose bounds are the ocean's own extent, as WaypointPatternPolicy's are
        (src/marlin/baselines/patterns.py:106-112). track_spacing_m None or 'auto' gives
        S* = (L - 2m) / ceil((L - 2m) / W) across the lanes, W = 2 sqrt(R^2 - dz^2), with dz between the
        platform's start depth and the typical source depth min(500, half the median water depth)."""

        def __init__(self, env, capture_radius_m: float = 3000.0, **kw):
            sp = kw.get("track_spacing_m")
            self._auto = sp is None or sp == "auto"
            if self._auto:
                kw["track_spacing_m"] = None
            self._margin_auto = kw.get("margin_m") is None      # None: 5 % of the extent, the source-box edge
            if self._margin_auto:
                kw["margin_m"] = 0.0                            # placeholder, set in _domain_bounds
            self._R = float(capture_radius_m)
            super().__init__(env, **kw)
            self.spacing_used_m = None
            self.margin_used_m = None

        def _domain_bounds(self):
            """Per-axis margins: automatic 0.05 X and 0.05 Y, the edges of the source box
            (marlin_env.py:575-582; differs only at the 43 x 45 km Celtic Sea), or the explicit margin_m."""
            raw = self.unwrapped_env
            xmax, ymax = float(raw.ocean.x_size), float(raw.ocean.y_size)
            if self._margin_auto:
                mx, my = 0.05 * xmax, 0.05 * ymax
            else:
                mx = my = float(self.margin_m)
            mx, my = max(0.0, min(mx, 0.45 * xmax)), max(0.0, min(my, 0.45 * ymax))
            self.margin_used_m = [mx, my]
            return mx, xmax - mx, my, ymax - my

        def _build_waypoints(self):
            if self._auto:
                raw = self.unwrapped_env
                xmin, xmax, ymin, ymax = self._domain_bounds()
                L = (xmax - xmin) if self.sweep_axis == "y" else (ymax - ymin)
                zsrc = typical_source_depth(raw)
                dz = abs(float(raw.platform.position[2]) - zsrc)
                W = 2.0 * math.sqrt(max(self._R ** 2 - dz ** 2, 1.0))
                self.track_spacing_m = L / math.ceil(L / W)
            self.spacing_used_m = float(self.track_spacing_m)
            super()._build_waypoints()

    class ContactInvestigationFixed(ContactInvestigationPolicy):
        """ContactInvestigationPolicy with its coverage sweep replaced by LawnmowerFixed (the parent
        builds a stock LawnmowerPolicy, patterns.py:432-436)."""

        def __init__(self, env, track_spacing_m: float, square_legs: int = 12, margin_m: float | None = None,
                     target_depth_m: float | None = None, capture_radius_m: float = 3000.0):
            super().__init__(env, track_spacing_m=float(track_spacing_m), square_legs=square_legs, margin_m=0.0,
                             target_depth_m=target_depth_m)
            self._sweep = LawnmowerFixed(env, capture_radius_m=capture_radius_m, track_spacing_m=float(track_spacing_m),
                                         margin_m=margin_m, sweep_axis="y", corner_start=True, target_depth_m=target_depth_m)

    class CRWPolicy(BasePolicy):
        """Correlated random walk on the 16 level headings: each step the heading bin moves by 0, +-1,
        +-2 with probabilities 0.5, 0.2 each, 0.05 each; a heading that would leave less than a quarter
        step at a wall is redrawn uniformly. turn_probs (optional, 21 Nov 2026): the probabilities of a
        change of -2, -1, 0, +1, +2 bins in place of those; None is the reference walk, unchanged."""

        TURN_PROBS = (0.05, 0.2, 0.5, 0.2, 0.05)

        def __init__(self, env, seed: int | None = None, turn_probs=None):
            super().__init__(env)
            self._rng = np.random.default_rng(seed)
            self._h = None
            self._p = [float(x) for x in (self.TURN_PROBS if turn_probs is None else turn_probs)]
            assert len(self._p) == 5 and min(self._p) >= 0.0 and abs(sum(self._p) - 1.0) < 1e-9, self._p

        def reset(self):
            self._h = None

        def act(self, obs):
            raw = self.unwrapped_env
            if self._h is None:
                self._h = int(self._rng.integers(16))
            else:
                self._h = (self._h + int(self._rng.choice([-2, -1, 0, 1, 2], p=self._p))) % 16
            step = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)
            p = np.asarray(raw.platform.position[:2], float)
            for _ in range(32):
                th = math.radians(22.5 * self._h)
                q = np.clip(p + step * np.array([math.cos(th), math.sin(th)]), [0.0, 0.0], [raw.ocean.x_size, raw.ocean.y_size])
                if np.hypot(*(q - p)) >= 0.25 * step:
                    break
                self._h = int(self._rng.integers(16))
            return _closest_heading_action(self.env, math.radians(22.5 * self._h))

    class TransitPolicy(BasePolicy):
        """One constant level heading for the whole episode (Paper A's straight-line transit, for every bin)."""

        def __init__(self, env, heading_bin: int = 0):
            super().__init__(env)
            self.heading_bin = int(heading_bin)

        def act(self, obs):
            return _closest_heading_action(self.env, math.radians(22.5 * self.heading_bin))

    _CLASSES.update(lawnmower_fixed=LawnmowerFixed, contact_investigation_fixed=ContactInvestigationFixed, crw=CRWPolicy,
                    transit=TransitPolicy)
    return _CLASSES


def typical_source_depth(raw) -> float:
    """min(source random_depth_m, half the median water depth of the source box), from the bathymetry only."""
    X, Y = float(raw.ocean.x_size), float(raw.ocean.y_size)
    g = np.linspace(0.05, 0.95, 41)
    pts = np.array([[X * a, Y * b] for a in g for b in g])
    water = np.minimum(float(raw.ocean.z_size), np.asarray(raw.ocean._bathy_interp(pts), float))
    fixed = raw.cfg.source.random_depth_m
    fixed = 500.0 if fixed is None else float(fixed)
    return float(min(fixed, 0.5 * float(np.median(water))))


def make_baseline(name: str, env1, params: dict, seed: int | None, capture_radius_m: float):
    cls = _baseline_classes()
    kw = dict(params)
    if name in SEEDED_BASELINES:
        kw["seed"] = seed
    if name in ("lawnmower_fixed", "contact_investigation_fixed"):
        kw.setdefault("capture_radius_m", capture_radius_m)
    if name == "lawnmower_fixed":
        kw.setdefault("corner_start", True)
        kw.setdefault("sweep_axis", "y")
        kw.setdefault("margin_m", None)
    if name in cls:
        return cls[name](env1, **kw)
    from marlin.baselines import create_baseline
    return create_baseline(name, env1, **kw)


def policy_id_for(args, cell: dict | None, params: dict, same_policy: bool, baseline: str | None = None) -> str:
    if args.policy_id:
        return args.policy_id
    if baseline:
        tag = "_".join(f"{k}{v}" for k, v in sorted(params.items()))
        return re.sub(r"[^A-Za-z0-9_.=-]+", "", f"{baseline}{'_' + tag if tag else ''}")
    if cell is not None and same_policy:
        return cell["label"].split(f"_{cell['site']}_")[0]
    m = re.search(r"seed_(\d+)/stage_\d+_([^/]+)/", str(args.model))
    return f"s{m.group(1)}_{m.group(2)}" if m else Path(args.model).parent.name


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default=None, help="held-out cell label (experiments/paper_c/output/heldout/<label>.json) or path: "
                    "environment, seeds and policy from the cell, and the pairing guard on every episode")
    ap.add_argument("--geometry-from", default=None, help="a cell used for the environment and the pairing guard only "
                    "(start, source, profile_draw); give the policy with --model or --baseline")
    ap.add_argument("--model", default=None, help="SB3 PPO checkpoint (default: the cell's model)")
    ap.add_argument("--baseline", default=None, help="baseline policy name (see the module docstring)")
    ap.add_argument("--param", action="append", default=[], help="baseline parameter k=v (JSON value), repeatable")
    ap.add_argument("--spec", action="append", default=[], help="NAME[:k=v,k=v...] baseline spec, repeatable: several baselines "
                    "run one after the other on one environment, one output file each (use instead of --baseline/--param)")
    ap.add_argument("--track-spacing-m", default=None, help="shorthand for --param track_spacing_m=")
    ap.add_argument("--margin-m", type=float, default=None, help="shorthand for --param margin_m=")
    ap.add_argument("--sweep-axis", default=None, choices=["x", "y"], help="shorthand for --param sweep_axis=")
    ap.add_argument("--rng-seeds", default="0", help="r values for stochastic baselines (rng seed 1000 r + episode), e.g. 0-2")
    ap.add_argument("--mode", default="real", choices=["real", "blind", "mask"])
    ap.add_argument("--episodes", default=None, help="episode indices, e.g. 0-9 or 0,5,7 (default: all of the cell)")
    ap.add_argument("--out", type=Path, default=HERE / "output" / "tracks")
    ap.add_argument("--label", default=None)
    ap.add_argument("--policy-id", default=None)
    ap.add_argument("--record-obs", action="store_true", help="also save every observation the policy saw (npz)")
    ap.add_argument("--max-rss-gb", type=float, default=1.0, help="stop (exit 3) when peak RSS exceeds this")
    ap.add_argument("--min-free-gb", type=float, default=4.0, help="refuse to start (exit 4) below this free memory")
    ap.add_argument("--abort-free-gb", type=float, default=3.0, help="stop (exit 5) when free memory falls below this during the run")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop an episode after this many steps")
    # environment flags of evaluate_heldout.py, used only without --cell / --geometry-from
    ap.add_argument("--site", default="atl3", choices=sorted(sites.SITES))
    ap.add_argument("--block", default="eval", choices=["train", "eval", "full"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=100_000)
    ap.add_argument("--range-dependent", action="store_true")
    ap.add_argument("--observed", default="median", choices=["median", "true", "lagged", "munk", "shuffled"])
    ap.add_argument("--lag-max", type=float, default=None)
    ap.add_argument("--real-seabed", action="store_true")
    ap.add_argument("--freq", type=float, default=15.0)
    ap.add_argument("--source-level-db", type=float, default=None)
    ap.add_argument("--env-config", default=None, help="base environment under experiments/paper_b (default: the cell's)")
    args = ap.parse_args()

    if args.cell and args.geometry_from:
        ap.error("give --cell or --geometry-from, not both")
    if sum(bool(x) for x in (args.baseline, args.model, args.spec)) > 1:
        ap.error("give one of --model, --baseline or --spec")
    free = free_memory_gb()
    if free is not None and free < args.min_free_gb:
        log.error("free memory %.2f GB is below --min-free-gb %.1f: not starting", free, args.min_free_gb)
        return 4
    cell = load_cell(args.cell or args.geometry_from)
    if cell is None and not (args.model or args.baseline or args.spec):
        ap.error("give --cell, or a policy (--model / --baseline) with the environment flags")
    if cell is not None:
        site, block, scale = cell["site"], cell["block"], float(cell["scale"])
        rd = cell.get("setting") == "range_dependent"
        observed, lag_max, real_seabed = cell["observed"], cell.get("lag_days_max"), bool(cell.get("real_seabed", False))
        freq = float(cell.get("freq_hz") or 15.0)
        sl = cell.get("source_level_db")
        env_config = args.env_config or cell["env_config"]
        seed_base, n_cell = int(cell["seed_base"]), int(cell["n_episodes"])
    else:
        site, block, scale, rd = args.site, args.block, args.scale, args.range_dependent
        observed, lag_max, real_seabed, freq, sl = args.observed, args.lag_max, args.real_seabed, args.freq, args.source_level_db
        env_config = args.env_config or "env_config_atl3.json"
        seed_base, n_cell = args.seed_base, args.n_episodes
    model_path = args.model or (cell["model"] if (cell is not None and not (args.baseline or args.spec) and args.cell) else None)
    if not (args.baseline or args.spec) and not model_path:
        ap.error("--geometry-from needs --model, --baseline or --spec")
    episodes = parse_list(args.episodes, list(range(n_cell)))
    # the policies to run, all on one environment (R10: every blind baseline in one process)
    specs = []
    if args.spec:
        for sp in args.spec:
            name, _, rest = sp.partition(":")
            specs.append({"baseline": name.strip(), "params": parse_params([kv for kv in rest.split(",") if kv.strip()])})
    elif args.baseline:
        params = parse_params(args.param)
        if args.track_spacing_m is not None:
            params["track_spacing_m"] = parse_params([f"v={args.track_spacing_m}"])["v"]
        if args.margin_m is not None:
            params["margin_m"] = args.margin_m
        if args.sweep_axis is not None:
            params["sweep_axis"] = args.sweep_axis
        specs.append({"baseline": args.baseline, "params": params})
    else:
        specs.append({"baseline": None, "params": {}})
    if len(specs) > 1 and (args.label or args.policy_id):
        ap.error("--label / --policy-id name a single policy; leave them out with several --spec")
    base_path = sites.REPO / "experiments" / "paper_b" / env_config
    base_min_range = float(json.loads(base_path.read_text()).get("termination", {}).get("min_range_m", 3000.0))
    bad_combo = check_mode_policies(args.mode, specs, base_min_range)
    if bad_combo:
        ap.error(bad_combo)
    sub = "" if episodes == list(range(n_cell)) else f"_ep{episodes[0]}-{episodes[-1]}"
    etag = env_tag(observed, lag_max, freq, sl, real_seabed)
    for sp in specs:
        sp["rng_list"] = parse_list(args.rng_seeds, [0]) if sp["baseline"] in SEEDED_BASELINES else [None]
        sp["same_policy"] = bool(args.cell and not sp["baseline"] and (args.model is None or Path(args.model).resolve() == Path(cell["model"]).resolve()))
        sp["pid"] = policy_id_for(args, cell if args.cell else None, sp["params"], sp["same_policy"], sp["baseline"])
        rtag = "" if sp["rng_list"] == [None] else f"_r{sp['rng_list'][0]}-{sp['rng_list'][-1]}"
        sp["label"] = args.label or f"{sp['pid']}_{site}_{block}_{'rd' if rd else 'ri'}_{etag}_{args.mode}{sub}{rtag}"

    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from build_v32_configs import cached_pe
    from marlin.acoustics import PLResult
    from marlin.config.loader import load_config
    from marlin.observation.components import resolve_norm_ranges
    from marlin.training.curriculum import evaluate_success_rate  # noqa: F401  (imported as evaluate_heldout.py does)

    class TrackInfo(gym.Wrapper):
        """Copies the post-step platform position and the action into info; no random draws."""

        def step(self, action):
            obs, r, term, trunc, info = self.env.step(action)
            u = self.env.unwrapped
            info["trk_pos"] = [float(v) for v in u.platform.position[:3]]
            info["trk_action"] = int(np.asarray(action).reshape(-1)[0])
            return obs, r, term, trunc, info

    t_build = time.time()
    ocean = site_ocean(site, block, scale, rd, "true" if observed in ("munk", "shuffled") else observed, lag_max, real_seabed)
    if cell is not None and json.dumps(ocean, sort_keys=True) != json.dumps(cell["ocean"], sort_keys=True):
        log.error("pairing: the regenerated ocean block differs from the cell's\n ours: %s\n cell: %s", json.dumps(ocean, sort_keys=True),
                  json.dumps(cell["ocean"], sort_keys=True))
        return 2
    overrides = cached_pe(ocean, mode="full" if rd else "median", freq_hz=freq, source_level_db=sl)
    if args.mode in ("blind", "mask"):
        overrides["termination"] = {"min_range_m": 0.0}
    cfg = load_config(str(base_path), overrides=overrides)
    env = DummyVecEnv([lambda: Monitor(TrackInfo(gym.make("Marlin-v3", config=cfg, render_mode=None)))])
    inner = env.envs[0].unwrapped
    env1 = env.envs[0]
    X, Y = float(inner.ocean.x_size), float(inner.ocean.y_size)
    d_real = max(3.0 * base_min_range, 0.25 * min(X, Y))
    d_here = max(3.0 * float(cfg.termination.min_range_m), 0.25 * min(X, Y))
    if abs(d_real - d_here) > 1e-6:
        log.error("the B override changes the start rule (%.0f m against %.0f m): episode draws would differ", d_here, d_real)
        return 2
    comp = cfg.observation.components
    if args.mode in ("blind", "mask") and (getattr(comp, "snr", False) or getattr(comp, "source_bearing", False)):
        log.error("the observation carries an instantaneous SNR or the source bearing: B and mask modes are invalid")
        return 2
    h = int(comp.history_steps)
    obs_dim = int(env.observation_space.shape[0])
    snr_idx = np.array([obs_dim - 4 * h + 3 + 4 * j for j in range(h)])
    lo_snr, hi_snr = resolve_norm_ranges(cfg.observation.norm_ranges)["snr"]
    probe = observed in ("munk", "shuffled")
    if probe:  # copied from evaluate_heldout.py:101-114
        from marlin.ocean.sound_speed import munk_ssp
        ocean_obj = inner.ocean
        rng_probe = np.random.default_rng(seed_base + 7)
        if observed == "munk":
            fixed = munk_ssp(np.asarray(ocean_obj.z_vals, dtype=float))
            ocean_obj.get_conditioning_ssp = lambda: fixed.copy()
        else:
            def _shuffled():
                pool = ocean_obj._sampler.profiles
                return np.asarray(pool[rng_probe.integers(len(pool))], dtype=float).copy()
            ocean_obj.get_conditioning_ssp = _shuffled
    if args.mode == "blind":
        def _blind_pl():
            return PLResult(pl_grid=np.empty((0, 0)), pl_at_receiver=BLIND_PL_DB, ranges=np.array([0.0, 0.0]), depths=np.array([0.0]),
                            frequency=float(inner.source.frequency), source_depth=float(inner.source.depth),
                            receiver_depth=float(inner.platform.depth), model_name="blind_stub")
        inner._run_propagation = _blind_pl           # instance attribute shadows the method (marlin_env.py:236, 320)
        inner._cached_prop = None                    # the Range-independent precompute is skipped: the stub never reads it
    # the site's water depth on the 250 m grid of track_metrics.Prior (cell centres (i + 0.5) * 250 m)
    nx, ny = int(round(X / GRID_CELL_M)), int(round(Y / GRID_CELL_M))
    gx, gy = (np.arange(nx) + 0.5) * GRID_CELL_M, (np.arange(ny) + 0.5) * GRID_CELL_M
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    water = np.minimum(float(inner.ocean.z_size), np.asarray(inner.ocean._bathy_interp(np.column_stack([GX.ravel(), GY.ravel()])), float))
    build_s = time.time() - t_build
    cell_eps = {e["episode"]: e for e in cell["episodes"]} if cell is not None else {}

    def norm_snr(v):
        return float(np.clip((v - lo_snr) / (hi_snr - lo_snr + 1e-12), 0.0, 1.0))

    def run_spec(sp: dict) -> str:
        baseline, params, rng_list, same_policy, label = sp["baseline"], sp["params"], sp["rng_list"], sp["same_policy"], sp["label"]
        model = None
        if not baseline:
            model = PPO.load(model_path, device="cpu")
            if tuple(model.observation_space.shape) != tuple(env.observation_space.shape):
                log.error("model observation %s does not match the environment's %s (env_config %s)", model.observation_space.shape,
                          env.observation_space.shape, env_config)
                return "obs_layout_mismatch"
        free_now = free_memory_gb()
        log.info("%s: env built in %.1fs, %s at %s, mode %s, %d episodes x %s rng, obs %d-D, SNR history at %s, free memory %s GB",
                 label, build_s, "baseline " + baseline if baseline else Path(model_path).name, site, args.mode,
                 len(episodes), rng_list, obs_dim, snr_idx.tolist(), f"{free_now:.1f}" if free_now is not None else "?")
        records, mismatches, obs_store = [], [], {}
        t0 = time.time()
        total_steps = 0
        status = "ok"
        for ep in episodes:
            for r in rng_list:
                te = time.time()
                env.seed(seed_base + ep)
                obs = env.reset()
                rinfo = env.reset_infos[0] if hasattr(env, "reset_infos") else {}
                draw = dict(inner.ocean.last_draw) if hasattr(inner.ocean, "last_draw") else None
                start = [float(v) for v in inner.platform.position[:3]]
                src = [float(v) for v in inner.source.position[:3]]
                pol = None
                if baseline:
                    pol = make_baseline(baseline, env1, params, None if r is None else 1000 * r + ep, base_min_range)
                    pol.reset()
                pos, snr, act, rng3, rew = [start], [], [], [], []
                seen_obs = [] if args.record_obs else None
                done, info, ep_ret, cut = False, {}, 0.0, False
                while not done:
                    t = len(snr)
                    exp_hist = np.array([norm_snr(snr[t - h + j]) if t - h + j >= 0 else 0.0 for j in range(h)], np.float32)
                    got = np.asarray(obs[0])[snr_idx]
                    if not np.allclose(got, exp_hist, atol=1e-5):
                        log.error("episode %d step %d: observation SNR entries %s differ from the normalised SNR history %s", ep, t, got, exp_hist)
                        status = "obs_layout_mismatch"
                        break
                    if seen_obs is not None:
                        seen_obs.append(np.asarray(obs[0], np.float32).copy())
                    if args.mode == "mask":
                        obs = obs.copy()
                        obs[0, snr_idx] = 0.0
                    if model is not None:
                        action, _ = model.predict(obs, deterministic=True)
                    else:
                        action = np.array([int(pol.act(obs[0]))])
                    obs, reward, dones, infos = env.step(action)
                    info = infos[0]
                    done = bool(dones[0])
                    ep_ret += float(reward[0])
                    pos.append(info["trk_pos"])
                    snr.append(float(info["snr"]))
                    act.append(int(info["trk_action"]))
                    rng3.append(float(info["range_to_source"]))
                    rew.append(float(reward[0]))
                    if args.mode == "blind" and snr[-1] > -100.0:
                        log.error("episode %d: blind mode read SNR %.1f dB: the propagation stub is not active", ep, snr[-1])
                        status = "stub_inactive"
                        break
                    if len(snr) % 50 == 0 and peak_rss_gb() > args.max_rss_gb:
                        status = "rss_limit"
                        break
                    if len(snr) % 100 == 0:
                        fm = free_memory_gb()
                        if fm is not None and fm < args.abort_free_gb:
                            log.error("free memory %.2f GB fell below --abort-free-gb %.1f: stopping", fm, args.abort_free_gb)
                            status = "low_memory"
                            break
                    if args.max_steps and len(snr) >= args.max_steps:
                        cut = True
                        break
                total_steps += len(snr)
                if status != "ok":
                    break
                reason = info.get("terminal_info", info).get("reason", "") if done else ""
                ok = reason == "reached_source"
                s = np.asarray(snr)
                sig, det = np.flatnonzero(s > 0.0), np.flatnonzero(s > 10.0)
                ks = next((int(i) + 1 for i in det if (s[i: i + 5] > 10.0).sum() >= 3), None)
                d0 = float(np.hypot(start[0] - src[0], start[1] - src[1]))
                rec = {"episode": ep, "seed": seed_base + ep, "rng_seed": None if r is None else 1000 * r + ep, "success": ok, "reason": reason,
                       "steps": len(snr), "return": ep_ret, "start_m": start, "source_m": src, "start_range_m": d0,
                       "profile_draw": draw, "site_index": (draw or {}).get("site_index"),
                       "reset_snr_db": float(rinfo.get("snr", np.nan)), "reset_detected": bool(rinfo.get("detected", False)),
                       "first_signal_step": int(sig[0]) + 1 if len(sig) else None, "first_detection_step": int(det[0]) + 1 if len(det) else None,
                       "sustained_contact_step": ks, "n_detected": int(len(det)), "blind_arrival": bool(ok and len(det) == 0),
                       "oracle_steps_env": info.get("oracle_steps"), "T_or": max(1, int(math.ceil(max(d0 - base_min_range, 0.0) / 500.0))),
                       "spacing_used_m": getattr(pol, "spacing_used_m", None) if pol is not None else None,
                       "margin_used_m": getattr(pol, "margin_used_m", None) if pol is not None else None, "cut_by_max_steps": cut,
                       "elapsed_s": time.time() - te,
                       "pos": [[round(v, 1) for v in p] for p in pos], "snr": [round(v, 2) for v in snr], "action": act,
                       "range": [round(v, 1) for v in rng3], "reward": rew}
                records.append(rec)
                if seen_obs is not None:
                    obs_store[f"ep{ep}" + ("" if r is None else f"_r{r}")] = np.stack(seen_obs)
                if cell is not None:
                    ref = cell_eps.get(ep)
                    bad = []
                    if ref is None or int(ref["seed"]) != seed_base + ep:
                        bad.append("episode missing from the cell or seed differs")
                    else:
                        if not np.allclose(start, ref["start_m"], atol=1e-6, rtol=0):
                            bad.append(f"start_m {start} vs {ref['start_m']}")
                        if not np.allclose(src, ref["source_m"], atol=1e-6, rtol=0):
                            bad.append(f"source_m {src} vs {ref['source_m']}")
                        if json.dumps(draw, sort_keys=True) != json.dumps(ref.get("profile_draw"), sort_keys=True):
                            bad.append(f"profile_draw {draw} vs {ref.get('profile_draw')}")
                        if same_policy and args.mode == "real" and not cut:
                            if rec["steps"] != ref["steps"] or reason != ref["reason"]:
                                bad.append(f"steps/reason {rec['steps']}/{reason} vs {ref['steps']}/{ref['reason']}")
                    if bad:
                        mismatches.append({"episode": ep, "rng_seed": rec["rng_seed"], "problems": bad})
                        log.error("pairing mismatch at episode %d: %s", ep, "; ".join(bad))
                        status = "pairing_mismatch"
                log.info("episode %d%s: %s in %d steps (%.1fs, %.0f steps/s), K0 %s K %s, peak RSS %.2f GB", ep, "" if r is None else f" r{r}",
                         reason or status, rec["steps"], rec["elapsed_s"], rec["steps"] / max(rec["elapsed_s"], 1e-9),
                         rec["first_signal_step"], rec["first_detection_step"], peak_rss_gb())
                if status == "ok" and peak_rss_gb() > args.max_rss_gb:
                    status = "rss_limit"
                if status != "ok":
                    break
            if status != "ok":
                break
        n = len(records)
        k = sum(r["success"] for r in records)
        elapsed = time.time() - t0
        out = {
            "label": label, "script": "experiments/paper_c/evaluate_tracks.py", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": status, "mode": args.mode, "policy_id": sp["pid"],
            "policy": {"kind": "baseline" if baseline else "model", "model": None if baseline else model_path, "baseline": baseline,
                       "params": params, "rng_seeds": rng_list},
            "cell": args.cell, "geometry_from": args.geometry_from, "same_policy_as_cell": same_policy,
            "site": site, "block": block, "scale": scale, "setting": "range_dependent" if rd else "range_independent",
            "env_config": env_config, "observed": observed, "lag_days_max": lag_max, "real_seabed": real_seabed, "freq_hz": freq,
            "source_level_db": sl, "seed_base": seed_base, "ocean": ocean, "ocean_matches_cell": cell is not None,
            "domain_m": [X, Y], "capture_radius_m": base_min_range, "min_range_m_in_run": float(cfg.termination.min_range_m),
            "start_min_dist_m": d_real, "obs_dim": obs_dim, "history_steps": h, "snr_obs_indices": snr_idx.tolist(),
            "source_random_depth_m": cfg.source.random_depth_m,
            "water_depth_grid": {"cell_m": GRID_CELL_M, "nx": nx, "ny": ny, "values_m": [round(float(v), 1) for v in water]},
            "pairing": {"checked": n if cell is not None else 0, "mismatches": mismatches},
            "n_episodes": n, "successes": int(k), "success_rate": k / n if n else None, "wilson95": list(wilson(k, n)) if n else None,
            "elapsed_s": elapsed, "build_s": build_s, "steps_total": total_steps, "steps_per_s": total_steps / max(elapsed, 1e-9),
            "peak_rss_gb": peak_rss_gb(), "episodes": records,
        }
        args.out.mkdir(parents=True, exist_ok=True)
        if obs_store:
            np.savez_compressed(args.out / f"{label}_obs.npz", **obs_store)
            out["obs_file"] = str(args.out / f"{label}_obs.npz")
        path = args.out / f"{label}.json"
        path.write_text(json.dumps(out))
        print(f"{label}: status {status}, {k}/{n} reached, {total_steps} steps in {elapsed:.0f}s ({out['steps_per_s']:.0f} steps/s), "
              f"build {build_s:.0f}s, peak RSS {out['peak_rss_gb']:.2f} GB, pairing mismatches {len(mismatches)} -> {path}")
        return status

    status = "ok"
    for sp in specs:
        status = run_spec(sp)
        if status != "ok":
            break
    env.close()
    return {"ok": 0, "pairing_mismatch": 2, "obs_layout_mismatch": 2, "stub_inactive": 2, "rss_limit": 3, "low_memory": 5}.get(status, 1)


if __name__ == "__main__":
    sys.exit(main())
