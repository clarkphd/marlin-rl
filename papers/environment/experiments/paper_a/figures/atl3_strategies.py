"""The trained policy against the search strategies, as figures: arrival
against time, success per strategy, and the path each strategy follows.

Companion to the strategy comparison table (``evaluation.strategies``):

  arrival      cumulative fraction of episodes in which the platform has
               reached the source, against elapsed time, for every strategy on
               one axis (the time-to-detection presentation of search theory);
               the trained policy counts the episodes of all ten seeds, and its
               ablation with the signal-to-noise ratio (SNR) zeroed is dashed;
  success      success on the 100 held-out episodes: Wilson 95 % interval per
               strategy, the interquartile mean over seeds with its bootstrap
               interval for the trained policy and its SNR-zeroed ablation,
               none for the oracle;
  behaviours   the behaviour of each strategy on one shared evaluation episode
               (the episode of the learning figure), a 2 x 3 grid of square
               panels one column wide: the trained policy as rolled out in the
               Range-independent environment (the seed with the median arrival
               time on the episode), then the pattern each of the lawnmower,
               spiral, random search, expanding square after detection and oracle
               follows from the same start (drawn from the strategy
               definitions, not stepped);
  path_<name>  one stepped rollout per strategy on the same episode
               (supplement), one row of five panels across the text width.

The strategies are ordered the same way in the legend of the arrival panel and
the bars of the success panel: the oracle, then the trained policies, then the
three sensor-blind references (random search, random action, straight line),
then the coverage patterns, the expanding square after detection and SNR-gradient
ascent.

With ``--setting range_dependent`` the rows of the Range-dependent evaluation
(``strategies_rd.json``) replace their Range-independent ones, the rollouts
are stepped over the GEBCO seabed and the panels go to ``atl3_strategies_rd/``
(supplement); ``behaviours`` is then not drawn.

Reads ``atl3_strategies/strategies.json`` (and ``strategies_rd.json``) written
by the strategy comparison, the final models of the training run
``atl3_cached_direct`` and, for the Range-dependent setting, the GEBCO subset
of ATL3. Writes every panel as its own file (``.pdf`` and ``.png``) in
``atl3_strategies/``: ``arrival``, ``success``, ``path_<name>``, the
composite ``behaviours`` and its six panels as separate files
``behaviour_<name>`` (no letter or title drawn in them, for subfigures), and
``behaviours_rollouts.json``, the rollouts behind ``behaviours``.

The arrival and success panels (``--panels-only``) and the redraw of
``behaviours`` from the cached rollouts (``--behaviours-only``) take seconds.
The default run steps fourteen rollouts in the Range-independent setting
(seconds as well); in the Range-dependent setting every step of every rollout is one
parabolic-equation solution (heavy, hours).

    python -m experiments.paper_a run fig-atl3-strategies [--panels-only | --behaviours-only]
"""

from __future__ import annotations

import argparse
import json

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from .. import paths
from ..numerics import converged
from ..runs import (
    FIGURE_EPISODE_SEED,
    MAX_STEPS,
    RESULTS,
    STAGE,
    evaluation_cfg,
    range_dependent_cfg,
    seed_dirs,
    stored_env_config,
)
from ..style import (
    COLORS,
    COLUMN_WIDTH_IN,
    EASTING_LABEL,
    MARKER_SOURCE,
    MARKER_START,
    NORTHING_LABEL,
    PATH_RED,
    TEXT_WIDTH_IN,
    apply_style,
    save_panel,
)

GROUP = "atl3_strategies"  # Range-independent evaluation (main text)
GROUP_RD = "atl3_strategies_rd"  # Range-dependent evaluation (supplement)
STRAT_JSON = paths.OUTPUT / GROUP / "strategies.json"
STRAT_JSON_RD = STRAT_JSON.with_name(
    "strategies_rd.json"
)  # Range-dependent evaluation, sensor-using strategies
ROLLOUT_CACHE = STRAT_JSON.with_name(
    "behaviours_rollouts.json"
)  # the rollouts behind behaviours.pdf

# ── Panel sizes ────────────────────────────────────────────────────────
# Arrival and success: side by side across the text width. Arrival takes the
# larger share because its legend (three columns of strategy names) sets the
# width; success needs only its label column and a 0-1 axis. The sum is a little
# under the text width so the \hfil between them has room.
PANEL_H = 2.9
A_W = 0.555 * TEXT_WIDTH_IN
B_W = 0.435 * TEXT_WIDTH_IN
# Supplement: five stepped path panels in one row across the text width. The
# first panel carries the northing label; the others share its y axis and
# lose their tick labels. Every plot box is the same size.
PATH_ROW_IN = 0.985 * TEXT_WIDTH_IN
_PATH_LEFT_LABELLED, _PATH_LEFT, _PATH_RIGHT, _PATH_BOTTOM, _PATH_TOP = (
    0.38,
    0.07,
    0.06,
    0.35,
    0.05,
)
PATH_PLOT_IN = (PATH_ROW_IN - _PATH_LEFT_LABELLED - 4 * _PATH_LEFT - 5 * _PATH_RIGHT) / 5
# behaviours.pdf: a 2 x 3 grid of square panels one column wide,
# tick labels on the left column and the bottom row only, one axis label per
# axis for the whole grid, and the subcaption of each panel on a line below
# it (two lines for the expanding square). Bands in inches: _BEH_CAP one
# subcaption line, _BEH_ROW_GAP between the subcaptions of the top row and
# the panels of the bottom row, _BEH_TICK the tick labels of the bottom row
# (the subcaptions of that row sit below them), _BEH_XLABEL the easting
# label at the foot of the figure.
BEH_W = COLUMN_WIDTH_IN
_BEH_LEFT, _BEH_RIGHT, _BEH_TOP, _BEH_GAP = 0.31, 0.03, 0.03, 0.06
_BEH_CAP, _BEH_ROW_GAP, _BEH_TICK, _BEH_XLABEL = 0.125, 0.07, 0.11, 0.15
BEH_PANELS = [  # (key of _CURVE_STYLE, panel title)
    ("Policy (Range-independent)", "Trained policy"),
    ("Lawnmower", "Lawnmower"),
    ("Spiral", "Spiral"),
    ("Random search", "Random search"),
    ("Contact investigation", "Expanding square\nafter detection"),
    ("Oracle", "Oracle"),
]
# The same six panels as separate files, behaviour_<name>.pdf, with no letter
# and no title drawn in them, for LaTeX subfigures: three across one column,
# the northing label and tick labels on the left column, the easting label
# and tick labels on the bottom row. _BEH_SLACK is spare width over the row.
_BEH_FILE = {
    "Policy (Range-independent)": "trained",
    "Lawnmower": "lawnmower",
    "Spiral": "spiral",
    "Random search": "random_search",
    "Contact investigation": "expanding_square",
    "Oracle": "oracle",
}
_BEH_SLACK = 0.02
RANDOM_LEGS = 6  # legs of 20 km drawn in the random-search panel
RANDOM_SCHEMATIC_SEED = 31  # headings of the schematic legs, chosen
# so that no leg is held against the boundary and
# none arrives; the stepped random search on this
# episode is the supplement panel
SQUARE_LEGS = 8  # S, S, 2S, 2S, 3S, 3S, 4S, 4S computed about the contact; drawn to the arrival
# Range of the schematic contact from the source, on the lane of the stepped
# run's first contact. The stepped run makes contact at 5.9 km, from where
# the square reaches the source on its third leg and no full square is
# drawn; at 10 km the first six legs are clear of the arrival radius and the
# square reaches the source on its seventh, so at least one full square is
# drawn before the arrival. None draws the contact at the stepped
# run's own range. The caption states the placement.
SCHEMATIC_CONTACT_KM: float | None = 10.0
SQUARE_DOT_REST_OF_LEG = False  # dotted remainder of the leg on which the square arrives

# (json label prefix, key, registry name or None for a trained policy, group)
# The key names the curve style, the path-panel file and the display name and
# is matched against the JSON summaries; do not rename it. The group orders
# the legend of the arrival panel and the bars of the success panel: 0 the
# oracle, 1 the trained policies, 2 the strategies that do not use the
# sensor and SNR gradient ascent (discussed together in the text), 3 the
# search patterns.
STRATEGIES = [
    ("Oracle", "Oracle", "oracle", 0),
    ("Trained policy (", "Policy (Range-independent)", None, 1),
    ("Trained policy, Range-dependent", "Policy (Range-dependent)", None, 1),
    ("Trained policy, SNR zeroed", "SNR-zeroed policy", None, 1),
    ("Random search", "Random search", "random_search", 2),
    ("Random action", "Random action", "random", 2),
    ("Straight-line transit", "Straight-line transit", "transit", 2),
    ("SNR-gradient ascent", "Gradient ascent", "gradient", 2),
    ("Lawnmower", "Lawnmower", "lawnmower", 3),
    ("Archimedean spiral", "Spiral", "spiral", 3),
    ("Contact investigation", "Contact investigation", "contact_investigation", 3),
]
# The Bayesian myopic searcher is scored by the evaluation (its rows are in
# strategies.json) but is not drawn.
PATH_PANELS = [
    "Policy (Range-independent)",
    "Policy (Range-dependent)",
    "Contact investigation",
    "Lawnmower",
    "Spiral",
]
# The paths of the main-text strategy figure: every strategy stepped in the
# environment on the shown episode (two rows of three), not drawn from its
# definition.
MAIN_PATH_PANELS = [
    "Policy (Range-independent)",
    "Lawnmower",
    "Spiral",
    "Random search",
    "Contact investigation",
    "Oracle",
]
_PATH_COLOUR = {"Policy (Range-independent)": PATH_RED, "Policy (Range-dependent)": "#ff7f0e"}
_PATH_FILE = {
    "Policy (Range-independent)": "trained_policy",
    "Policy (Range-dependent)": "trained_policy_rd",
}
_CURVE_STYLE = {
    "Oracle": dict(color="black", lw=2.0, ls="--"),
    "Policy (Range-independent)": dict(color=PATH_RED, lw=1.8),
    "Policy (Range-dependent)": dict(color="#ff7f0e", lw=1.6),
    "SNR-zeroed policy": dict(color=PATH_RED, lw=1.2, ls="--"),
    "Random search": dict(color="#e377c2", lw=1.0),
    "Random action": dict(color="#bcbd22", lw=0.9),
    "Straight-line transit": dict(color="#17becf", lw=0.9),
    "Lawnmower": dict(color="#9467bd", lw=1.0),
    "Spiral": dict(color="#8c564b", lw=1.0),
    "Contact investigation": dict(color="#1f77b4", lw=1.2),
    "Gradient ascent": dict(color="#7f7f7f", lw=0.9),
}
# Bars of the success panel: the oracle dark grey, the trained policies red
# (the ablation lighter), every other strategy the palette colour.
_BAR_COLOUR = {
    "Oracle": "0.3",
    "Policy (Range-independent)": PATH_RED,
    "Policy (Range-dependent)": "#ff7f0e",
    "SNR-zeroed policy": mcolors.to_rgba(PATH_RED, 0.45),
}
# Legend columns of the arrival panel by group: the oracle shares a column with the policies.
_LEGEND_COLUMN = {0: 0, 1: 0, 2: 1, 3: 2}
_GROUP_GAP = 0.5  # extra bar pitch between the groups of the success panel

# Display names for the legend of the arrival panel and the bar labels of the
# success panel only; the keys of STRATEGIES and _CURVE_STYLE are unchanged.
# The names match the text of the paper. "Trained policies" are the
# Range-independent-trained policies in both figures; the Range-dependent
# figure names the training setting of the other policy when it is scored
# (_DISPLAY_NAME_RD).
_DISPLAY_NAME = {
    "Policy (Range-independent)": "Trained policies",
    "SNR-zeroed policy": "Trained, SNR set to zero",
    "Random search": "Random search (Koopman)",
    "Spiral": "Archimedean spiral",
    "Contact investigation": "Expanding square after detection",
    "Gradient ascent": "SNR gradient ascent",
}
_DISPLAY_NAME_RD = {
    **_DISPLAY_NAME,
    "Policy (Range-dependent)": "Trained policy, range-dependent training",
}
_BAR_NAME = {
    "Contact investigation": "Expanding square\nafter detection"
}  # two lines in the label column
# Long names take two lines in the legend of the arrival panel, so that its
# three columns fit the panel width.
_LEGEND_NAME = {
    "SNR-zeroed policy": "Trained, SNR\nset to zero",
    "Random search": "Random search\n(Koopman)",
    "Contact investigation": "Expanding square\nafter detection",
}


def _find(summ: dict, prefix: str) -> dict | None:
    """The summary whose label starts with *prefix*; the SNR-zeroed rows match only their own prefix."""
    for k, v in summ.items():
        if k.startswith(prefix) and ("SNR zeroed" in prefix or "SNR zeroed" not in k):
            return v
    return None


def _rollout(env, act, reset_hook, episode_seed: int) -> dict:
    """One rollout of ``act`` on the episode; keeps the position of the first detection."""
    obs, _ = env.reset(seed=episode_seed)
    reset_hook()
    src = env.source.position.copy()
    xy = [env.platform.position[:2].copy()]
    achieved, info, contact = False, {}, None
    for _ in range(MAX_STEPS):
        obs, _r, term, trunc, info = env.step(act(obs))
        xy.append(env.platform.position[:2].copy())
        if contact is None and info.get("detected", False):
            contact = xy[-1] / 1000.0  # the platform position at the first detection
        if term or trunc:
            achieved = info.get("reason") == "reached_source"
            break
    return {
        "xy_km": np.asarray(xy) / 1000.0,
        "source_km": src[:2] / 1000.0,
        "achieved": achieved,
        "steps": len(xy) - 1,
        "contact_km": contact,
    }


def _curves(summ: dict, cap: int, group: str, names: dict) -> None:
    """Cumulative fraction arrived against elapsed time, every strategy on one axis."""
    fig = plt.figure(figsize=(A_W, PANEL_H))
    ax = fig.add_axes([0.125, 0.40, 0.845, 0.57])
    columns: dict[int, list] = {}
    for prefix, key, _, grp in STRATEGIES:
        s = _find(summ, prefix)
        if s is None:
            continue
        c = s["cumulative_arrival"]
        (line,) = ax.step(
            np.array(c["step"]) * 500.0 / 3600.0, 100.0 * np.asarray(c["fraction"]), where="post", **_CURVE_STYLE[key]
        )
        label = _LEGEND_NAME.get(key, names.get(key, key))  # two lines where the name is long
        columns.setdefault(_LEGEND_COLUMN[grp], []).append((line, label))
    ax.set_xlim(0, cap * 500.0 / 3600.0)
    ax.set_ylim(0, 103)  # the oracle's thick line at 100% would otherwise sit on the top spine
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Elapsed time (h)")
    ax.set_ylabel("Episodes arrived (%)")
    ax.grid(lw=0.3, alpha=0.4)
    # Legend below the axes, centred on the figure, one column per strategy
    # group. Matplotlib fills legend columns top to bottom, so the shorter
    # groups are padded with blank entries to keep each group in its column.
    cols = [columns.get(i, []) for i in range(3)]
    nrows = max(len(c) for c in cols)
    blank = Line2D([], [], linestyle="none")
    handles, labels = [], []
    for col in cols:
        for h, lb in col:
            handles.append(h)
            labels.append(lb)
        for _ in range(nrows - len(col)):
            handles.append(blank)
            labels.append(" ")
    fig.legend(
        handles,
        labels,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        ncol=3,
        handlelength=1.5,
        handletextpad=0.5,
        columnspacing=0.8,
        labelspacing=0.3,
    )
    save_panel(fig, group, "arrival")
    plt.close(fig)


def _bars(summ: dict, group: str, names: dict) -> None:
    """Success per strategy with its interval, in the order of the legend of the arrival panel."""
    rows = []  # (key, group, success, minus, plus)
    for prefix, key, _, grp in STRATEGIES:
        s = _find(summ, prefix)
        if s is None:
            continue
        # One interval for every strategy: a bootstrap over the test episodes,
        # and over episodes and policies together for the trained policies.
        r = s["success_rate"]
        w = s.get("success_boot95", s["wilson95"])
        rows.append((key, grp, 100.0 * r, 100.0 * max(r - w[0], 0.0), 100.0 * max(w[1] - r, 0.0)))
    y, pos, last = [], 0.0, None
    for _key, grp, *_ in rows:
        if last is not None and grp != last:
            pos += _GROUP_GAP
        y.append(-pos)
        pos += 1.0
        last = grp
    y = np.array(y)
    fig = plt.figure(figsize=(B_W, PANEL_H))
    ax = fig.add_axes([0.3, 0.13, 0.67, 0.84])
    ax.barh(
        y,
        [r[2] for r in rows],
        height=0.65,
        color=[_BAR_COLOUR.get(r[0], COLORS["primary"]) for r in rows],
        xerr=[[r[3] for r in rows], [r[4] for r in rows]],
        error_kw=dict(ecolor="0.2", elinewidth=0.9, capsize=2.2),
    )
    ax.set_yticks(y)
    ax.set_yticklabels([_BAR_NAME.get(r[0], names.get(r[0], r[0])) for r in rows])
    ax.tick_params(axis="y", labelsize=8, length=0)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Success (%)")
    ax.grid(axis="x", lw=0.3, alpha=0.4)
    # Put the axes just right of the widest label so the bars take the rest.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_in = max(t.get_window_extent(renderer).width for t in ax.get_yticklabels()) / fig.dpi
    left = (label_in + 0.10) / B_W
    ax.set_position([left, 0.13, 0.97 - left, 0.84])
    save_panel(fig, group, "success")
    plt.close(fig)


def _path_panel(
    name: str, ep: dict, dom: tuple, arrival_km: float, show_ylabel: bool, group: str
) -> None:
    """One stepped rollout, top-down, as its own panel file."""
    plot_h = PATH_PLOT_IN
    plot_w = plot_h * dom[0] / dom[1]
    left = _PATH_LEFT_LABELLED if show_ylabel else _PATH_LEFT
    fw, fh = left + plot_w + _PATH_RIGHT, _PATH_BOTTOM + plot_h + _PATH_TOP
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, _PATH_BOTTOM / fh, plot_w / fw, plot_h / fh])
    a = ep["xy_km"]
    ax.plot(a[:, 0], a[:, 1], color=_PATH_COLOUR.get(name, COLORS["primary"]), lw=1.0, zorder=3)
    ax.scatter(*a[0], **MARKER_START)
    ax.scatter(*ep["source_km"], **MARKER_SOURCE)
    ax.add_patch(
        Circle(
            tuple(ep["source_km"]),
            arrival_km,
            fill=False,
            edgecolor=COLORS["source"],
            linestyle="--",
            linewidth=0.8,
            zorder=5,
        )
    )
    ax.text(
        0.96,
        0.96,
        f"{ep['steps']} steps" + ("" if ep["achieved"] else "\nnot reached"),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="0.25",
        zorder=7,
        linespacing=1.1,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2),
    )
    ax.set_xlim(0, dom[0])
    ax.set_ylim(0, dom[1])
    ax.set_aspect("equal")
    ax.set_xticks([0, 20, 40])
    ax.set_yticks([0, 20, 40])
    ax.set_xlabel(EASTING_LABEL, labelpad=1)
    if show_ylabel:
        ax.set_ylabel(NORTHING_LABEL, labelpad=1)
    else:
        ax.tick_params(labelleft=False)
    save_panel(fig, group, "path_" + _PATH_FILE.get(name, name.lower().replace(" ", "_")))
    plt.close(fig)


# ── behaviours.pdf: the behaviour of each strategy ─────────────────────────
# The patterns below are drawn from the strategy definitions in
# marlin.baselines (LawnmowerPolicy with corner_start, SpiralPolicy with
# centre_on_domain, RandomSearchPolicy, ContactInvestigationPolicy with
# ExpandingSquarePolicy) at the parameters of evaluation.strategies.SUITE,
# from the start of the evaluation episode; they are not stepped in the
# environment, so the heading quantisation of the platform is absent.


def _densify(pts: np.ndarray, ds: float) -> np.ndarray:
    """The polyline *pts* sampled every *ds* km (corners kept)."""
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / ds)))
        out.extend(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.asarray(out)


def _sweep_waypoints(start: np.ndarray, side: float, spacing: float) -> np.ndarray:
    """Corner-start lawnmower over the *side* km square: a transit to the nearest
    corner, then lanes half a spacing inside the boundary swept along y."""
    cx = 0.0 if start[0] <= side - start[0] else side
    cy = 0.0 if start[1] <= side - start[1] else side
    lanes = np.arange(0.5 * spacing, side, spacing)
    if cx != 0.0:
        lanes = lanes[::-1]
    pts = [tuple(start), (cx, cy)]
    forward = abs(cy - 0.0) <= abs(cy - side)
    for x in lanes:
        a, b = (0.0, side) if forward else (side, 0.0)
        pts += [(x, a), (x, b)]
        forward = not forward
    return np.asarray(pts, dtype=float)


def _spiral_path(start: np.ndarray, dom: tuple, spacing: float, ds: float = 0.2) -> np.ndarray:
    """Transit to the domain centre, then the Archimedean spiral r = (S / 2 pi) theta
    outward at pitch S until its coil reaches the sides of the domain (the
    stepped strategy continues, clipped to the boundary, until the battery ends)."""
    cx, cy = 0.5 * dom[0], 0.5 * dom[1]
    a = spacing / (2.0 * np.pi)
    pts = [tuple(start), (cx, cy)]
    theta = 2.0 * np.pi * (0.5 / spacing)  # one 0.5 km platform step out
    r_max = 0.5 * float(min(dom))
    while a * theta < r_max:
        r = a * theta
        pts.append(
            (
                float(np.clip(cx + r * np.cos(theta), 0, dom[0])),
                float(np.clip(cy + r * np.sin(theta), 0, dom[1])),
            )
        )
        theta += ds / np.hypot(a, r)
    return np.asarray(pts)


def _random_search_path(
    start: np.ndarray, dom: tuple, leg: float, n_legs: int, seed: int, ds: float = 0.1
) -> np.ndarray:
    """Straight legs of *leg* km on uniformly random headings. A leg that meets
    the boundary is held against it for its remaining length, as the platform
    is in the environment (its position is clipped to the domain each step)."""
    rng = np.random.default_rng(seed)
    p = np.asarray(start, dtype=float).copy()
    pts = [p.copy()]
    for _ in range(n_legs):
        b = rng.uniform(0.0, 2.0 * np.pi)
        d = np.array([np.cos(b), np.sin(b)])
        for _ in range(int(round(leg / ds))):
            p = np.clip(p + ds * d, 0.0, dom)
            pts.append(p.copy())
    return np.asarray(pts)


def _square_legs(datum: np.ndarray, dom: tuple, spacing: float, n_legs: int) -> np.ndarray:
    """IAMSAR expanding square about *datum*: legs S, S, 2S, 2S, ... east first,
    a right turn after each, clipped to the domain."""
    pts, p, bearing = [datum.copy()], datum.copy(), 0.0
    for k in range(n_legs):
        length = (k // 2 + 1) * spacing
        p = p + length * np.array([np.cos(np.radians(bearing)), np.sin(np.radians(bearing))])
        p = np.clip(p, 0.0, dom)
        pts.append(p.copy())
        bearing -= 90.0
    return np.asarray(pts)


def _first_within(pts: np.ndarray, centre: np.ndarray, radius: float) -> int | None:
    """Index of the first sample of *pts* within *radius* of *centre*, or None."""
    hit = np.flatnonzero(np.hypot(*(pts - centre).T) <= radius)
    return int(hit[0]) if len(hit) else None


def _behaviours(
    eps: dict, dom: tuple, arrival_km: float, spacing_km: float, leg_km: float, group: str
) -> None:
    """The rollout of the trained policy and the pattern of each strategy, one column wide."""
    rl = eps["Policy (Range-independent)"]
    start, source = rl["xy_km"][0], rl["source_km"]
    ci = eps["Contact investigation"]
    if ci["contact_km"] is None:
        raise RuntimeError(
            "the expanding square after detection made no contact on the evaluation episode"
        )
    contact_range = float(np.hypot(*(ci["contact_km"] - source)))  # range of its first contact
    print(
        f"  behaviours: start ({start[0]:.1f}, {start[1]:.1f}) km, source ({source[0]:.1f}, {source[1]:.1f}) km, "
        f"first contact of the sweep at {contact_range:.1f} km from the source"
    )

    # Paths: (solid polyline, dotted continuation or None)
    # The lawnmower, and the sweep of the expanding square, cover the ocean's own
    # extent, as LawnmowerPolicy does (eight lanes at 5.5 km in the 44 km box).
    sweep = _densify(_sweep_waypoints(start, float(dom[0]), spacing_km), 0.1)
    # The schematic contact sits on the lane of the stepped run's first
    # contact: from that contact, walk back along the lane to the first
    # sample within r_contact of the source.
    r_contact = contact_range if SCHEMATIC_CONTACT_KM is None else float(SCHEMATIC_CONTACT_KM)
    i_contact = int(np.argmin(np.hypot(*(sweep - ci["contact_km"]).T)))
    while i_contact > 0 and np.hypot(*(sweep[i_contact - 1] - source)) <= r_contact:
        i_contact -= 1
    contact = sweep[i_contact]
    square = _densify(_square_legs(contact, dom, spacing_km, SQUARE_LEGS), 0.1)
    i_arrive = _first_within(square, source, arrival_km)
    leg_ends = np.cumsum(
        [(k // 2 + 1) * spacing_km for k in range(SQUARE_LEGS)]
    )  # path length at each leg end
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(square, axis=0).T))])
    if i_arrive is not None:
        arrival_leg = int(np.searchsorted(leg_ends, along[i_arrive], side="left"))  # 0-based
        i_leg_end = int(np.searchsorted(along, leg_ends[arrival_leg], side="right")) - 1
    print(
        f"  behaviours: schematic contact at ({contact[0]:.2f}, {contact[1]:.2f}) km, "
        f"{np.hypot(*(contact - source)):.2f} km from the source"
    )
    to_source = source - start
    oracle_end = source - to_source / np.hypot(*to_source) * arrival_km
    paths_by_key = {
        "Policy (Range-independent)": (rl["xy_km"], None),
        "Lawnmower": (sweep, None),
        "Spiral": (_spiral_path(start, dom, spacing_km), None),
        "Random search": (
            _random_search_path(start, dom, leg_km, RANDOM_LEGS, RANDOM_SCHEMATIC_SEED),
            None,
        ),
        "Contact investigation": (
            square[: (len(square) if i_arrive is None else i_arrive + 1)],
            square[i_arrive : i_leg_end + 1]
            if (i_arrive is not None and SQUARE_DOT_REST_OF_LEG)
            else None,
        ),
        "Oracle": (np.vstack([start, oracle_end]), None),
    }
    pre_contact = sweep[: i_contact + 1]  # the lawnmower before the contact, drawn lighter
    print(
        "  behaviours: the square reaches the arrival radius "
        + (
            f"on leg {arrival_leg + 1} ({(arrival_leg // 2 + 1) * spacing_km:.1f} km) after "
            f"{along[i_arrive]:.1f} km"
            if i_arrive is not None
            else f"in none of its {SQUARE_LEGS} legs"
        )
    )

    def draw(ax: plt.Axes, key: str, row: int, col: int) -> None:
        """One panel: the path of ``key`` with the start, the source and the domain."""
        solid, dotted = paths_by_key[key]
        colour = _CURVE_STYLE[key]["color"]
        if key == "Contact investigation":
            # The sweep before the contact, lighter: the west sides of the
            # square lie on the earlier lanes (same 5.5 km spacing).
            ax.plot(
                pre_contact[:, 0],
                pre_contact[:, 1],
                color=colour,
                lw=0.6,
                alpha=0.4,
                solid_joinstyle="miter",
                zorder=2,
            )
        ax.plot(
            solid[:, 0],
            solid[:, 1],
            color=colour,
            lw=0.9,
            ls=_CURVE_STYLE[key].get("ls", "-"),
            solid_joinstyle="miter",
            zorder=3,
        )  # the oracle dashed, as in the arrival panel
        if dotted is not None:
            ax.plot(dotted[:, 0], dotted[:, 1], color=colour, lw=0.7, ls=(0, (1, 2)), zorder=2)
        if key == "Contact investigation":
            ax.scatter(
                *contact,
                marker="o",
                s=22,
                facecolor="white",
                edgecolor=colour,
                linewidths=0.8,
                zorder=6,
            )
            ax.annotate(
                "first detection",
                xy=contact,
                xytext=(dom[0] - 1.5, 0.78 * dom[1]),
                ha="right",
                va="center",
                fontsize=8,
                color="0.2",
                zorder=7,
                arrowprops=dict(arrowstyle="-", color="0.4", lw=0.5, shrinkA=0, shrinkB=3),
            )
        ax.scatter(*start, **MARKER_START)
        ax.scatter(*source, **MARKER_SOURCE)
        ax.add_patch(
            Circle(
                tuple(source),
                arrival_km,
                fill=False,
                edgecolor=COLORS["source"],
                linestyle="--",
                linewidth=0.7,
                zorder=5,
            )
        )
        # A margin beyond the domain, with the domain outlined, so that legs that
        # run along the boundary (the lawnmower turns at y = 0) stay visible.
        margin = 2.0
        ax.add_patch(
            Rectangle((0.0, 0.0), dom[0], dom[1], fill=False, edgecolor="0.55", lw=0.5, zorder=1)
        )
        ax.set_xlim(-margin, dom[0] + margin)
        ax.set_ylim(-margin, dom[1] + margin)
        ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40])
        ax.set_yticks([0, 20, 40])
        ax.tick_params(labelleft=(col == 0), labelbottom=(row == 1), length=2, pad=1.5)

    pw = (BEH_W - _BEH_LEFT - _BEH_RIGHT - 2 * _BEH_GAP) / 3
    lines = [max(t.count("\n") + 1 for _, t in BEH_PANELS[3 * r : 3 * r + 3]) for r in range(2)]
    foot = _BEH_TICK + lines[1] * _BEH_CAP + _BEH_XLABEL  # below the bottom row
    between = lines[0] * _BEH_CAP + _BEH_ROW_GAP  # between the rows
    fh = foot + 2 * pw + between + _BEH_TOP
    fig = plt.figure(figsize=(BEH_W, fh))
    for k, (key, title) in enumerate(BEH_PANELS):
        row, col = divmod(k, 3)
        left = _BEH_LEFT + col * (pw + _BEH_GAP)
        bottom = foot + (1 - row) * (pw + between)
        ax = fig.add_axes([left / BEH_W, bottom / fh, pw / BEH_W, pw / fh])
        draw(ax, key, row, col)
        # Subcaption below the panel (below its tick labels on the bottom row).
        cap_top = bottom - 0.025 - (_BEH_TICK if row == 1 else 0.0)
        fig.text(
            (left + 0.5 * pw) / BEH_W,
            cap_top / fh,
            f"({'abcdef'[k]}) {title}",
            ha="center",
            va="top",
            linespacing=1.05,
        )
    grid_cx = (_BEH_LEFT + 1.5 * pw + _BEH_GAP) / BEH_W
    grid_cy = (foot + pw + 0.5 * between) / fh
    fig.text(grid_cx, 0.02 / fh, EASTING_LABEL, ha="center", va="bottom")
    fig.text(0.02 / BEH_W, grid_cy, NORTHING_LABEL, ha="left", va="center", rotation=90)
    save_panel(fig, group, "behaviours")
    plt.close(fig)

    # The same panels as separate files. Widths: the left column carries the
    # northing label and tick labels, and the three add up to the column
    # width less _BEH_SLACK. Heights: the bottom row carries the easting
    # label and tick labels.
    side = _BEH_GAP / 2
    pw = (BEH_W - _BEH_LEFT - 5 * side - _BEH_SLACK) / 3
    for k, (key, _title) in enumerate(BEH_PANELS):
        row, col = divmod(k, 3)
        left = _BEH_LEFT if col == 0 else side
        bottom = (_BEH_TICK + _BEH_XLABEL) if row == 1 else side
        fw, fh = left + pw + side, bottom + pw + _BEH_TOP
        fig = plt.figure(figsize=(fw, fh))
        ax = fig.add_axes([left / fw, bottom / fh, pw / fw, pw / fh])
        draw(ax, key, row, col)
        if col == 0:
            fig.text(
                0.02 / fw,
                (bottom + 0.5 * pw) / fh,
                NORTHING_LABEL,
                ha="left",
                va="center",
                rotation=90,
            )
        if row == 1:
            fig.text((left + 0.5 * pw) / fw, 0.02 / fh, EASTING_LABEL, ha="center", va="bottom")
        save_panel(fig, group, "behaviour_" + _BEH_FILE[key])
        plt.close(fig)


def _write_rollout_cache(
    eps: dict, dom: tuple, arrival_km: float, spacing_km: float, leg_km: float, setting: str
) -> None:
    """The rollouts behind behaviours.pdf, so that the figure can be redrawn without stepping."""

    def _ep(ep: dict) -> dict:
        return {
            "xy_km": np.asarray(ep["xy_km"]).tolist(),
            "source_km": np.asarray(ep["source_km"]).tolist(),
            "achieved": bool(ep["achieved"]),
            "steps": int(ep["steps"]),
            "contact_km": None
            if ep["contact_km"] is None
            else np.asarray(ep["contact_km"]).tolist(),
        }

    paths.output_dir(GROUP)
    ROLLOUT_CACHE.write_text(
        json.dumps(
            {
                "setting": setting,
                "dom_km": list(dom),
                "arrival_km": arrival_km,
                "spacing_km": spacing_km,
                "leg_km": leg_km,
                "eps": {k: _ep(v) for k, v in eps.items()},
            },
            indent=1,
        )
    )
    print(f"  rollouts cached → {ROLLOUT_CACHE}")


def _read_rollout_cache() -> tuple[dict, tuple, float, float, float]:
    paths.require(
        ROLLOUT_CACHE,
        "Run this step once without --behaviours-only: "
        "python -m experiments.paper_a run fig-atl3-strategies",
    )
    c = json.loads(ROLLOUT_CACHE.read_text())
    eps = {
        k: {
            "xy_km": np.asarray(v["xy_km"]),
            "source_km": np.asarray(v["source_km"]),
            "achieved": v["achieved"],
            "steps": v["steps"],
            "contact_km": None if v["contact_km"] is None else np.asarray(v["contact_km"]),
        }
        for k, v in c["eps"].items()
    }
    print(f"  rollouts from {ROLLOUT_CACHE} ({c['setting']} setting)")
    return (
        eps,
        tuple(c["dom_km"]),
        float(c["arrival_km"]),
        float(c["spacing_km"]),
        float(c["leg_km"]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-atl3-strategies",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--setting",
        choices=["range_independent", "range_dependent"],
        default="range_independent",
        help="the evaluation drawn and the environment the rollout panels step in",
    )
    parser.add_argument(
        "--panels-only",
        action="store_true",
        help="redraw the arrival and success panels without the rollouts",
    )
    parser.add_argument(
        "--behaviours-only",
        action="store_true",
        help="redraw behaviours.pdf from the cached rollouts of the last full run",
    )
    args = parser.parse_args(argv)
    setting = args.setting
    range_dependent = setting == "range_dependent"
    group = GROUP_RD if range_dependent else GROUP
    names = _DISPLAY_NAME_RD if range_dependent else _DISPLAY_NAME

    apply_style()
    if args.behaviours_only:
        _behaviours(*_read_rollout_cache(), group)
        return
    paths.require(
        STRAT_JSON,
        "Run the strategy comparison first: python -m experiments.paper_a run eval-strategies",
    )
    data = json.loads(STRAT_JSON.read_text())
    summ = {s_["label"]: s_ for s_ in data["summaries"]}
    if range_dependent and STRAT_JSON_RD.exists():
        # Sensor-using strategies scored in the Range-dependent setting replace
        # their Range-independent rows; sensor-blind ones are unchanged by construction.
        rd = json.loads(STRAT_JSON_RD.read_text())
        for s_ in rd["summaries"]:
            summ[s_["label"]] = s_
        print(f"  {len(rd['summaries'])} strategies from the Range-dependent evaluation")
    cap = int(data.get("cap_steps", 865))
    _curves(summ, cap, group, names)
    _bars(summ, group, names)
    if args.panels_only:
        return

    from stable_baselines3 import PPO

    from marlin.baselines import create_baseline
    from marlin.env.marlin_env import MarlinEnv

    from marlin.baselines import TransitPolicy

    from ..evaluation.strategies import SEEDED, SUITE

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    if range_dependent:
        from marlin.config.loader import load_config

        # Over the GEBCO seabed, at the converged depth step.
        env = MarlinEnv(load_config(converged(range_dependent_cfg(stored_env_config(dirs[0])))))
    else:
        env = MarlinEnv(evaluation_cfg(dirs[0]))
    print(f"  rollouts in the {setting.replace('_', '-')} setting")
    episode_seed = FIGURE_EPISODE_SEED
    print(f"  episode seed {episode_seed}")
    dom = (env.ocean.x_size / 1000.0, env.ocean.y_size / 1000.0)
    arrival_km = float(env.cfg.termination.min_range_m) / 1000.0
    # Roll out every trained seed on the shown episode and draw the seed whose
    # arrival time is the median of the ten (failures count as the cap), so the
    # panel shows a representative outcome rather than one seed's luck.
    trained = _find(summ, "Trained policy (")
    per_seed = trained["per_seed_success"]
    seed_eps = {}
    for seed_dir in dirs:
        policy = PPO.load(str(seed_dir / STAGE / "model.zip"), device="cpu")
        ep = _rollout(
            env,
            lambda o, p=policy: p.predict(o, deterministic=True)[0],
            lambda: None,
            episode_seed,
        )
        seed_eps[seed_dir.name] = ep
        print(
            f"  {seed_dir.name}: {ep['steps']} steps, reached={ep['achieved']} "
            f"(held-out success {per_seed.get(seed_dir.name, float('nan')):.2f})"
        )
    order = sorted(
        seed_eps, key=lambda k: (seed_eps[k]["steps"] if seed_eps[k]["achieved"] else cap + 1, k)
    )
    seed_name = order[(len(order) - 1) // 2]
    print(
        f"  trained policy shown: {seed_name} (median arrival time over the ten seeds on this episode)"
    )
    eps = {"Policy (Range-independent)": seed_eps[seed_name]}
    # The Range-dependent-trained policy is drawn only once it has been scored
    # (a row in the evaluation json, which records the checkpoint used).
    path_panels = list(PATH_PANELS)
    rd_row = _find(summ, "Trained policy, Range-dependent")
    rd_checkpoint = (
        paths.RESULTS_ROOT / rd_row["checkpoint"] if rd_row and rd_row.get("checkpoint") else None
    )
    if rd_checkpoint is not None and rd_checkpoint.exists():
        rd_policy = PPO.load(str(rd_checkpoint), device="cpu")
        eps["Policy (Range-dependent)"] = _rollout(
            env, lambda o: rd_policy.predict(o, deterministic=True)[0], lambda: None, episode_seed
        )
        print(f"  Range-dependent policy shown: {rd_checkpoint}")
    else:
        path_panels[path_panels.index("Policy (Range-dependent)")] = "Random search"
        print("  no scored Range-dependent policy: random search takes its panel")
    params = {name: p for name, _, _, p in SUITE}
    for _prefix, key, reg, _ in STRATEGIES:
        wanted = path_panels + ([] if range_dependent else MAIN_PATH_PANELS)
        if reg is None or key not in wanted:
            continue
        if reg == "transit":
            pol = TransitPolicy(env)
        elif reg in SEEDED:
            pol = create_baseline(reg, env, seed=data["seed_base"], **params[reg])
        else:
            pol = create_baseline(reg, env, **params[reg])
        eps[key] = _rollout(env, pol.act, pol.reset, episode_seed)
    env.close()
    for k, name in enumerate(path_panels):
        if name not in eps:
            continue
        ep = eps[name]
        print(f"  {name}: {ep['steps']} steps, reached={ep['achieved']}")
        _path_panel(name, ep, dom, arrival_km, show_ylabel=(k == 0), group=group)
    if not range_dependent:
        for k, name in enumerate(MAIN_PATH_PANELS):
            if name in eps:
                _path_panel(name, eps[name], dom, arrival_km, show_ylabel=(k % 3 == 0), group=group)
        spacing_km = float(data["track_spacing_m"]) / 1000.0
        leg_km = float(params["random_search"]["leg_m"]) / 1000.0
        _write_rollout_cache(eps, dom, arrival_km, spacing_km, leg_km, setting)
        _behaviours(eps, dom, arrival_km, spacing_km, leg_km, group)


if __name__ == "__main__":
    main()
