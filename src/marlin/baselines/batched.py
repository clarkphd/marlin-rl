"""Baseline policies for localisation, run on the batched environment.

Each policy maps the environment to one action per agent and environment.
Every agent decides from its own tracker and its own estimated position
only, as a trained policy does; none sees the true target.

``infotaxis`` and ``space_aware_infotaxis`` follow Vergassola et al.,
"'Infotaxis' as a strategy for searching without gradients" (Nature 445,
2007) and Loisy and Eloy, "Searching for a source without gradients: how
good is infotaxis and how to beat it" (Proc. R. Soc. A 478, 20220118,
2022). Both look one step ahead: for each heading they take the expected
value, over what the sonar might read at the place that heading leads to,
of a cost of the updated belief. Infotaxis uses the belief's entropy
``H`` (bits). Space-aware infotaxis uses Loisy and Eloy's Eq. 24,

    J = log2(D + 2**(H - 1) - 1/2),

where ``D`` is the mean distance from the agent to the target under the
belief. Three things differ from the papers, which work on a grid with a
source that is found on contact:

* the belief is the tracker's particles, and entropy is taken over square
  cells one step of travel wide, so ``D`` (in steps) and ``2**(H - 1)``
  (in cells) keep the units of Eq. 24;
* ``D`` is the straight-line distance, since the vehicle is not confined
  to grid axes;
* a reading is a detection with a signal-to-noise ratio or no detection,
  so the sum over readings runs over no detection and bands of
  signal-to-noise ratio; there is no "found" reading.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from marlin.batched import make_batched
from marlin.batched.localisation import BatchedLocalisation
from marlin.platforms.actions import HeadingActions, HeadingDiveActions
from marlin.tasks.localise import Standoff

Actions = NDArray[np.int64]
Policy = Callable[[BatchedLocalisation], Actions]

#: Upper edges (dB above the detection threshold) of the signal-to-noise
#: bands a detection is sorted into when looking ahead.
SNR_BANDS_DB = (3.0, 6.0, 10.0, 15.0, 25.0, np.inf)

#: Largest chance of being too close to the source that the look-ahead with a
#: distance rule accepts for its next position.
STANDOFF_RISK = 0.05


def _headings(env: BatchedLocalisation, agent: int) -> tuple[NDArray[np.float64], Actions]:
    """The headings an agent can steer level, and the action that gives each."""
    actions = env._platforms[env.agents[agent]].actions
    if isinstance(actions, HeadingActions):
        return actions._headings, np.arange(actions._headings.size)
    if isinstance(actions, HeadingDiveActions):
        table = np.asarray(actions._table)
        level = np.flatnonzero(table[:, 1] == 0.0)
        return table[level, 0], level
    raise ValueError("this baseline needs agents with 'heading' or 'heading_dive' actions")


def random_policy(env: BatchedLocalisation) -> Actions:
    """A heading drawn afresh at every step."""
    return env.rng.integers(0, env.n_actions, (env.n, env.A))


def greedy_policy(env: BatchedLocalisation) -> Actions:
    """Steer at the mean of the tracker's belief."""
    mean, _ = env._belief()
    own = env.nav_position[:, env.agents, :2]
    bearing = np.arctan2(mean[..., 1] - own[..., 1], mean[..., 0] - own[..., 0])
    out = np.zeros((env.n, env.A), dtype=np.int64)
    for a in range(env.A):
        headings, index = _headings(env, a)
        gap = np.angle(np.exp(1j * (bearing[:, a, None] - headings[None, :])))
        out[:, a] = index[np.argmin(np.abs(gap), axis=1)]
    return out


def _legs(
    env: BatchedLocalisation, agent: int, dive: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], Actions]:
    """Heading, pitch and index of each action to look ahead along: level ones, or all."""
    actions = env._platforms[env.agents[agent]].actions
    if dive and isinstance(actions, HeadingDiveActions):
        table = np.asarray(actions._table)
        return table[:, 0], table[:, 1], np.arange(table.shape[0])
    headings, index = _headings(env, agent)
    return headings, np.zeros(headings.size), index


def _standoff_m(env: BatchedLocalisation) -> float:
    """Distance to the source below which the task takes points off, or zero."""
    terms = [term for _, _, term in env._reward_terms]
    return max((t.distance_m for t in terms if isinstance(t, Standoff)), default=0.0)


def _lookahead(
    env: BatchedLocalisation,
    space_aware: bool,
    particles: int,
    dive: bool = False,
    keep_out_m: float = 0.0,
    risk: float = STANDOFF_RISK,
) -> Actions:
    if len(env._trackers) != env.A:
        raise ValueError("the look-ahead baselines need one tracker per agent")
    n = env.n
    out = np.zeros((n, env.A), dtype=np.int64)
    stride = max(env.N // particles, 1)
    for a, i in enumerate(env.agents):
        tracker = env._trackers[a]
        headings, pitch, index = _legs(env, a, dive)
        H = headings.size
        p = env.particles[:, a, ::stride].astype(np.float64)  # (n, K, 4)
        w = env.weights[:, a, ::stride].astype(np.float64)
        w = w / w.sum(axis=1, keepdims=True)
        K = p.shape[1]
        step = float(np.mean(env.speed[:, i])) * env.dt
        own = env.nav_position[:, i]
        level = step * np.cos(pitch)
        ahead = own[:, None, :2] + np.stack(
            [level * np.cos(headings), level * np.sin(headings)], axis=1
        )
        ahead = np.clip(ahead, 0.0, env.size[:2])  # (n, H, 2)
        depth = np.clip(own[:, 2, None] + step * np.sin(pitch), 0.0, env.size[2])  # (n, H)
        distance = np.hypot(
            p[:, None, :, 0] - ahead[:, :, None, 0], p[:, None, :, 1] - ahead[:, :, None, 1]
        )  # (n, H, K)

        # What each particle says the sonar would read at each place ahead.
        frequency = float(env.frequency[0, a]) or float(env._tones[0][1])
        loss = env._tracker_loss(
            tracker,
            distance.astype(np.float32),
            p[:, None, :, 2].astype(np.float32),
            depth[:, :, None].astype(np.float32),
            frequency,
        )
        noise: Any = tracker.noise_level_db
        if noise is None:
            noise = env.noise[:, a, None, None]
        predicted = p[:, None, :, 3] - loss - noise
        threshold, sigma = tracker.detection_threshold_db, tracker.snr_sigma_db
        edges = threshold + np.concatenate([[-np.inf, 0.0], SNR_BANDS_DB])
        below = [ndtr((edge - predicted) / sigma) for edge in edges]

        # Rank of each particle's cell among the cells its environment's particles fill.
        cell = np.floor(p[..., 0] / step).astype(np.int64) * 1_000_003 + np.floor(
            p[..., 1] / step
        ).astype(np.int64)
        order = np.argsort(cell, axis=1)
        ordered = np.take_along_axis(cell, order, axis=1)
        rank_sorted = np.concatenate(
            [np.zeros((n, 1), dtype=np.int64), np.cumsum(np.diff(ordered, axis=1) != 0, axis=1)],
            axis=1,
        )
        rank = np.empty_like(rank_sorted)
        np.put_along_axis(rank, order, rank_sorted, axis=1)
        slot = (np.arange(n * H)[:, None] * K + np.repeat(rank, H, axis=0)).ravel()

        expected = np.zeros((n, H))
        for low, high in itertools.pairwise(below):
            likelihood = high - low  # (n, H, K)
            joint = w[:, None, :] * likelihood
            chance = joint.sum(axis=2)  # (n, H)
            posterior = joint / np.maximum(chance, 1e-300)[:, :, None]
            mass = np.bincount(slot, weights=posterior.ravel(), minlength=n * H * K)
            mass = mass.reshape(n, H, K)
            entropy = -np.sum(mass * np.log2(np.maximum(mass, 1e-300)), axis=2)
            if space_aware:
                mean_distance = np.sum(posterior * distance, axis=2) / step
                cost = np.log2(np.maximum(mean_distance + 2.0 ** (entropy - 1.0) - 0.5, 1e-9))
            else:
                cost = entropy
            expected += chance * cost
        # Break ties at random, or every vehicle with a flat belief heads east.
        expected += env.rng.uniform(0.0, 1e-9, expected.shape)
        if keep_out_m > 0.0:
            # Rule out the moves that probably end too close; if all do, take the least likely.
            close = np.sum(w[:, None, :] * (distance < keep_out_m), axis=2)  # (n, H)
            expected = np.where(close > risk, 1e6 * (1.0 + close), expected)
        out[:, a] = index[np.argmin(expected, axis=1)]
    return out


def infotaxis_policy(env: BatchedLocalisation, particles: int = 500) -> Actions:
    """The heading with the lowest expected entropy of the belief after one step."""
    return _lookahead(env, space_aware=False, particles=particles)


def space_aware_infotaxis_policy(env: BatchedLocalisation, particles: int = 500) -> Actions:
    """The heading with the lowest expected value of Loisy and Eloy's ``J`` after one step."""
    return _lookahead(env, space_aware=True, particles=particles)


def space_aware_infotaxis_dive_policy(env: BatchedLocalisation, particles: int = 500) -> Actions:
    """Space-aware infotaxis over every action, climbs and dives included."""
    return _lookahead(env, space_aware=True, particles=particles, dive=True)


def space_aware_infotaxis_standoff_policy(
    env: BatchedLocalisation, particles: int = 500, risk: float = STANDOFF_RISK
) -> Actions:
    """Space-aware infotaxis that keeps the distance to the source that the task asks for.

    It leaves out each heading whose next position is, under the agent's own
    belief, closer than the task's ``standoff`` distance with a chance above
    ``risk``. Without a ``standoff`` term it is plain space-aware infotaxis.
    """
    return _lookahead(env, True, particles, keep_out_m=_standoff_m(env), risk=risk)


POLICIES: dict[str, Policy] = {
    "random": random_policy,
    "greedy": greedy_policy,
    "infotaxis": infotaxis_policy,
    "space_aware_infotaxis": space_aware_infotaxis_policy,
    "space_aware_infotaxis_dive": space_aware_infotaxis_dive_policy,
    "space_aware_infotaxis_standoff": space_aware_infotaxis_standoff_policy,
}


def trained_policy(
    path: str | Path, scenario: str | Path | None = None, greedy: bool = True
) -> Policy:
    """A saved policy as a callable; the network kind is read from the file.

    ``greedy`` takes the most probable action; otherwise actions are sampled.
    """
    import torch

    if any(key.startswith("memory.") for key in torch.load(Path(path), weights_only=True)["model"]):
        from marlin.train.recurrent import recurrent_policy

        return recurrent_policy(path, greedy)

    from marlin.train.mappo import ActorCritic

    saved = torch.load(Path(path), weights_only=True)
    weights = saved["model"]
    hidden = int(saved["config"]["hidden"])
    net: Any = None

    def act(env: BatchedLocalisation) -> Actions:
        nonlocal net
        if net is None:
            net = ActorCritic(env.obs_size, env.A, env.state_size, env.n_actions, hidden)
            net.load_state_dict(weights)
        obs = torch.as_tensor(env.observe()[0])
        with torch.no_grad():
            dist = net.policy(obs)
            chosen = dist.probs.argmax(-1) if greedy else dist.sample()
        return np.asarray(chosen.numpy(), dtype=np.int64)

    return act


def evaluate(
    scenario: str | Path | dict[str, Any],
    policy: Policy,
    episodes: int = 256,
    seed: int = 1000,
    trace: int = 0,
) -> dict[str, Any]:
    """Run ``episodes`` episodes, one per environment copy, and summarise them.

    Every policy given the same ``seed`` meets the same targets and starting
    positions. The result holds the mean of each episode value, the
    standard error of the mean under ``_se``, and the per-episode values
    under ``episodes``. With ``trace`` > 0 the true tracks, the targets and
    each agent's error at every step are kept for the first ``trace``
    environments, under ``traces``.
    """
    env = make_batched(scenario, episodes, seed)
    first: list[dict[str, float] | None] = [None] * episodes
    traces: list[dict[str, list[Any]]] = [
        {"agents": [], "targets": [], "error_m": [], "detected": []} for _ in range(trace)
    ]
    open_trace = np.ones(trace, dtype=bool)
    remaining = episodes
    while remaining:
        for k in np.flatnonzero(open_trace):
            traces[k]["agents"].append(env.position[k, env.agents].tolist())
            traces[k]["targets"].append(env.position[k, env.targets].tolist())
            traces[k]["error_m"].append(env._error(env._belief()[0])[k].tolist())
            traces[k]["detected"].append(env.detected[k].astype(int).tolist())
        _, _, done, _, _, summaries = env.step(policy(env))
        for b, summary in zip(np.flatnonzero(done), summaries, strict=True):
            if first[b] is None:
                first[b] = summary
                remaining -= 1
            if b < trace:
                open_trace[b] = False
    env.close()
    rows = [row for row in first if row is not None]
    result: dict[str, Any] = {"episodes_run": episodes}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        result[key] = float(values.mean())
        result[f"{key}_se"] = float(values.std(ddof=1) / np.sqrt(values.size))
    succeeded = np.array([row["success"] for row in rows]) > 0
    lengths = np.array([row["length"] for row in rows])
    result["length_when_successful"] = float(lengths[succeeded].mean()) if succeeded.any() else None
    result["episodes"] = rows
    if trace:
        result["traces"] = traces
    return result


def hand_over(search: Policy, fix: Policy | None = None, spread_m: float = 1000.0) -> Policy:
    """``search`` until an agent's belief is tighter than ``spread_m``, then ``fix``.

    Each agent switches on its own belief, and switches back if the belief
    widens again. ``fix`` is steering at the belief unless given. Trained
    policies tend to find a distant source more often than the rules, and
    the rules place it more sharply once found; this joins the two.
    """
    fix = fix or POLICIES["greedy"]

    def act(env: BatchedLocalisation) -> Actions:
        searching = np.asarray(search(env))
        if searching.ndim != 2:
            raise ValueError("hand_over needs a search policy that gives one action per agent")
        tight = env._belief()[1] < spread_m
        return np.where(tight, np.asarray(fix(env)), searching).astype(np.int64)

    return act


def named_policy(name: str, scenario: str | Path | None = None) -> Policy:
    """A policy from its name on the command line.

    A baseline's name, the path of a saved policy, or
    ``hand_over:<path>`` or ``hand_over:<path>:<spread in metres>`` for a
    saved policy that hands over to steering at the belief.
    """
    if name in POLICIES:
        return POLICIES[name]
    if name.startswith("hand_over:"):
        path, _, spread = name[len("hand_over:") :].partition(":")
        return hand_over(trained_policy(path, scenario), spread_m=float(spread or 1000.0))
    return trained_policy(name, scenario)
