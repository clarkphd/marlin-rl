"""A record of every message of an episode: who sent it, who heard it, and why not."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from marlin.baselines.batched import Policy
from marlin.batched import make_batched
from marlin.comms.network import ARRIVED, FATES

#: Columns of the log, one row for each message and platform that listens.
COLUMNS = (
    "sent_h", "sender", "receiver", "distance_km", "sender_depth_m", "receiver_depth_m",
    "snr_db", "chance", "fate", "heard_source", "level_db", "passed_on", "news",
    "error_before_m", "error_after_m",
)  # fmt: skip


def record_messages(
    scenario: str | Path | dict[str, Any], policy: Policy, seed: int = 0, episodes: int = 1
) -> dict[str, Any]:
    """Play ``episodes`` episodes and keep a row for every message at every listener.

    ``heard_source`` and ``level_db`` are the content: whether the sender's
    sonar had a detection, and its level. ``passed_on`` lists other
    vehicles' reports in the message as ``origin:hops``, and ``news`` those
    reports, its own included, that the receiver did not know yet. The two
    errors are the receiver's distance from the source before and after the
    step in which the message arrived; its own sonar and other messages act
    in that step too.
    """
    env = make_batched(scenario, episodes, seed)
    names = [env._platforms[i].id for i in env.agents]
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, float] | None] = [None] * episodes
    playing = np.ones(episodes, dtype=bool)
    before = env._error(env._belief()[0])
    while playing.any():
        position = env.position[:, env.agents].copy()
        report = env.sent_report.copy()
        carried, hops = env._carried.copy(), env._carried_hops.copy()
        snr, chance, hour = env.link_snr.copy(), env.link_success.copy(), env.time_s / 3600.0
        kept: dict[str, Any] = {}
        reset = env._reset

        def last_look(which: Any, kept: dict[str, Any] = kept, reset: Any = reset) -> None:
            """The end of an episode, before the next one replaces it."""
            kept.update(_after(env))
            reset(which)

        env._reset = last_look  # type: ignore[method-assign,assignment]
        _, _, done, _, _, ended = env.step(policy(env))
        env._reset = reset  # type: ignore[method-assign]
        after = kept or _after(env)
        for e, r, s in np.argwhere(after["fate"] > 0):
            if not playing[e]:
                continue
            inside = {names[s]: 0} | {
                names[o]: int(hops[e, s, o]) + 1
                for o in range(env.A)
                if env._relays[s] and carried[e, s, o] and o not in (r, s)
            }
            arrived = FATES[after["fate"][e, r, s] - 1] == ARRIVED
            fresh = [
                o for o, n in inside.items()
                if arrived and after["news"][e, r, names.index(o)]
                and after["hops"][e, r, names.index(o)] == n
            ]  # fmt: skip
            heard = bool(report[e, s, 4] > 0.5)
            rows.append(
                {
                    "episode": int(e),
                    "sent_h": float(hour[e]),
                    "sender": names[s],
                    "receiver": names[r],
                    "distance_km": float(np.linalg.norm(position[e, s] - position[e, r])) / 1e3,
                    "sender_depth_m": float(position[e, s, 2]),
                    "receiver_depth_m": float(position[e, r, 2]),
                    "snr_db": float(snr[e, r, s]),
                    "chance": float(chance[e, r, s]),
                    "fate": FATES[after["fate"][e, r, s] - 1],
                    "heard_source": heard,
                    "level_db": float(report[e, s, 3]) if heard else None,
                    "passed_on": " ".join(f"{o}:{n}" for o, n in inside.items() if n),
                    "news": " ".join(fresh),
                    "error_before_m": float(before[e, r]),
                    "error_after_m": float(after["error"][e, r]),
                }
            )
        for e, summary in zip(np.flatnonzero(done), ended, strict=True):
            if playing[e]:
                summaries[e], playing[e] = summary, False
        before = env._error(env._belief()[0])
    env.close()
    return {"agents": names, "messages": rows, "summaries": summaries}


def _after(env: Any) -> dict[str, Any]:
    return {
        "fate": env.fate.copy(),
        "news": env.news.copy(),
        "hops": env.hops.copy(),
        "error": env._error(env._belief()[0]).copy(),
    }


def summarise(log: dict[str, Any]) -> str:
    """Who reaches whom, why messages fail, and how news travels, as text."""
    names, rows = log["agents"], log["messages"]
    if not rows:
        return "no message was sent to a listener"
    width = max(len(n) for n in names) + 2
    lines = ["Messages that arrived / sent, by sender (row) and receiver (column):"]
    lines.append(" " * width + "".join(f"{n:>{width + 4}}" for n in names))
    for s in names:
        cells = []
        for r in names:
            here = [m for m in rows if m["sender"] == s and m["receiver"] == r]
            got = sum(m["fate"] == ARRIVED for m in here)
            cells.append(f"{got}/{len(here)}" if here else "-")
        lines.append(f"{s:<{width}}" + "".join(f"{c:>{width + 4}}" for c in cells))
    lines.append("What became of them:")
    lines += [f"  {count:6d}  {fate}" for fate, count in Counter(m["fate"] for m in rows).items()]
    if any(m["passed_on"] for m in rows):
        relayed = sum(o != m["sender"] for m in rows for o in m["news"].split())
        total = sum(len(m["news"].split()) for m in rows)
        lines.append(f"Reports new to their reader: {total}, of which {relayed} were passed on")
    return "\n".join(lines)


def write_csv(log: dict[str, Any], out: str | Path) -> Path:
    with Path(out).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ("episode", *COLUMNS))
        writer.writeheader()
        for row in log["messages"]:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    return Path(out)


def plot_messages(log: dict[str, Any], out: str | Path, title: str = "") -> Path:
    """Who hears whom, how arrivals fall with distance, and how news reached its reader."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, rows = log["agents"], log["messages"]
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(12.5, 3.9), layout="constrained", width_ratios=(1.1, 1.2, 1.0)
    )
    share = np.full((len(names), len(names)), np.nan)
    for s, sender in enumerate(names):
        for r, receiver in enumerate(names):
            here = [
                m["fate"] == ARRIVED
                for m in rows
                if m["sender"] == sender and m["receiver"] == receiver
            ]
            if here:
                share[s, r] = 100.0 * np.mean(here)
                left.text(r, s, f"{share[s, r]:.0f}", ha="center", va="center")
            else:
                left.text(r, s, "none", ha="center", va="center", color="grey")
    left.imshow(share, cmap="Blues", vmin=0, vmax=140)
    left.set_xticks(range(len(names)), names, fontsize=8)
    left.set_yticks(range(len(names)), names, fontsize=8)
    left.set(xlabel="Receiver", ylabel="Sender", title="Messages that arrived (%)")

    distance = np.array([m["distance_km"] for m in rows])
    arrived = np.array([m["fate"] == ARRIVED for m in rows])
    chance = np.array([m["chance"] for m in rows])
    edges = np.linspace(0.0, max(float(distance.max(initial=0.0)), 1e-3), 13)
    where = np.clip(np.digitize(distance, edges) - 1, 0, 11)
    full = [k for k in range(12) if (where == k).any()]
    centre = (edges[:-1] + edges[1:]) / 2
    middle.bar(
        centre[full], [100 * arrived[where == k].mean() for k in full],
        width=0.85 * edges[1], color="#9ecae1", label="arrived",
    )  # fmt: skip
    middle.plot(
        centre[full], [100 * chance[where == k].mean() for k in full],
        "o-", color="#08306b", ms=4, label="expected from the link alone",
    )  # fmt: skip
    middle.set(xlabel="Distance (km)", ylabel="Messages (%)", title="Arrivals against distance")
    middle.legend(fontsize=8)

    ways: Counter[int] = Counter()
    for m in rows:
        passed = dict(item.split(":") for item in m["passed_on"].split())
        ways.update(int(passed.get(origin, 0)) for origin in m["news"].split())
    total = max(sum(ways.values()), 1)
    most = max([*ways, 1])
    right.bar(range(most + 1), [100 * ways[k] / total for k in range(most + 1)], color="#4292c6")
    right.set_xticks(range(most + 1))
    right.set(
        xlabel="Vehicles that passed it on", ylabel="Reports (%)", title="How news reached a reader"
    )
    for axis in (middle, right):
        axis.grid(alpha=0.3, axis="y")
        axis.set_axisbelow(True)
    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return Path(out)
