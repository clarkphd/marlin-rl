#!/usr/bin/env python
"""MARLIN training dashboard — thin launcher over ``marlin.dashboard``.

The dashboard is part of the marlin package (``src/marlin/dashboard``):
run discovery, curriculum training runs, the web UI, episode playback, and the
environment visualiser all live there, served by ``marlin dashboard``.
This script keeps the original terminal workflow (snapshot, ``--watch``,
``--json`` liveness checks) and forwards ``--serve`` to the package
server, so existing queue tooling and SSH habits keep working.

Usage
-----
::

    python experiments/dashboard.py                 # one terminal snapshot
    python experiments/dashboard.py --watch 60      # refresh every 60 s
    python experiments/dashboard.py --json          # machine-readable
    python experiments/dashboard.py --serve 8765    # the full web dashboard

Exit status is 0 when every discovered run is running or done, 1 when
any run is stale, so ``--json`` doubles as a liveness probe.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from marlin.dashboard.core import (  # noqa: E402
    DEFAULT_STALE_AFTER_S,
    Run,
    collect_training_runs,
)

_SPARK = "▁▂▃▄▅▆▇█"


def _supports_colour() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


class _C:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _w(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.enabled else s

    def dim(self, s: str) -> str:
        return self._w("2", s)

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def green(self, s: str) -> str:
        return self._w("32", s)

    def yellow(self, s: str) -> str:
        return self._w("33", s)

    def red(self, s: str) -> str:
        return self._w("31", s)

    def cyan(self, s: str) -> str:
        return self._w("36", s)


def _fmt_steps(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}G"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return f"{n:.0f}"


def _fmt_duration(seconds: float) -> str:
    if seconds < 0 or seconds != seconds or seconds == float("inf"):
        return "-"
    s = int(seconds)
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    if d:
        return f"{d}d {h:02d}h"
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m"


def _sparkline(values: list[float], width: int = 24) -> str:
    if not values:
        return ""
    if len(values) > width:
        step = len(values) / width
        values = [values[min(int(i * step), len(values) - 1)] for i in range(width)]
    out = []
    for v in values:
        v = 0.0 if v != v else max(0.0, min(1.0, v))
        out.append(_SPARK[min(int(v * (len(_SPARK) - 1) + 0.5), len(_SPARK) - 1)])
    return "".join(out)


def _bar(frac: float, width: int = 18) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(frac * width)
    return "█" * filled + "·" * (width - filled)


_STATUS_STYLE = {
    "start": ("cyan", "START"),
    "running": ("cyan", "RUN "),
    "done": ("green", "DONE"),
    "stale": ("yellow", "STALE"),
    "error": ("red", "ERR "),
}


def render(runs: list[Run], colour: bool) -> str:
    c = _C(colour)
    width = shutil.get_terminal_size((120, 40)).columns
    out = [f"{c.bold('MARLIN training dashboard')}   {c.dim(time.strftime('%Y-%m-%d %H:%M:%S'))}"]
    if not runs:
        out.append(c.dim("  No runs found — point --root at a results tree."))
        return "\n".join(out)
    counts: dict[str, int] = {}
    for r in runs:
        counts[r.status] = counts.get(r.status, 0) + 1
    order = ("running", "start", "done", "stale", "error")
    out.append(
        c.dim(
            f"  {len(runs)} run(s): "
            + ", ".join(f"{counts[k]} {k}" for k in order if counts.get(k))
        )
    )
    out.append("")
    for r in runs:
        style, tag = _STATUS_STYLE[r.status]
        out.append(f"  {getattr(c, style)(tag)}  {c.bold(r.label)}  {c.dim(r.stage)}")
        if r.error:
            out.append(f"        {c.red(r.error)}")
            out.append("")
            continue
        if not r.n_evals:
            out.append(
                f"        {c.dim('waiting for first evaluation')}"
                f"   budget {_fmt_steps(r.budget) if r.budget else '?'} steps"
                f"   started {_fmt_duration(r.age_s)} ago"
            )
            out.append("")
            continue
        out.append(
            f"        {_bar(r.frac)} {100 * r.frac:5.1f}%  "
            f"{_fmt_steps(r.steps)}/{_fmt_steps(r.budget)} steps"
        )
        timing = f"        elapsed {_fmt_duration(r.elapsed_s)}   {r.steps_per_s:6.1f} steps/s"
        if r.status == "running" and r.frac < 1.0:
            timing += f"   ETA {_fmt_duration(r.eta_s)}"
        if r.resumes:
            timing += c.dim(f"   ({r.resumes} resume{'s' if r.resumes > 1 else ''})")
        if r.status == "stale":
            timing += c.yellow(f"   no eval for {_fmt_duration(r.age_s)}")
        out.append(timing)

        def _pc(v: float) -> str:
            return "  -  " if v != v else f"{100.0 * v:4.0f}%"

        metrics = (
            f"        success {_pc(r.success)}   LCB95 {_pc(r.lcb)}"
            f"   best {_pc(r.best)}"
            f"   return {'-' if r.reward != r.reward else f'{r.reward:.0f}'}"
            f"   evals {r.n_evals}"
        )
        if r.promoted:
            metrics += c.green("   promoted")
        out.append(metrics)
        if r.history:
            spark_w = max(12, min(48, width - 30))
            out.append(f"        {c.dim('success')} {_sparkline(r.history, spark_w)}")
        out.append("")
    return "\n".join(out)


def to_json(runs: list[Run]) -> str:
    return json.dumps(
        [
            {
                "experiment": r.experiment,
                "seed": r.seed,
                "stage": r.stage,
                "path": str(r.path),
                "status": r.status,
                "steps": r.steps,
                "budget": r.budget,
                "fraction": r.frac,
                "elapsed_s": r.elapsed_s,
                "steps_per_s": r.steps_per_s,
                "eta_s": r.eta_s,
                "success_rate": None if r.success != r.success else r.success,
                "wilson_lcb95": None if r.lcb != r.lcb else r.lcb,
                "best_success_rate": None if r.best != r.best else r.best,
                "mean_reward": None if r.reward != r.reward else r.reward,
                "n_evals": r.n_evals,
                "resumes": r.resumes,
                "promoted": r.promoted,
                "completed": r.completed,
                "propagation": r.propagation,
                "error": r.error,
            }
            for r in runs
        ],
        indent=2,
    )


def _flat_runs(roots: list[Path], pattern: str, stale_s: float) -> list[Run]:
    runs: list[Run] = []
    for tr in collect_training_runs(roots, pattern, stale_s):
        runs.extend(tr.stages)
    order = {"running": 0, "start": 1, "stale": 2, "error": 3, "done": 4}
    runs.sort(key=lambda r: (order.get(r.status, 5), r.label, r.stage_index))
    return runs


def default_roots() -> list[Path]:
    return sorted(p for p in HERE.glob("*/results") if p.exists())


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Live dashboard for MARLIN training runs.",
        epilog="Run with --watch 60 to refresh once a minute, or --serve "
        "for the full web dashboard (curves, episodes, environments).",
    )
    ap.add_argument("--root", action="append", type=Path)
    ap.add_argument("--filter", default="")
    ap.add_argument("--watch", type=float, metavar="SECONDS")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--serve", nargs="?", const=8765, type=int, metavar="PORT")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument(
        "--stale-after",
        type=float,
        default=DEFAULT_STALE_AFTER_S / 60.0,
        metavar="MINUTES",
    )
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    stale_s = max(0.0, args.stale_after) * 60.0
    roots = args.root or default_roots()
    colour = _supports_colour() and not args.no_color

    if args.serve:
        from marlin.dashboard.server import serve

        return serve(roots, args.filter, args.host, args.serve, stale_s)

    if args.json:
        runs = _flat_runs(roots, args.filter, stale_s)
        print(to_json(runs))
        return 1 if any(r.status == "stale" for r in runs) else 0

    if args.watch:
        try:
            while True:
                runs = _flat_runs(roots, args.filter, stale_s)
                sys.stdout.write("\033[2J\033[H" if colour else "\n" * 3)
                print(render(runs, colour))
                print(_C(colour).dim(f"  refreshing every {args.watch:g}s — Ctrl-C to quit"))
                sys.stdout.flush()
                time.sleep(args.watch)
        except KeyboardInterrupt:
            print()
            return 0

    runs = _flat_runs(roots, args.filter, stale_s)
    print(render(runs, colour))
    return 1 if any(r.status == "stale" for r in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
