"""Resident memory of one environment copy through build, reset, stepping and idling.

A diagnostic for the memory panel of the performance figure: it follows the
resident set size of a single process as it imports the library, constructs
the environment of one propagation setting, resets it, steps it 1000 times
and then idles, and prints one JSON line per measurement (with the macOS
``footprint`` summary at the main stages). It shows that the instantaneous
resident size of an idle or slowly stepping process falls as the operating
system compresses untouched pages, which is why the figure reports the peak.

The environment is the benchmark configuration of
``figures.performance_benchmarks.mode_config`` (15 Hz; the spherical setting
at 100 Hz). Nothing is written; redirect the output to keep it.

Light (about a minute plus the idle time), but meaningful only on an
otherwise idle machine.

    python -m experiments.paper_a run bench-memory MODE IDLE_S
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time


def _rss_mb() -> float:
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True
    )
    return int(out.stdout.strip()) / 1024.0


def _footprint() -> list[str]:
    try:
        out = subprocess.run(
            ["footprint", "-p", str(os.getpid())], capture_output=True, text=True, timeout=20
        )
        keep = [
            line.strip()
            for line in out.stdout.splitlines()
            if any(
                k in line.lower()
                for k in ("phys_footprint", "compressed", "dirty", "swapped", "total")
            )
        ]
        return keep[:8]
    except Exception as e:
        return [f"footprint unavailable: {e}"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run bench-memory", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "mode",
        metavar="MODE",
        choices=("spherical", "pyram_cached", "pyram_full"),
        help="propagation setting: spherical, pyram_cached (Range-independent) "
        "or pyram_full (Range-dependent)",
    )
    parser.add_argument(
        "idle_s",
        metavar="IDLE_S",
        type=float,
        help="seconds to idle after the 1000 steps, measuring every 10 s",
    )
    args = parser.parse_args(argv)
    t0 = time.time()

    def rec(stage, **kw):
        d = {
            "stage": stage,
            "t": round(time.time() - t0, 1),
            "rss_mb": round(_rss_mb(), 1),
            "numba": "numba" in sys.modules,
            "pyram": "pyram" in sys.modules,
        }
        d.update(kw)
        print(json.dumps(d), flush=True)

    # The imports are part of what is measured, so each sits between two records.
    rec("start")
    from ..figures.performance_benchmarks import mode_config  # imports matplotlib too

    rec("after_fig_module_import")
    cfg = mode_config(args.mode)
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    rec("after_marlin_import")
    env = MarlinEnv(load_config(cfg))
    rec("after_construct")
    env.reset(seed=0)
    gc.collect()
    rec("after_reset", fp=_footprint())
    n = 0
    for target in (1, 10, 100, 200, 400, 600, 800, 1000):
        while n < target:
            env.step(env.action_space.sample())
            n += 1
        rec(f"after_{n}_steps")
    rec("after_1000_steps_footprint", fp=_footprint())
    t_idle0 = time.time()
    while time.time() - t_idle0 < args.idle_s:
        time.sleep(10)
        rec("idle")
    rec("end", fp=_footprint())


if __name__ == "__main__":
    main()
