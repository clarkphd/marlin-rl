#!/usr/bin/env python
"""The full-mode direct baseline's step cap for one seed, from the measured curriculum clock (1 Nov 2026).

The direct run (pcv5_direct) must reach the curriculum's wall-clock so that its checkpoint at that clock can be scored
against C4sel (H1). The cap is the C4sel clock end (pcv5_numbers.build: the measured sum of the stage hours, S1-S3
to C4sel) times the full-mode direct rate (163 steps/s, the pcv4 direct run's mean over 28M steps), rounded up to the
next million plus a one-million margin; the scorer later picks the checkpoint at the run's own measured rate. If the
clock is not available the pcv4 point (18M) is printed, so the chain never stalls on this.

Usage: direct_cap.py <seed> [--rate STEPS_PER_S] [--fallback STEPS] [--margin STEPS]     prints the cap in steps
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcv5_numbers  # noqa: E402

FULL_MODE_RATE = 163.0  # steps/s, pcv4_direct seed 44 (28M steps in 47.8 h)


def cap_for(seed: int, rate: float = FULL_MODE_RATE, fallback: int = 18_000_000, margin: int = 1_000_000) -> tuple[int, str]:
    num = pcv5_numbers.build()
    clock = (num.get("clock_end") or {}).get(str(seed), {}).get("C4sel")
    if clock is None:
        return fallback, f"C4sel clock for seed {seed} not available; fallback {fallback}"
    steps = clock * 3600.0 * rate
    cap = int(math.ceil(steps / 1e6) * 1e6) + margin
    return cap, f"seed {seed}: C4sel clock end {clock:.2f} h x {rate:.0f} steps/s = {steps / 1e6:.1f}M -> cap {cap / 1e6:.0f}M"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("seed", type=int)
    ap.add_argument("--rate", type=float, default=FULL_MODE_RATE)
    ap.add_argument("--fallback", type=int, default=18_000_000)
    ap.add_argument("--margin", type=int, default=1_000_000)
    a = ap.parse_args()
    cap, note = cap_for(a.seed, a.rate, a.fallback, a.margin)
    print(note, file=sys.stderr)
    print(cap)


if __name__ == "__main__":
    main()
