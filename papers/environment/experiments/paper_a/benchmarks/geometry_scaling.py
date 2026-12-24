"""Range-dependent solve time against frequency for three fixed domain sizes.

One parabolic-equation solution is what a step of the Range-dependent
setting costs. It is timed at six frequencies (10-200 Hz) for three named
geometries, so a reader can look up the one closest to their own problem:

    40 km x 200 m   shallow shelf slice
    40 km x 3 km    deep slice, training-domain extent
    100 km x 3 km   deep long-range slice

Each point is the median of ``N_REPEATS`` solves on a Munk sound-speed
column over a flat seabed (the cost depends on the solver grid, not on the
profile, so the same profile is used at every depth). The rows, the
processor name and the Python version are written to
``performance_benchmarks/geometry_scaling.npz``, from which the
``fig-performance-benchmarks`` step draws its ``geometry_scaling`` panel
(the frequency-scaling panel of the paper's performance figure).

A few minutes (72 solutions, the longest about 20 s each), but the timings
are only meaningful on an otherwise idle machine.

    python -m experiments.paper_a run bench-geometry-scaling
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import subprocess
import time

import numpy as np

from .. import paths

N_REPEATS = 3
FREQUENCIES = [10, 15, 25, 50, 100, 200]
GEOMETRIES = [
    ("40 km x 200 m", 40_000.0, 200.0),
    ("40 km x 3 km", 40_000.0, 3_000.0),
    ("100 km x 3 km", 100_000.0, 3_000.0),
]


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run bench-geometry-scaling",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.base import OceanSlice
    from marlin.ocean.sound_speed import munk_ssp

    results = []
    for label, max_range, max_depth in GEOMETRIES:
        nr, nz = 200, 250
        ranges = np.linspace(0, max_range, nr)
        depths = np.linspace(0, max_depth, nz)
        ss_2d = np.tile(munk_ssp(depths)[np.newaxis, :], (nr, 1))
        rr, zz = np.meshgrid(ranges, depths, indexing="ij")
        ocean_slice = OceanSlice(
            sound_speeds=ss_2d,
            ranges=ranges,
            depths=depths,
            bathymetry=np.full(nr, max_depth),
            density=np.full(nr, 1.5),
            ssr=np.full(nr, 0.912),
            attenuation=np.full(nr, 0.5),
            source_depth=50.0,
            receiver_depth=50.0,
            total_range=max_range,
            rr_mesh=rr,
            zz_mesh=zz,
        )
        model = PyRAMModel(
            dr_coeff=2.0,
            dz_coeff=0.125,
            ndr=1,
            ndz=1,
            np_=8,
            max_range_m=max_range,
            max_depth_m=max_depth,
        )
        for freq in FREQUENCIES:
            print(f"  {label} @ {freq} Hz ...", flush=True)
            r0 = model.run(ocean_slice, freq, 50.0, 50.0)  # warm-up
            times = []
            for _ in range(N_REPEATS):
                t0 = time.perf_counter()
                model.run(ocean_slice, freq, 50.0, 50.0)
                times.append(time.perf_counter() - t0)
            grid_points = len(r0.ranges) * len(r0.depths)
            results.append(
                dict(
                    label=label,
                    max_range_m=max_range,
                    max_depth_m=max_depth,
                    frequency_hz=freq,
                    solve_time_s_median=float(np.median(times)),
                    solve_time_s_min=float(np.min(times)),
                    solve_time_s_max=float(np.max(times)),
                    grid_points=int(grid_points),
                )
            )
            print(
                f"    median {np.median(times):.2f} s, grid {grid_points:,} points",
                flush=True,
            )

    out = paths.output_dir("performance_benchmarks") / "geometry_scaling.npz"
    hw = platform.processor() or platform.machine()
    with contextlib.suppress(OSError):  # sysctl exists on macOS only
        hw = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            or hw
        )
    np.savez(
        out,
        results=json.dumps(results),
        hardware=hw,
        python=platform.python_version(),
    )
    print(f"wrote {out} ({len(results)} rows)")


if __name__ == "__main__":
    main()
