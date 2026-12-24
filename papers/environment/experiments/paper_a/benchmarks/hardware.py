"""The hardware and software stack of the machine a benchmark ran on.

:func:`collect_hardware_info` is called by the performance-benchmark step,
which stores the result under the ``hardware`` key of
``benchmark_cache.json`` so that every timing in the paper can be traced to
the machine that produced it. It is not a step of its own; run on its own
it prints the record:

    python -m experiments.paper_a.benchmarks.hardware
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return None


def collect_hardware_info() -> dict:
    """Record the benchmark machine's hardware/software stack."""
    import gymnasium
    import numpy
    import scipy

    info: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "gymnasium": gymnasium.__version__,
    }
    try:
        import stable_baselines3
        import torch

        info["stable_baselines3"] = stable_baselines3.__version__
        info["torch"] = torch.__version__
    except ImportError:
        pass
    if platform.system() == "Darwin":
        info["cpu"] = _sysctl("machdep.cpu.brand_string")
        cores_total = _sysctl("hw.ncpu")
        cores_perf = _sysctl("hw.perflevel0.physicalcpu")
        cores_eff = _sysctl("hw.perflevel1.physicalcpu")
        info["cores_total"] = int(cores_total) if cores_total else None
        if cores_perf and cores_eff:
            info["cores"] = f"{cores_perf}P+{cores_eff}E"
        mem = _sysctl("hw.memsize")
        info["memory_gb"] = round(int(mem) / 2**30) if mem else None
        info["os"] = f"macOS {platform.mac_ver()[0]}"
    return info


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a.benchmarks.hardware",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    print(json.dumps(collect_hardware_info(), indent=2))


if __name__ == "__main__":
    main()
