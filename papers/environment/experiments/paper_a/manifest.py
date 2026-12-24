"""SHA-256 digests of the stored training runs behind the paper's results.

``MANIFEST.sha256`` lists every file of the two stored runs (the ten-seed
Range-independent run and the one-seed Range-dependent run) except the
per-evaluation episode records in ``eval_episodes/``: final and best policies,
checkpoints, evaluation and rollout histories, and the archived environment
configuration. The lines are in ``shasum`` format, relative to the results
directory, so the same check can be made without Python::

    cd experiments/paper_a/results && shasum -a 256 -c ../MANIFEST.sha256

    python -m experiments.paper_a manifest            # check the runs under the results directory
    python -m experiments.paper_a manifest --write    # rewrite the manifest from them
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from . import paths
from .runs import EXPERIMENT, EXPERIMENT_RD

MANIFEST = paths.PACKAGE / "MANIFEST.sha256"
EXPERIMENTS = (EXPERIMENT, EXPERIMENT_RD)
_SKIPPED_DIRECTORY = "eval_episodes"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_files(root: Path) -> list[Path]:
    """The files of the stored runs under ``root``, relative to it, sorted."""
    files = []
    for experiment in EXPERIMENTS:
        for p in (root / experiment).rglob("*"):
            rel = p.relative_to(root)
            hidden = any(part.startswith(".") for part in rel.parts)
            if p.is_file() and not hidden and _SKIPPED_DIRECTORY not in rel.parts:
                files.append(rel)
    return sorted(files)


def read() -> dict[str, str]:
    """``{relative path: digest}`` from the manifest."""
    entries = {}
    for line in MANIFEST.read_text().splitlines():
        digest, _, name = line.partition("  ")
        entries[name] = digest
    return entries


def write(root: Path) -> int:
    files = run_files(root)
    if not files:
        raise FileNotFoundError(f"no stored runs under {root}")
    MANIFEST.write_text("".join(f"{sha256(root / rel)}  {rel.as_posix()}\n" for rel in files))
    return len(files)


def check(root: Path) -> tuple[list[str], list[str]]:
    """Listed files that are ``(missing, altered)`` under ``root``."""
    missing, altered = [], []
    for name, digest in read().items():
        path = root / name
        if not path.exists():
            missing.append(name)
        elif sha256(path) != digest:
            altered.append(name)
    return missing, altered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a manifest", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite the manifest from the runs in the results directory",
    )
    args = parser.parse_args(argv)
    root = paths.RESULTS_ROOT
    if args.write:
        print(f"{write(root)} files listed in {MANIFEST}")
        return 0
    missing, altered = check(root)
    n = len(read())
    for name in altered:
        print(f"ALTERED  {name}")
    for name in missing:
        print(f"MISSING  {name}")
    print(
        f"{n - len(missing) - len(altered)} of {n} files match under {root} "
        f"({len(missing)} missing, {len(altered)} altered)"
    )
    return 1 if missing or altered else 0


if __name__ == "__main__":
    raise SystemExit(main())
