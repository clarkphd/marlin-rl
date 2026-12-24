#!/usr/bin/env python
"""Download the Paper C data archive, check it and unpack it into this release.

The archive is four .tar.gz parts. Each holds paths relative to MARLIN3/, so it unpacks into place:

  paperc_output.tar.gz    experiments/paper_c/output/      benchmark records, policy weights, analysis JSON
  paperc_cache.tar.gz     experiments/paper_c/cache/       sound speed sets and fields as installed for training
                          experiments/paper_b/cache/       the ATL3 profile pools
  paperc_record.tar.gz    experiments/paper_c/data/hex_record/   the training record, frozen 22 Nov 2026
  paperc_ch6build.tar.gz  experiments/paper_c/data/ch6_build/    the profile-set builder's record
                          experiments/paper_c/data/forecast_check/cmems_anfc/   daily operational forecasts (collector)
                          experiments/paper_a/output/transfer_sites/transfer_sites.json

SHA256SUMS (beside this script) holds the checksum of each part; MANIFEST.sha256 inside each part holds the checksum
of every file in it, and is checked after unpacking.

  python fetch_data.py                     download from the archive record (BASE_URL) and unpack
  python fetch_data.py --from DIR          unpack parts already downloaded into DIR
  python fetch_data.py --parts output cache    only some parts
  python fetch_data.py --check             check unpacked files against the manifests, download nothing
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARLIN3 = HERE.parents[1]
sys.path.insert(0, str(MARLIN3.parent / "tools"))

from download import download  # noqa: E402

# The archive record. Before it is published, use --from with the parts.
BASE_URL = "https://zenodo.org/records/25519102/files"
PARTS = ["output", "cache", "record", "ch6build"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def expected() -> dict[str, str]:
    sums = {}
    for line in (HERE / "SHA256SUMS").read_text().split("\n"):
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip().lstrip("*")] = digest
    return sums


def check_manifest(part: str) -> int:
    man = MARLIN3 / f"MANIFEST_{part}.sha256"
    if not man.exists():
        print(f"  {part}: no manifest (not unpacked?)")
        return 1
    bad = 0
    lines = [ln for ln in man.read_text().split("\n") if ln.strip()]
    for line in lines:
        digest, rel = line.split(maxsplit=1)
        p = MARLIN3 / rel.strip()
        if not p.exists():
            print(f"  missing  {rel}")
            bad += 1
        elif sha256(p) != digest:
            print(f"  changed  {rel}")
            bad += 1
    print(f"  {part}: {len(lines) - bad} of {len(lines)} files as archived")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="src", type=Path, help="folder holding the downloaded parts")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    ap.add_argument("--check", action="store_true", help="only check the unpacked files")
    ap.add_argument("--url", default=BASE_URL, help="base URL of the archive record")
    a = ap.parse_args()

    if a.check:
        return 1 if sum(check_manifest(p) for p in a.parts) else 0

    sums = expected()
    dl = a.src or (HERE / "build" / "download")
    dl.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        name = f"paperc_{part}.tar.gz"
        f = dl / name
        if not f.exists():
            if a.src:
                print(f"{f} not found")
                return 1
            print(f"downloading {name}")
            if not download(f"{a.url}/{name}", f):
                return 1
        print(f"checking {name}")
        if sha256(f) != sums[name]:
            print(f"  checksum of {name} does not match SHA256SUMS: download it again")
            return 1
        print(f"unpacking {name} into {MARLIN3}")
        with tarfile.open(f, "r:gz") as t:
            if hasattr(tarfile, "data_filter"):          # Python >= 3.12 and patched 3.10/3.11: refuse unsafe paths
                t.extractall(MARLIN3, filter="data")
            else:
                for m in t.getmembers():
                    if m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk():
                        raise SystemExit(f"unsafe path in {name}: {m.name}")
                t.extractall(MARLIN3)
        if check_manifest(part):
            return 1
    print("done. Next: python rebuild.py, then python verify.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
