#!/usr/bin/env python
"""Pack the Paper C data archive from a staged copy laid out as MARLIN3/ (how the published parts were made).

  python pack_data.py STAGE OUTDIR

STAGE holds experiments/paper_c/{output,cache,data/hex_record,data/ch6_build}, experiments/paper_b/cache and
experiments/paper_a/output/transfer_sites. Writes OUTDIR/paperc_<part>.tar.gz, a MANIFEST_<part>.sha256 inside each
part (one line per file) and SHA256SUMS beside this script. fetch_data.py reverses it.
"""
from __future__ import annotations

import hashlib
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = {
    "output": ["experiments/paper_c/output"],
    "cache": ["experiments/paper_c/cache", "experiments/paper_b/cache"],
    "record": ["experiments/paper_c/data/hex_record"],
    "ch6build": ["experiments/paper_c/data/ch6_build", "experiments/paper_c/data/forecast_check",
                 "experiments/paper_a/output/transfer_sites"],
}
SKIP = (".DS_Store",)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def files(stage: Path, roots: list[str]) -> list[Path]:
    out = []
    for r in roots:
        for p in sorted((stage / r).rglob("*")):
            if p.is_file() and not p.is_symlink() and p.name not in SKIP and not p.name.startswith("._") \
                    and not (r == "experiments/paper_c/cache" and p.name.endswith("_site_report.json")):  # in git
                out.append(p)
    return out


def main() -> int:
    stage, outdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    sums = []
    for part, roots in PARTS.items():
        fs = files(stage, roots)
        man = stage / f"MANIFEST_{part}.sha256"
        man.write_text("".join(f"{sha256(p)}  {p.relative_to(stage)}\n" for p in fs))
        tar = outdir / f"paperc_{part}.tar.gz"
        with tarfile.open(tar, "w:gz", compresslevel=6) as t:
            t.add(man, arcname=man.name)
            for p in fs:
                t.add(p, arcname=str(p.relative_to(stage)), recursive=False)
        sums.append(f"{sha256(tar)}  {tar.name}")
        print(f"{tar.name}: {len(fs)} files, {tar.stat().st_size / 1e9:.2f} GB", flush=True)
    (HERE / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"wrote {HERE / 'SHA256SUMS'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
