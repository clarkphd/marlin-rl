#!/usr/bin/env python3
"""Turn the US Navy's sediment database (BST v2.0) into the files that MARLIN reads.

    python papers/reproduce.py sediment ~/Downloads/BST.zip

papers/DATA.md says where the database comes from. ``hfevav2.h5``, the file inside the
download, is accepted too. Two files are written into ``papers/data/sediment/``:

``stitched_data.npy``   the map that the simulator of the papers reads
``bst2_5min.npz``       the 5 arc-minute layer, from which the world map of sediments is drawn
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

NO_DATA, LAND = 888, 999
LAYER = "5.00000/G/UNCLASSIFIED"  # tiles of one degree, 13 by 13 values


def unpack(installer: Path, folder: Path) -> Path:
    """Take ``hfevav2.h5`` out of a zip file or the Windows installer, which is not run."""
    if installer.suffix.lower() == ".zip":
        with zipfile.ZipFile(installer) as archive:
            for name in archive.namelist():
                if "hfeva" in name.lower() and name.lower().endswith(".h5"):
                    return Path(archive.extract(name, folder))
            packed = [n for n in archive.namelist() if n.lower().endswith(".msi")]
            if not packed:
                raise SystemExit(f"{installer} holds no hfevav2.h5: {archive.namelist()[:10]}")
            installer = Path(archive.extract(packed[0], folder))
    for command in (
        ["msiextract", "-C", str(folder), str(installer)],
        ["7z", "x", "-y", f"-o{folder}", str(installer)],
        ["7zz", "x", "-y", f"-o{folder}", str(installer)],
    ):
        if not shutil.which(command[0]):
            continue
        subprocess.run(command, check=False, stdout=subprocess.DEVNULL)
        # 7-Zip leaves the files in a cabinet, or gives them names without the ending.
        for cabinet in [f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() == ".cab"]:
            if command[0].startswith("7z"):
                subprocess.run([*command[:3], f"-o{folder}", str(cabinet)], check=False)
        for file in sorted(folder.rglob("*")):
            if file.is_file() and "hfeva" in file.name.lower():
                return file
    raise SystemExit(
        "Could not unpack the installer. Install msitools (macOS: `brew install msitools`, "
        "Linux: `sudo apt install msitools`) and try again, or on Windows run "
        "`msiexec /a BST_2.0.msi TARGETDIR=C:\\bst` and give this command the hfevav2.h5 inside it."
    )


def read(database: Path) -> dict[tuple[int, int], np.ndarray]:
    """The tiles of the layer by the latitude and longitude of their south-west corner."""
    import h5py

    with h5py.File(database, "r") as file:
        layer = file[LAYER]
        return {
            tuple(int(v) for v in name.split("_")): layer[name][()].astype(np.int16)
            for name in layer
        }


def world(tiles: dict) -> np.ndarray:
    """The whole layer: row 0 at 90 S, column 0 at 180 W, 12 cells a degree."""
    grid = np.full((2161, 4321), NO_DATA, np.int16)
    for south, west in sorted(tiles):
        row, column = (south + 90) * 12, (west + 180) * 12
        grid[row : row + 13, column : column + 13] = tiles[south, west][:, : 4321 - column]
    return grid


def paper_map(tiles: dict) -> np.ndarray:
    """The map of the papers: whole tiles side by side, 13 rows and columns to a degree."""
    grid = np.full((161 * 13, 341 * 13), LAND, np.int32)
    for (south, west), tile in tiles.items():
        if -80 <= south <= 80 and -170 <= west <= 170:
            row, column = (south + 80) * 13, (west + 170) * 13
            grid[row : row + 13, column : column + 13] = tile
    return grid[::-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "file", type=Path, help="BST.zip or BST_2.0.msi, or the hfevav2.h5 inside it"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.file.expanduser()
    if not source.exists():
        print(f"{source} is not there. papers/DATA.md says where to get it.")
        return 1
    with tempfile.TemporaryDirectory() as folder:
        if source.suffix.lower() in (".msi", ".zip"):
            source = unpack(source, Path(folder))
        tiles = read(source)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "stitched_data.npy", paper_map(tiles))
    np.savez_compressed(args.out / "bst2_5min.npz", grid=world(tiles))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
