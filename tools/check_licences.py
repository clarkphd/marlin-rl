"""Fail if an installed dependency has a licence that an MIT project cannot ship with.

Run in the project's environment: ``python tools/check_licences.py``.
Permissive licences and weak copyleft used as a library (LGPL, MPL) pass;
strong copyleft (GPL, AGPL) and packages with no stated licence fail.
"""

from __future__ import annotations

import json
import subprocess
import sys

ALLOWED = (
    "mit",
    "bsd",
    "apache",
    "isc",
    "python software foundation",
    "psf",
    "mpl",
    "mozilla",
    "lgpl",
    "lesser general public",
    "unlicense",
    "zlib",
    "cc0",
    "public domain",
    "hpnd",
    "0bsd",
    "cnri",
    "zpl",
    "zope",
)
FORBIDDEN = ("agpl", "affero", "gpl", "general public", "sspl", "commons clause", "proprietary")
#: Packages whose metadata is unclear but whose licence has been read by hand.
REVIEWED = {
    "pyram": "BSD-3-Clause (LICENSE in the repository)",
    "marlin-open": "MIT (this project)",
}


def verdict(licence: str) -> bool:
    text = licence.lower()
    weak = "lgpl" in text or "lesser" in text
    if any(word in text for word in FORBIDDEN) and not weak:
        return False
    return any(word in text for word in ALLOWED)


def main() -> int:
    listing = subprocess.run(
        [sys.executable, "-m", "piplicenses", "--format=json", "--from=mixed"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    bad = []
    for package in json.loads(listing):
        name, licence = package["Name"], package["License"]
        if name.lower() in REVIEWED or verdict(licence):
            continue
        bad.append(f"  {name} {package['Version']}: {licence}")
    if bad:
        print("Dependencies with a licence that is not allowed:\n" + "\n".join(bad))
        return 1
    print("All dependency licences are allowed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
