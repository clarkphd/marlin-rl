#!/usr/bin/env python
"""Compare the rebuilt macro files and generated tables (build/paper/) with those of the submitted paper (reference/paper/).

For every file the paper loads (reference/paper/USED_BY_PAPER.txt):
  numbers_*.tex          every macro is compared by name and value. A macro printed in the text of the paper
                         (reference/paper/MACROS_USED.txt, 741 macros) must match; the macro files also define many
                         macros the text never prints, and a difference in those is reported but does not fail
  figures/generated/*.tex  the text is compared line by line, with comment lines left out; a subfigure width that
                         differs by less than 0.01 in is a layout difference (font rendering), not a failure
and for every figures/generated/*_numbers.json written by the rebuild, the numbers are compared (paths and times left
out). Numbers are equal when their printed values are; a JSON number may differ by a relative 1e-9 (float printing).

  python verify.py              summary, and the first differences of each file
  python verify.py --all        every difference
  python verify.py --build DIR  compare another build folder

Exit status 0 when every file the paper loads was rebuilt and matches.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

DEF = re.compile(r"\\(?:re)?newcommand\*?\s*\{?\\([A-Za-z@]+)\}?\s*(?:\[\d\])?\s*\{|\\def\\([A-Za-z@]+)\s*\{")
SKIP_KEYS = re.compile(r"(^|_)(time|date|generated|written|created|path|file|files|source|sources|dir|cwd|host|python|"
                       r"argv|command|mtime|run_at|when)s?$", re.I)


def macros(text: str) -> dict[str, str]:
    """name -> value of every \\newcommand / \\def, with nested braces; comments removed first."""
    text = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in text.split("\n"))
    out = {}
    for m in DEF.finditer(text):
        nm = m.group(1) or m.group(2)
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0) if text[i - 1] != "\\" else 0
            i += 1
        out[nm] = " ".join(text[m.end():i - 1].split())
    return out


USED = set((paths.REFERENCE / "MACROS_USED.txt").read_text().split())
IGNORE = {"pcvGenerated"}                                        # time of writing
WIDTH = re.compile(r"\\begin\{subfigure\}\[\w\]\{([0-9.]+)in\}")


def same_layout(x: str, y: str) -> bool:
    """Equal but for subfigure widths within 0.01 in."""
    wx, wy = WIDTH.findall(x), WIDTH.findall(y)
    return (bool(wx) and len(wx) == len(wy) and WIDTH.sub("W", x) == WIDTH.sub("W", y)
            and all(abs(float(a) - float(b)) < 0.01 for a, b in zip(wx, wy)))


def tex_lines(text: str) -> list[str]:
    return [ln.rstrip() for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("%")]


def json_diff(a, b, where: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if SKIP_KEYS.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{where}/{k}: {'only in reference' if k in a else 'only in rebuild'}")
            else:
                json_diff(a[k], b[k], f"{where}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{where}: {len(a)} items in the reference, {len(b)} rebuilt")
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{where}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(abs(a), abs(b))):
            out.append(f"{where}: {a!r} -> {b!r}")
    elif isinstance(a, str) and isinstance(b, str) and ("/" in a or "\\" in a):
        return                                                   # a path of the machine that wrote it
    elif a != b:
        out.append(f"{where}: {a!r} -> {b!r}")


def compare(rel: str, ref: Path, new: Path) -> tuple[str, list[str], list[str]]:
    """status, differences that fail, differences reported only."""
    if not new.exists():
        return "MISSING", ["not rebuilt"], []
    if rel.endswith(".json"):
        d: list[str] = []
        json_diff(json.loads(ref.read_text()), json.loads(new.read_text()), "", d)
        return ("ok" if not d else "DIFF"), d, []
    a, b = ref.read_text(), new.read_text()
    if Path(rel).name.startswith("numbers_"):
        ma, mb = macros(a), macros(b)
        d = [f"\\{k}: {'only in reference' if k not in mb else 'only in rebuild'}" for k in sorted(set(ma) ^ set(mb))]
        d += [f"\\{k}: {ma[k]!r} -> {mb[k]!r}" for k in sorted(set(ma) & set(mb)) if ma[k] != mb[k]]
        names = [x.split(":")[0][1:] for x in d]
        fail = [x for x, n in zip(d, names) if n in USED and n not in IGNORE]
        info = [x for x, n in zip(d, names) if n not in USED and n not in IGNORE]
        return ("ok" if not fail else "DIFF") if not info or fail else "ok*", fail, info
    la, lb = tex_lines(a), tex_lines(b)
    if la == lb:
        return "ok", [], []
    pairs = [(i, x, y) for i, (x, y) in enumerate(zip(la, lb)) if x != y]
    fail = [f"line {i + 1}: {x!r} -> {y!r}" for i, x, y in pairs if not same_layout(x, y)]
    info = [f"line {i + 1}: {x!r} -> {y!r}" for i, x, y in pairs if same_layout(x, y)]
    if len(la) != len(lb):
        fail.append(f"{len(la)} lines in the reference, {len(lb)} rebuilt")
    return ("DIFF" if fail else "ok*"), fail, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path, default=paths.PAPER)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    ref = paths.REFERENCE
    files = (ref / "USED_BY_PAPER.txt").read_text().split()
    extra = sorted(str(p.relative_to(a.build)) for p in (a.build / "figures" / "generated").glob("*_numbers.json")
                   if (ref / p.relative_to(a.build)).exists())
    bad, noted = 0, 0
    print(f"reference {ref}\nrebuild   {a.build}\n")
    print("ok   identical    ok*  every printed number identical; differences only in macros the text does not print,")
    print("                       or in subfigure widths below 0.01 in (shown with --all)\n")
    for rel in files + extra:
        status, fail, info = compare(rel, ref / rel, a.build / rel)
        must = rel in files
        bad += status in ("DIFF", "MISSING") and must
        noted += status == "ok*"
        tag = status if must else f"{status} (not loaded by the paper)"
        print(f"{tag:10s} {rel}" + (f"  ({len(fail)} differences)" if fail else "") + (f"  ({len(info)} noted)" if info else ""))
        for line in (fail if a.all else fail[:5]):
            print(f"             {line}")
        if fail and not a.all and len(fail) > 5:
            print(f"             ... {len(fail) - 5} more (--all)")
        if a.all:
            for line in info:
                print(f"             (noted) {line}")
    n = len(files)
    print(f"\n{n - bad} of {n} files the paper loads give every number the paper prints"
          f" ({noted} of them with differences only in unprinted macros or layout).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
