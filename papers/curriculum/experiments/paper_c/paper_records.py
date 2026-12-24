#!/usr/bin/env python3
"""One loader for the benchmark records used in the paper revision of 20 Nov 2026.

Trained policies: the record of the FINAL policy (benchmark_cur5_mismatch/<label>__nominal.json, written by
benchmark_cur5_mismatch.py with the benchmark estimate, 900 episodes) is used where it is complete; otherwise the
earlier record of an interim checkpoint (benchmark_cur5/<label>__ch6.json) is returned and flagged interim.
Reference methods: benchmark_cur5/<method>__ch6.json. All records share episodes and seeds (site, episode).

  policies()                 -> list of dicts: arm, seed, label, path, final (bool), n
  load(path)                 -> {(site, episode): record}
  method(name)               -> {(site, episode): record}
  SITES, GROUPS, LIMIT, direct_transit()  -> steps of the direct transit (the 'oracle' record) per (site, episode)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE / "output" / "benchmark_cur5"
MM = HERE / "output" / "benchmark_cur5_mismatch"
CROSS = HERE / "output" / "benchmark_cur5_cross"
SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
SITE_NAMES = {"atl3": "ATL3", "ne_pacific": "NE Pacific", "indian_ocean": "Indian Ocean", "grand_banks": "Grand Banks",
              "celtic_sea": "Celtic Sea", "nw_australia": "North-west Australia", "north_sea": "North Sea",
              "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}
# four site groups by what the sonar gives at 15 Hz (share of steps with a detection); named by their sites in the paper
GROUPS = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "grand_banks": ["grand_banks"],
          "gravel": ["celtic_sea", "nw_australia"], "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}
LIMIT = 865
METHODS = ["oracle", "lawnmower", "spiral", "expanding_square", "contact_investigation", "lawnmower_gradient", "gradient",
           "crw", "random_search", "random"]
ARMS = {"s2": ("S2", "final"), "s3": ("S3", "final"), "s4a": ("S4a", "final"), "s4b": ("S4b", "cap200"),
        "s2d": ("S2d", "final"), "s3d": ("S3d", "final")}   # S2d: final policies benchmarked on 22 Nov 2026; S3d on 23 Nov 2026 (all five at the budget); preferred when complete


def load(path) -> dict:
    return {(r["site"], r["episode"]): r for r in json.loads(Path(path).read_text())["episodes"]}


def method(name: str) -> dict:
    return load(BENCH / f"{name}__ch6.json")


def direct_transit() -> dict:
    return {k: r["steps"] for k, r in method("oracle").items()}


def policies() -> list[dict]:
    out = []
    for arm, (stage, suffix) in ARMS.items():
        for seed in range(42, 47):
            final = MM / f"cur5_{arm}_seed{seed}_{suffix}__nominal.json" if suffix else None
            interim = BENCH / f"cur5_{arm}_seed{seed}__ch6.json"
            for path, is_final in ((final, True), (interim, False)):
                if path is None or not path.exists():
                    continue
                n = len(json.loads(path.read_text())["episodes"])
                if n >= 900:
                    out.append({"arm": arm, "stage": stage, "seed": seed, "label": path.name.split("__")[0], "path": str(path),
                                "final": is_final, "n": n})
                    break
    return out


if __name__ == "__main__":
    for p in policies():
        print(p["stage"], p["seed"], "final" if p["final"] else "interim", p["label"])
