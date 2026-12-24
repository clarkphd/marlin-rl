#!/usr/bin/env python
"""End-to-end smoke test of the cur5 arms' chaining (5 Nov 2026): tiny budgets, a zero threshold so every stage
promotes, one or two evaluation episodes; runs every arm in dependency order for one seed under results root
cur5smoke and checks the hand-overs (reuse with the threshold checkpoint, stage skipping, the chapter-6 stages).
Writes cur5smoke_*.json next to the cur5 configs (deleted at the end unless --keep). Not a training run.

Usage (from the repo root): PYTHONPATH=src python experiments/paper_b/configs/smoke_cur5.py
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_B = HERE.parent
ORDER = ["s0s1", "s1d", "s2", "s2d", "s3", "s3f2d", "s3d", "s4a", "s4b"]


def shrink(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for st in cfg["curriculum"]["stages"]:
        rd = st["env_overrides"].get("propagation", {}).get("mode") == "full" and "ninesite_rd" in st["name"]
        st["timesteps"] = 2_048 if rd else 16_384
        st["min_timesteps"] = 1
        st["eval_freq"] = 1_024 if rd else 8_192
        st["n_eval_episodes"] = 1 if rd else 2
        st["success_threshold"] = 0.0
        st["gate_set_b_offset"] = 500
        if st.get("plateau_patience"):
            st["plateau_patience"], st["plateau_min_evals"], st["plateau_window"] = 1, 2, 1
    cfg["n_envs"] = 4
    cfg["total_timesteps"] = sum(s["timesteps"] for s in cfg["curriculum"]["stages"])
    cfg["checkpoint"]["save_freq"] = 1_000_000_000
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(PAPER_B))
    import run_experiments as R

    reg = json.loads((HERE / "cur5_registry.json").read_text())
    smoke = {}
    for arm in ORDER:
        src = f"cur5_{arm}"
        cfg = shrink(json.loads((HERE / f"{src}.json").read_text()))
        (HERE / f"cur5smoke_{arm}.json").write_text(json.dumps(cfg, indent=1))
        e = copy.deepcopy(reg[src])
        e["config"] = f"cur5smoke_{arm}.json"
        if "reuse" in e:
            e["reuse"]["from"] = e["reuse"]["from"].replace("cur5_", "cur5smoke_")
        smoke[f"cur5smoke_{arm}"] = e
    R.EXPERIMENTS.update(smoke)
    root = PAPER_B / "results" / "cur5smoke"
    shutil.rmtree(root, ignore_errors=True)
    ok = True
    for arm in (args.only or ORDER):
        name = f"cur5smoke_{arm}"
        print(f"=== {name}", flush=True)
        try:
            R.run_single(name, 42, results_root="cur5smoke", disable_wandb=True)
        except Exception as e:  # noqa: BLE001
            ok = False
            import traceback; traceback.print_exc(); print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
            continue
        sd = root / name / "seed_42"
        for d in sorted(sd.glob("stage_*")):
            st = json.loads((d / "stage_state.json").read_text()) if (d / "stage_state.json").exists() else {}
            reused = json.loads((d / "reused_from.json").read_text())["source"] if (d / "reused_from.json").exists() else ""
            print(f"  {d.name}: model {'yes' if (d / 'model.zip').exists() else 'NO'}, gate_model {'yes' if (d / 'gate_model.zip').exists() else 'no'}, "
                  f"completed {st.get('completed')}, promoted {st.get('promoted')}, steps {st.get('timesteps_used')}"
                  + (f", reused from {Path(reused).relative_to(root)}" if reused else ""), flush=True)
    if not args.keep:
        for arm in ORDER:
            (HERE / f"cur5smoke_{arm}.json").unlink(missing_ok=True)
    print("SMOKE", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
