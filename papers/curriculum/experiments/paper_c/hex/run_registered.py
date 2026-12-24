"""Run experiments/paper_b/run_experiments.py with extra experiments registered from cur5_extra_experiments.json .

Run from anywhere: python run_registered.py -e cur5_s2 --seed 42. Stages that start from an earlier policy read it from
the same --results-root, so train cur5_s0s1 first, then cur5_s2, cur5_s3 and cur5_s4a or cur5_s4b.

The body runs only under __main__: SubprocVecEnv starts its workers with forkserver, which re-imports this module in
every worker as __mp_main__, and an unguarded body would start a copy of the experiment in each worker.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "paper_b"))

if __name__ == "__main__":
    import run_experiments as R  # noqa: E402
    R.EXPERIMENTS.update(json.loads((Path(__file__).resolve().parent / "cur5_extra_experiments.json").read_text()))
    sys.argv = [str(REPO / "experiments" / "paper_b" / "run_experiments.py")] + sys.argv[1:]
    R.main()
