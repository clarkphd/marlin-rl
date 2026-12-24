"""The training runs of the paper and how their stored records are read.

A run lives at ``<results>/<experiment>/seed_<n>/<stage>/`` (``paths.RESULTS_ROOT``)
and holds the final policy ``model.zip``, ``checkpoints/ckpt_<steps>_steps.zip``,
the evaluation history ``eval_history.csv``, and ``env_config.effective.json``,
the environment the policy was trained in. Evaluations and figures rebuild the
environment from that record, never from a configuration file, so a policy is
always scored in the environment it was trained in.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import paths
from .numerics import converged

# The Range-independent example: ten seeds (42-51), 2e8 steps each.
EXPERIMENT = "atl3_cached_direct"
RESULTS = paths.RESULTS_ROOT / EXPERIMENT
STAGE = f"stage_0_{EXPERIMENT}"

# The Range-dependent run over the GEBCO seabed: one seed, 1e8 steps.
EXPERIMENT_RD = "atl3_perstep_gebco"
RESULTS_RD = paths.RESULTS_ROOT / EXPERIMENT_RD
STAGE_RD = f"stage_0_{EXPERIMENT_RD}"

MAX_STEPS = 900  # rollout cap, above the 864 steps the battery allows
FIGURE_EPISODE_SEED = 60  # the episode drawn in the figures: 39.6 km from start to source,
# reached by all ten final policies

# Inputs the stored configurations name by their path at training time, by file name.
_RELOCATED = {
    "atl3_train_tb.npz": paths.PROFILE_POOL,
    "gebco_atl3_subset.nc": paths.GEBCO_ATL3,
}


def relocate_inputs(node):
    """Point the input-file paths inside a configuration at where those files live in this checkout."""
    if isinstance(node, dict):
        return {k: relocate_inputs(v) for k, v in node.items()}
    if isinstance(node, list):
        return [relocate_inputs(v) for v in node]
    if isinstance(node, str) and Path(node).name in _RELOCATED:
        return str(_RELOCATED[Path(node).name])
    return node


def seed_dirs(results: Path = RESULTS) -> list[Path]:
    """Every ``seed_<n>`` directory of a run, or an error that says where they should be."""
    dirs = sorted(results.glob("seed_*"))
    if not dirs:
        raise FileNotFoundError(
            f"no seed_* directories under {results}. Train the run "
            f"(python -m experiments.paper_a train {results.name}) or point "
            "MARLIN_PAPER_A_RESULTS at the directory that holds it."
        )
    return dirs


def completed_seed_dirs(results: Path = RESULTS, stage: str = STAGE) -> list[Path]:
    """The seeds whose ``stage_state.json`` reports the stage completed."""
    dirs = []
    for d in seed_dirs(results):
        state = d / stage / "stage_state.json"
        if state.exists() and json.loads(state.read_text()).get("completed"):
            dirs.append(d)
    return dirs


def checkpoint_steps(seed_dir: Path, stage: str = STAGE) -> list[int]:
    """Step counts of the stored checkpoints, ascending."""
    ckpts = (seed_dir / stage / "checkpoints").glob("ckpt_*_steps.zip")
    return sorted(int(f.name.split("_")[1]) for f in ckpts)


def snapshot_path(seed_dir: Path, step: int, stage: str = STAGE) -> Path:
    """The checkpoint at ``step``, or the final policy (``model.zip``) for the last step.

    ``model.zip`` is the policy every evaluation in the paper uses; it is one
    PPO update after the checkpoint written when the step count crossed the budget.
    """
    ckpts = checkpoint_steps(seed_dir, stage)
    if ckpts and step == max(ckpts) and (seed_dir / stage / "model.zip").exists():
        return seed_dir / stage / "model.zip"
    return seed_dir / stage / "checkpoints" / f"ckpt_{step}_steps.zip"


def load_curve(seed_dir: Path, stage: str = STAGE) -> tuple[np.ndarray, np.ndarray]:
    """Evaluation success against training step, from ``eval_history.csv``."""
    with open(seed_dir / stage / "eval_history.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["global_step"]]
    steps = np.array([int(r["global_step"]) for r in rows], dtype=float)
    succ = np.array([float(r["success_rate"]) for r in rows])
    # Keep the first evaluation at each step (the runner logs the final
    # evaluation a second time at the last step).
    _, keep = np.unique(steps, return_index=True)
    return steps[keep], succ[keep]


def stored_env_config(seed_dir: Path, stage: str = STAGE) -> dict:
    """The environment configuration the seed was trained in, as a plain dict.

    Input files are relocated to this checkout; nothing else is changed (in
    particular the solver's depth step is the training one, see
    :func:`experiments.paper_a.numerics.converged`).
    """
    eff = json.loads((seed_dir / stage / "env_config.effective.json").read_text())
    return relocate_inputs(eff["env_config"])


def range_dependent_cfg(cfg: dict) -> dict:
    """The Range-dependent setting of a scenario: one PE solution per step
    along the true bearing over the real GEBCO seabed (a flat seabed is
    rejected by the configuration schema for real-data oceans)."""
    cfg = json.loads(json.dumps(cfg))
    cfg["propagation"]["mode"] = "full"
    cfg["ocean"]["bathymetry"] = {"type": "gebco"}
    cfg["ocean"]["gebco_path"] = str(
        paths.require(paths.GEBCO_ATL3, "Run: python -m experiments.paper_a run fetch-gebco-atl3")
    )
    return cfg


def evaluation_cfg(seed_dir: Path, stage: str = STAGE, range_dependent: bool = False):
    """The seed's environment at the converged depth step of the evaluations,
    optionally moved to the Range-dependent setting, as a validated config."""
    from marlin.config.loader import load_config

    cfg = converged(stored_env_config(seed_dir, stage))
    if range_dependent:
        cfg = range_dependent_cfg(cfg)
    return load_config(cfg)
