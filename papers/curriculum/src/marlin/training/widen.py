"""Widen a trained PPO policy to a larger flat observation (Paper C revised programme, 3 Nov 2026).

The optional path of the revised programme: start Stage 1 from a MARLIN direct policy
(results/v32/atl3_cached_direct/seed_NN, 51 inputs) instead of retraining it, by building a
policy for the 143-value observation (env_config_prog_v2.json) whose first layers read the 51
MARLIN inputs exactly as before and give zero weight to the 92 new ones (the 16-value seabed
section, the 72-value profile encoding and the 4 date-time values). Every other weight and bias
is copied, so the widened policy's action distribution and value estimate on any 143-value
observation equal the original's on the 51 values that observation contains, whatever the new
slots hold; training then grows the new columns from zero (the hand-over of
``zero_untrained_env_inputs``, applied at the input width).

The column map comes from the observation layouts (``FlatObservation.layout``): each component of
the source layout must exist in the target with the same width (e.g. the same ``history_steps``),
and its columns move to the target component's position. The Adam moments of the first layers are
widened the same way (zeros in the new columns); every other optimiser state, the step counter and
the hyperparameters are kept. Recurrent and image policies are not supported.

Command line (writes a new file; never edits the source checkpoint)::

    python -m marlin.training.widen --src results/v32/atl3_cached_direct/seed_45/.../model.zip \\
        --source-env experiments/paper_b/env_config_atl3.json \\
        --target-env experiments/paper_b/env_config_prog_v2.json --out widened_seed45.zip
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def column_map(source_obs_config, target_obs_config) -> tuple[np.ndarray, int, int]:
    """Target column of every source input, and the two widths.

    Returns ``(cols, n_source, n_target)`` with ``cols[j]`` the target index of source input ``j``.
    Raises ``ValueError`` when a source component is missing from the target or changes width.
    """
    from marlin.observation.vector_obs import FlatObservation

    src = FlatObservation(source_obs_config)
    tgt = FlatObservation(target_obs_config)
    src_layout = src.layout()
    tgt_layout = {name: (a, b) for name, a, b in tgt.layout()}
    n_source = int(src.build_space().shape[0])
    n_target = int(tgt.build_space().shape[0])
    cols = np.full(n_source, -1, dtype=np.int64)
    for name, a, b in src_layout:
        if name not in tgt_layout:
            raise ValueError(f"source component {name!r} is not in the target observation")
        c, d = tgt_layout[name]
        if d - c != b - a:
            raise ValueError(f"component {name!r} has {b - a} slots in the source and {d - c} in the target")
        cols[a:b] = np.arange(c, d)
    if np.any(cols < 0) or len(set(cols.tolist())) != n_source:
        raise ValueError("the source layout does not cover its observation exactly")
    return cols, n_source, n_target


def _first_layer_names(policy, width: int) -> list[str]:
    """Names of the first ``Linear`` layers of a policy's MLPs (the input width, first module of a Sequential)."""
    import torch

    names = [
        name for name, module in policy.named_modules()
        if isinstance(module, torch.nn.Linear) and name.endswith(".0") and module.in_features == width
    ]
    others = [
        name for name, module in policy.named_modules()
        if isinstance(module, torch.nn.Linear) and module.in_features == width and name not in names
    ]
    if not names:
        raise ValueError(f"no first layer of input width {width} in {type(policy).__name__}")
    if others:
        raise ValueError(f"layers of input width {width} that are not first layers: {others}")
    return names


def widen_model(model, target_space, cols: np.ndarray) -> dict[str, Any]:
    """Replace ``model``'s policy in place by one for ``target_space`` with the first layers widened.

    ``cols[j]`` is the target column of source input ``j``; target columns not in ``cols`` get
    zero weights. Returns a report (layer names, widths, column norms before and after).
    """
    import torch

    src_policy = model.policy
    n_source = int(model.observation_space.shape[0])
    n_target = int(target_space.shape[0])
    if cols.shape != (n_source,) or cols.max() >= n_target:
        raise ValueError(f"column map of shape {cols.shape} does not fit {n_source} -> {n_target} inputs")
    first = set(_first_layer_names(src_policy, n_source))
    idx = torch.as_tensor(cols, dtype=torch.long)

    new_policy = model.policy_class(
        target_space, model.action_space, model.lr_schedule, **(model.policy_kwargs or {})
    ).to(model.device)
    src_sd = src_policy.state_dict()
    new_sd = new_policy.state_dict()
    if set(src_sd) != set(new_sd):
        raise ValueError(f"policy structure differs: {sorted(set(src_sd) ^ set(new_sd))}")
    report: dict[str, Any] = {"n_source": n_source, "n_target": n_target, "layers": {}}
    out_sd = {}
    with torch.no_grad():
        for key, value in src_sd.items():
            layer = key.rsplit(".", 1)[0]
            if layer in first and key.endswith(".weight"):
                w = torch.zeros(value.shape[0], n_target, dtype=value.dtype, device=value.device)
                w[:, idx] = value
                out_sd[key] = w
                report["layers"][layer] = {
                    "source_shape": list(value.shape), "target_shape": list(w.shape),
                    "copied_norm": float(value.norm()), "new_columns_norm": 0.0,
                }
            else:
                if tuple(value.shape) != tuple(new_sd[key].shape):
                    raise ValueError(f"{key}: shape {tuple(value.shape)} vs {tuple(new_sd[key].shape)}")
                out_sd[key] = value.clone()
    new_policy.load_state_dict(out_sd)

    # The optimiser state: same parameter order (same architecture); widen the first-layer moments.
    src_opt = src_policy.optimizer.state_dict()
    params_src = list(src_policy.named_parameters())
    widened = {i for i, (name, _) in enumerate(params_src) if name.rsplit(".", 1)[0] in first and name.endswith(".weight")}
    state = {}
    for i, st in src_opt.get("state", {}).items():
        new_st = {}
        for k, v in st.items():
            if int(i) in widened and torch.is_tensor(v) and v.dim() == 2:
                z = torch.zeros(v.shape[0], n_target, dtype=v.dtype, device=v.device)
                z[:, idx] = v
                new_st[k] = z
            else:
                new_st[k] = v.clone() if torch.is_tensor(v) else v
        state[i] = new_st
    new_policy.optimizer.load_state_dict({"state": state, "param_groups": src_opt["param_groups"]})

    model.policy = new_policy
    model.observation_space = target_space
    # Rollout leftovers of the source observation width must not survive (set_env resets them as well).
    for attr in ("_last_obs", "_last_original_obs"):
        if hasattr(model, attr):
            setattr(model, attr, None)
    report["first_layers"] = sorted(first)
    return report


def _load_obs_config(path: str | Path):
    from marlin.config.schema import ObservationConfig

    data = json.loads(Path(path).read_text())
    return ObservationConfig(**data.get("observation", {}))


def widen_checkpoint(
    src: str | Path,
    out: str | Path,
    source_env_config: str | Path,
    target_env_config: str | Path,
    device: str = "cpu",
):
    """Load ``src`` (an SB3 PPO zip), widen it from ``source_env_config``'s observation to
    ``target_env_config``'s, save it to ``out`` and return ``(model, report)`` (the model reloaded from ``out``)."""
    from stable_baselines3 import PPO

    from marlin.observation.vector_obs import FlatObservation

    src_obs = _load_obs_config(source_env_config)
    tgt_obs = _load_obs_config(target_env_config)
    cols, n_source, n_target = column_map(src_obs, tgt_obs)
    model = PPO.load(str(src), device=device)
    if int(model.observation_space.shape[0]) != n_source:
        raise ValueError(f"{src} has {model.observation_space.shape[0]} inputs; {source_env_config} gives {n_source}")
    target_space = FlatObservation(tgt_obs).build_space()
    report = widen_model(model, target_space, cols)
    out = Path(out)
    if out.resolve() == Path(src).resolve():
        raise ValueError("refusing to overwrite the source checkpoint")
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    report.update({"source": str(src), "out": str(out), "source_env_config": str(source_env_config),
                   "target_env_config": str(target_env_config), "num_timesteps": int(model.num_timesteps)})
    reloaded = PPO.load(str(out), device=device)
    return reloaded, report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source SB3 PPO checkpoint (zip); read only")
    ap.add_argument("--out", required=True, help="where to write the widened checkpoint")
    ap.add_argument("--source-env", default="experiments/paper_b/env_config_atl3.json")
    ap.add_argument("--target-env", default="experiments/paper_b/env_config_prog_v2.json")
    args = ap.parse_args()
    _, report = widen_checkpoint(args.src, args.out, args.source_env, args.target_env)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
