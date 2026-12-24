# Training Guide

MARLIN integrates with **Stable-Baselines3** for RL training, with
built-in support for:

- PPO, A2C, SAC and TD3. PPO and A2C take either action space; SAC and TD3
  need the continuous one (`platform.movement.type: "continuous"`), and
  asking for them on a discrete action space is refused with that message
- Vectorised environments (multi-process)
- Weights & Biases logging
- Curriculum learning
- Automatic checkpointing

## Quick Start

### From Python

```python
from marlin.config.loader import load_config, load_training_config
from marlin.training.runner import train

env_cfg = load_config("examples/configs/search_task.json")
train_cfg = load_training_config("examples/configs/training_ppo.json")

model = train(env_cfg, training_config=train_cfg, seed=42)
```

### From the CLI

```bash
marlin run examples/configs/search_task.json -t examples/configs/training_ppo.json --seed 42 --steps 200000
```

The model is saved every `checkpoint.save_freq` environment steps as
`checkpoint_<steps>.zip` in `checkpoint.save_dir`, the best evaluated model
under `best/`, and the last one as `final_model.zip`.

## Training Configuration

```json
{
    "algorithm": "PPO",
    "policy": "MlpPolicy",
    "total_timesteps": 1000000,
    "n_envs": 8,
    "hyperparams": {
        "learning_rate": 3e-4,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "ppo_n_steps": 2048,
        "ppo_n_epochs": 10,
        "net_arch": [256, 256]
    },
    "eval": {
        "eval_freq": 50000,
        "n_eval_episodes": 20
    },
    "checkpoint": {
        "save_freq": 100000,
        "save_dir": "checkpoints"
    },
    "wandb": {
        "enabled": false,
        "project": "marlin-training",
        "entity": null,
        "tags": ["ppo", "munk"]
    }
}
```

`examples/configs/training_ppo.json` is a smaller version of this for
`examples/configs/search_task.json`, the task of
`examples/train_sb3_minimal.py`. Every field and its default is in the
[configuration reference](config.md#training-configuration-trainingconfig).

## Curriculum Learning

Train through progressively harder stages:

```mermaid
graph LR
    S1[Stage 1: Easy<br/>Short range, flat bottom] --> S2[Stage 2: Medium<br/>Longer range, slope]
    S2 --> S3[Stage 3: Hard<br/>Moving source, real ocean]
```

```python
from marlin.config.loader import load_config
from marlin.training.curriculum import CurriculumRunner, CurriculumStage

base_config = load_config("examples/configs/search_task.json")

stages = [
    CurriculumStage(
        name="easy",
        config_overrides={"ocean": {"domain": {"x_km": 10.0}}},
        success_threshold=0.8,
    ),
    CurriculumStage(
        name="medium",
        config_overrides={"ocean": {"domain": {"x_km": 20.0}}},
        success_threshold=0.7,
    ),
    CurriculumStage(
        name="hard",
        config_overrides={
            "ocean": {"domain": {"x_km": 40.0}},
            "source": {"type": "random_walk", "velocity_ms": 2.0},
        },
        success_threshold=0.5,
    ),
]

runner = CurriculumRunner(base_config, stages, seed=42)
results = runner.run()
```

From the command line the stages come from the `curriculum` section of the
training configuration (or from a built-in set, `--stages`):

```bash
marlin curriculum examples/configs/search_task.json examples/configs/training_curriculum.json -o curriculum_runs
```

Each stage writes `stage_<n>_<name>/` under the output directory: the
environment it trained in (`env_config.effective.json`), every evaluation
(`eval_history.csv`), its state (`stage_state.json`) and the model
(`model.zip`). Running the command again resumes after the last finished
stage. See the [curriculum tutorial](tutorials/curriculum-training.md).

## Monitoring with the dashboard

`experiments/dashboard.py` renders live progress for every run it can find.
It reads only the artefacts the harness already writes (`eval_history.csv`
and `stage_state.json`), loads no model, and never writes, so it is safe to
run against a job that is training at that moment.

```bash
# snapshot of every run under experiments/*/results/
python experiments/dashboard.py

# refresh once a minute (Ctrl-C to quit)
python experiments/dashboard.py --watch 60

# one results tree, or one run directory
python experiments/dashboard.py --root experiments/paper_a/results
python experiments/dashboard.py --filter perstep
```

Example output:

```
  RUN   pe_perstep_full/seed_42  stage_0_pe_perstep_full
        ████··············  22.4%  11.20M/50.00M steps
        elapsed 3d 02h     41.8 steps/s   ETA 10d 17h
        success   34%   LCB95   25%   best   38%   return 412   evals 5
        success ▁▂▂▃▃
```

Each run shows progress against its budget, cumulative training time,
throughput, an ETA at the current average rate, the latest and best
evaluation success with the Wilson 95% lower bound, and a sparkline of the
success history.

Statuses:

| Status    | Meaning                                                        |
|-----------|----------------------------------------------------------------|
| `START`   | launched, first evaluation not yet written                     |
| `RUN`     | evaluations arriving normally                                  |
| `DONE`    | `stage_state.json` reports the stage completed                  |
| `STALE`   | no new evaluation for `--stale-after` (default 90 min)          |
| `ERR`     | the run directory could not be read                             |

The 90-minute default suits high-fidelity runs, where a single 100-episode
evaluation can itself take about an hour. Lower it with `--stale-after` for
fast spherical runs.

!!! note "Resumed runs"
    A checkpoint-resumed run restarts its wall clock, so `wall_time_s`
    decreases at the resume boundary. The dashboard stitches the segments
    to report cumulative training time and marks the run `(1 resume)`.
    Taking the final value alone would under-report elapsed time and
    inflate the derived throughput.

`marlin dashboard` serves the same runs as a web page, with the learning
curves, recorded evaluation episodes and the environment of each run:

```bash
marlin dashboard --root curriculum_runs --port 8765
```

`--json` emits the same data machine-readably and exits non-zero if any run
is stale, which makes it usable as a liveness check:

```bash
python experiments/dashboard.py --json >/dev/null || echo "a run has stalled"
```

## Monitoring with W&B

Enable Weights & Biases tracking in the training config:

```json
{
    "wandb": {
        "enabled": true,
        "project": "marlin-training",
        "tags": ["experiment-1"]
    }
}
```

Weights & Biases is an optional dependency (`pip install "marlin3[rl]"`).
Tracked metrics are the ones Stable-Baselines3 logs, synchronised from
TensorBoard:

- `rollout/ep_rew_mean` and `rollout/ep_len_mean`: episode reward and length
- `train/*`: losses, entropy, learning rate
- `eval/mean_reward` and `eval/mean_ep_length` at every evaluation
- `oracle/success_rate`, `oracle/mean_efficiency`, `oracle/mean_agent_steps`
  and `oracle/mean_start_distance_m`: success, and path length against the
  straight-line path, over the training episodes

## Tips

1. **Start with spherical spreading** for fast iteration, then switch to
   PyRAM for realism
2. **Use 8-16 parallel envs** for PPO — the variance reduction helps
3. **Enable `median` propagation mode** for PyRAM — about 300× faster per
   step than the `full` mode (14,300 against 50 steps/s at 15 Hz)
4. **Monitor detection rate** — if it's always 0, the environment is too
   hard (reduce range or increase source level)
5. **Use curriculum learning** for complex environments — direct training
   on real-ocean domains is very hard
