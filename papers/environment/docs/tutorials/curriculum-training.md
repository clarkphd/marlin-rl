# Tutorial: Curriculum Training

Curriculum learning progressively increases task difficulty during
training, helping agents learn complex behaviours that sparse rewards
alone cannot shape.

## Concept

MARLIN's curriculum system defines a sequence of training stages, each
with its own environment configuration and promotion criteria:

1. **Stage 1:** Simple scenario (e.g., short range, spherical spreading)
2. **Stage 2:** Medium difficulty (e.g., longer range, same propagation)
3. **Stage 3:** Full difficulty (e.g., PE propagation, moving source)

Every `eval_freq` steps the policy is evaluated on `n_eval_episodes`
episodes; the stage promotes once the success rate (`promotion_rule:
"mean"`) or its Wilson 95 % lower bound (`"lcb95"`) reaches
`success_threshold` after at least `min_timesteps` steps, and otherwise
ends at `timesteps`.

## Configuration

```json
{
    "curriculum": {
        "enabled": true,
        "stages": [
            {
                "name": "close_range",
                "env_overrides": {"source": {"position_m": [10000, 10000, 250]}},
                "success_threshold": 0.9,
                "min_timesteps": 200000,
                "timesteps": 5000000,
                "eval_freq": 50000,
                "n_eval_episodes": 50
            },
            {
                "name": "medium_range",
                "env_overrides": {"source": {"position_m": [20000, 20000, 250]}},
                "success_threshold": 0.8,
                "min_timesteps": 200000,
                "timesteps": 10000000
            },
            {
                "name": "full_range",
                "env_overrides": {},
                "success_threshold": 0.7,
                "promotion_rule": "lcb95",
                "early_stop": false,
                "timesteps": 50000000
            }
        ]
    }
}
```

`env_overrides` is a nested dictionary merged over the base environment
config (dotted keys such as `"source.position_m"` are not expanded). Set
`early_stop: false` to train a stage to its full `timesteps` budget while
still recording promotion. Field names and defaults are in the
[configuration reference](../config.md#curriculumstageconfig).

## Running curriculum training

`marlin curriculum` takes the environment and a training configuration
whose `curriculum` section lists the stages.
`examples/configs/training_curriculum.json` is a two-stage one for the
example search task (a wide arrival radius, then the radius of the task):

```bash
marlin curriculum examples/configs/search_task.json examples/configs/training_curriculum.json -o curriculum_runs
```

It prints one line per stage with the success rate reached and the steps
used, and stops at a stage that does not reach its threshold.

The paper's training runs are single-stage curricula run this way; see
`experiments/paper_a/training/run.py` for a complete runner (configuration
files to stages, resume, a dry run that prints the environment it would
build) and [Paper A](../papers/paper-a.md) for how to launch it:

```bash
python -m experiments.paper_a train atl3_cached_direct --seed 42
```
