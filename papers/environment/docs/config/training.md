# Training Configuration

The training config is a JSON file that defines RL algorithm
hyperparameters and evaluation settings.

## Example

```json
{
    "algorithm": "PPO",
    "policy": "MlpPolicy",
    "total_timesteps": 200000000,
    "n_envs": 8,
    "hyperparams": {
        "learning_rate": 0.000329,
        "ppo_n_steps": 4096,
        "batch_size": 256,
        "ppo_n_epochs": 5,
        "gamma": 0.95,
        "ent_coef": 0.00184,
        "net_arch": [256, 256]
    },
    "eval": {
        "eval_freq": 1000000,
        "n_eval_episodes": 100
    },
    "checkpoint": {
        "save_freq": 5000000
    }
}
```

The blocks are `hyperparams`, `eval`, `checkpoint`, `wandb` and
`curriculum`; every field and its default is listed in the
[configuration reference](../config.md#training-configuration-trainingconfig).

## Paper A training config

The Paper A training example is
`experiments/paper_a/training/configs/atl3_cached_direct.json` (the values
above), run with `python -m experiments.paper_a train atl3_cached_direct`; its
environment is `experiments/paper_a/training/configs/env_atl3.json` plus the
stage's `env_overrides`. See [Paper A](../papers/paper-a.md).
