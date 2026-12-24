# Reward Functions

MARLIN provides a modular reward suite registered via configuration files.

## Available reward types

### `detection` (default)

`reward.type` defaults to `detection`: `detection_reward` (default 1.0) on
every step with a positive detection, plus `step_penalty` (default 0).

### `detect_with_terminal_bonus`

Sparse reward combining detection bonuses with a terminal bonus on success
(the same reward as `navigation`; the configurations of the system paper use it).

```json
{
    "reward": {
        "type": "detect_with_terminal_bonus",
        "detection_reward": 1.0,
        "step_penalty": 0.0,
        "terminal_bonus": 1000.0,
        "out_of_bounds_penalty": -10.0
    }
}
```

- `detection_reward`: reward per step when SNR exceeds threshold
- `step_penalty`: per-step cost (set negative for energy-aware policies)
- `terminal_bonus`: large reward on reaching the source
- `out_of_bounds_penalty`: penalty for leaving the domain

### Proximity shaping

`proximity_scale` (default 0) adds a dense term to `detect_with_terminal_bonus`
/ `navigation`: `proximity_scale × (1 − range / x_size)` per step.

```json
{
    "reward": {
        "type": "detect_with_terminal_bonus",
        "proximity_scale": 1.0
    }
}
```

## Custom rewards

Extend the `RewardFunction` class in `marlin.reward.rewards`, register a
builder with `marlin.registry.REWARD_FUNCTIONS` and select it with
`reward.type`. The other built-in keys are `navigation`, `fisher`,
`terminal`, `step_penalty` and `custom`.
