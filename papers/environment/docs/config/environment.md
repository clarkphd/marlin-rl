# Environment Configuration

The environment config is a JSON file that defines all aspects of the
simulation. See [Configuration Guide](../config.md) for the full schema.

## Minimal example

```json
{
    "ocean": {"type": "idealised", "domain": {"x_km": 20, "y_km": 20, "z_m": 300}},
    "source": {"type": "stationary", "position_m": [15000, 15000, 150]},
    "platform": {"position_m": [5000, 5000, 50], "velocity_ms": 1.0},
    "propagation": {"model": "spherical"},
    "noise": {"model": "constant", "level_db": 80.0},
    "observation": {"type": "flat"},
    "reward": {"type": "detect_with_terminal_bonus", "terminal_bonus": 1000.0},
    "termination": {"battery": true, "min_range_m": 1000.0},
    "time_step_s": 300.0
}
```

## Paper A configuration

The full Paper A environment config is at
`experiments/paper_a/training/configs/env_atl3.json`. See [Paper A](../papers/paper-a.md)
for details.

## Random start positions

Setting `"position_m": "random"` on the source or the platform redraws that
entity's start position every episode: x and y uniformly inside a 5 %
domain margin, depth uniformly between 50 m and 90 % of the local water
column. The platform is rejection-sampled to keep a minimum horizontal
separation from the source. To randomise only the horizontal position, pin
the depth with `random_depth_m`:

```json
{
    "source":   {"position_m": "random", "random_depth_m": 500.0},
    "platform": {"position_m": "random", "random_depth_m": 100.0}
}
```

Every episode then starts the source at 500 m and the platform at 100 m at
new horizontal positions (constant-depth randomisation, as in the Paper A
ATL3 training example).
