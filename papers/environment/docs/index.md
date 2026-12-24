# Welcome to MARLIN

**Marine Acoustic Reinforcement Learning INterface**

MARLIN is a modular Python toolkit for underwater acoustic reinforcement
learning.  It provides:

- 🌊 **Realistic ocean environments** — Munk SSP, CMEMS real-ocean data,
  GEBCO bathymetry, NAVOCEANO BST2.0 sediment classes
- 🔊 **Acoustic propagation** — spherical spreading, PyRAM (CPU), CuPyRAM
  (GPU), cached median-sim mode
- 🤖 **Gymnasium RL environment** — plug straight into Stable-Baselines3
  or any compatible library
- 📊 **Publication-quality visualisation** — 3-panel renderer, animated GIFs
- 🛠️ **CLI tools** — one-shot propagation, training, CMEMS download, figure
  generation, a live training dashboard

## Quick start

### As an RL environment

```python
import gymnasium as gym
import marlin  # registers "Marlin-v3"

env = gym.make("Marlin-v3")
obs, info = env.reset()
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```

### As a propagation tool

```python
from marlin.config.loader import load_config
from marlin.ocean.factory import create_ocean
from marlin.acoustics.factory import create_propagation

cfg = load_config("examples/configs/munk_pyram.json")
ocean = create_ocean(cfg.ocean)
prop = create_propagation(cfg.propagation)

ocean_slice = ocean.get_slice(
    start_xy=(0.0, 10_000.0), end_xy=(20_000.0, 10_000.0),
    source_depth=500.0, receiver_depth=100.0,
)
result = prop.run(ocean_slice, frequency=50.0, source_depth=500.0, receiver_depth=100.0)
print(f"PL at receiver: {result.pl_at_receiver:.1f} dB")
```

### From the command line

```bash
marlin propagate examples/configs/munk_pyram.json -o pl_field.png
marlin run examples/configs/search_task.json -t examples/configs/training_ppo.json --seed 42
marlin download --region atlantic
marlin figures examples/configs/munk_pyram.json -o figures/
```

## Architecture

```mermaid
graph TD
    CONFIG[JSON Config] --> LOADER[Config Loader]
    LOADER --> OCEAN[Ocean Module]
    LOADER --> ACOUSTICS[Acoustics Module]
    LOADER --> ENTITIES[Entities Module]
    LOADER --> NOISE[Noise Module]
    LOADER --> OBS[Observation Module]
    LOADER --> REWARD[Reward Module]

    OCEAN --> ENV[MarlinEnv]
    ACOUSTICS --> ENV
    ENTITIES --> ENV
    NOISE --> ENV
    OBS --> ENV
    REWARD --> ENV

    ENV --> GYM[Gymnasium API]
    ENV --> RENDER[Rendering Module]

    GYM --> SB3[Stable-Baselines3]
    GYM --> CUSTOM[Custom RL Loop]

    RENDER --> GIF[GIF Export]

    CLI[CLI Module] --> ENV
    CLI --> OCEAN
    CLI --> ACOUSTICS
    CLI --> DATA[Data Pipeline]

    DATA --> CMEMS[CMEMS Download]
    DATA --> GEBCO[GEBCO Bathymetry]
```

## Installation

```bash
pip install marlin3                 # core
pip install 'marlin3[rl]'            # + W&B / Optuna / TensorBoard
pip install 'marlin3[gpu]'           # + CuPyRAM
pip install 'marlin3[dev]'           # + testing / linting
pip install 'marlin3[docs]'          # + MkDocs
```

## Next steps

- [Configuration Guide](config.md) — JSON schema reference
- [Ocean Module](ocean.md) — sound speed, bathymetry, sediment
- [Acoustics Module](acoustics.md) — propagation models
- [Observation System](observations.md) — what the agent sees
- [Reward Design](rewards.md) — shaping reward functions
- [Training Guide](training.md) — SB3 integration & curriculum
- [API Reference](api/index.md) — full Python API docs
