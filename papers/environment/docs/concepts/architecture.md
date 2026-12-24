# Architecture

MARLIN follows a modular design where each component is independently
configurable via JSON and assembled at environment creation time.

```mermaid
graph TD
    CONFIG[JSON Config] --> LOADER[Config Loader]
    LOADER --> OCEAN[Ocean Module]
    LOADER --> ACOUSTICS[Acoustics Module]
    LOADER --> ENTITIES[Entities Module]
    LOADER --> NOISE[Noise Module]
    LOADER --> OBS[Observation Builder]
    LOADER --> REWARD[Reward Module]

    OCEAN --> ENV[MarlinEnv]
    ACOUSTICS --> ENV
    ENTITIES --> ENV
    NOISE --> ENV
    OBS --> ENV
    REWARD --> ENV

    ENV --> GYM[Gymnasium API]
    GYM --> SB3[Stable-Baselines3]
```

## Key modules

| Module | Path | Responsibility |
|---|---|---|
| Config | `marlin.config` | JSON loading, Pydantic validation |
| Ocean | `marlin.ocean` | SSP, bathymetry, sediment, sound speed |
| Acoustics | `marlin.acoustics` | Propagation (spherical, pyRAM, cached) |
| Entities | `marlin.entities` | Source, platform, movement models |
| Noise | `marlin.noise` | Ambient noise (Wenz curves, constant) |
| Observation | `marlin.observation` | Flat / dict / image observation builders |
| Reward | `marlin.reward` | Modular reward functions |
| Environment | `marlin.env` | `MarlinEnv` Gymnasium wrapper |
| Training | `marlin.training` | SB3 runner, callbacks, curriculum |
| CLI | `marlin.cli` | Command-line interface |

## Episode lifecycle

1. `env.reset()` — initialise ocean, source, platform; compute initial PL field (if `median` mode)
2. `env.step(action)` — advance platform, recompute SNR, evaluate reward and termination
3. Repeat until `terminated`: source reached, battery exhausted, out of bounds (or, in 3-DOF, reaching the surface or the local seabed), or `termination.max_steps`; `MarlinEnv.step` never sets `truncated`
