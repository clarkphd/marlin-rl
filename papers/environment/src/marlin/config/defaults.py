"""Pre-built default configurations for common scenarios.

Each constant is a plain ``dict`` that can be passed to ``load_config()``
or used as a starting point for custom configs::

    from marlin.config.defaults import DEFAULT_ENV_CONFIG
    from marlin.config import load_config

    cfg = load_config(DEFAULT_ENV_CONFIG, overrides={"ocean": {"type": "real"}})
"""

from __future__ import annotations

from typing import Any

# ── Minimal idealised environment ──────────────────────────────────────

DEFAULT_ENV_CONFIG: dict[str, Any] = {
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 4000.0},
        "sound_speed": {"type": "munk", "value": 1500.0},
        "bathymetry": {"type": "flat", "depth_m": 3900.0},
        "sediment": {"type": "database"},
        "resolution": {"horizontal_m": 100.0, "vertical_m": 10.0},
    },
    "source": {
        "type": "stationary",
        "position_m": [8000.0, 8000.0, 500.0],
        "frequency_hz": 15.0,
        "source_level_db": 190.0,
    },
    "platform": {
        "position_m": [1000.0, 1000.0, 100.0],
        "velocity_ms": 1.0,
        "battery_hours": 8.0,
        "movement": {
            "type": "discrete",
            "degrees_of_freedom": 2,
            "n_directions": 16,
        },
        "sensor": {"type": "threshold", "threshold_db": 12.0},
    },
    "propagation": {
        "model": "pyram",
        "mode": "median",
        "slice_resolution_m": 10.0,
    },
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {
        "type": "flat",
        "components": {
            "platform_location": True,
            "platform_orientation": True,
            "platform_velocity": True,
            "history_steps": 2,
        },
        "normalize": True,
    },
    "reward": {"type": "detection", "detection_reward": 1.0, "step_penalty": 0.0},
    "termination": {"battery": True, "out_of_bounds": True},
    "time_step_s": 500.0,
}

# ── Default training config ───────────────────────────────────────────

DEFAULT_TRAINING_CONFIG: dict[str, Any] = {
    "algorithm": "PPO",
    "policy": "MlpPolicy",
    "total_timesteps": 500_000,
    "n_envs": 8,
    "seed": 42,
    "device": "auto",
    "hyperparams": {
        "learning_rate": 3e-4,
        "ppo_n_steps": 2048,
        "batch_size": 64,
        "ppo_n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "net_arch": [256, 256],
    },
    "eval": {"eval_freq": 50_000, "n_eval_episodes": 20},
    "checkpoint": {"save_freq": 100_000, "save_dir": "checkpoints/"},
    "wandb": {"enabled": False, "project": "marlin3"},
    "curriculum": {"enabled": False, "stages": []},
}

# ── Real-ocean Atlantic patch ─────────────────────────────────────────

REAL_OCEAN_ATLANTIC_CONFIG: dict[str, Any] = {
    **DEFAULT_ENV_CONFIG,
    "ocean": {
        "type": "real",
        "region": {
            "lat_min": 30.82,
            "lat_max": 31.18,
            "lon_min": -44.21,
            "lon_max": -43.79,
        },
        "time": {"year": 2023, "month": 6, "day": 15},
        "resolution": {"horizontal_m": 200.0, "vertical_m": 10.0},
        "sediment": {"type": "database"},
    },
}

# ── SSP mismatch config ──────────────────────────────────────────────

SSP_MISMATCH_CONFIG: dict[str, Any] = {
    **DEFAULT_ENV_CONFIG,
    "ocean": {
        "type": "mismatch",
        "region": {
            "lat_min": 30.82,
            "lat_max": 31.18,
            "lon_min": -44.21,
            "lon_max": -43.79,
        },
        "time": {"year": 2023, "month": 6, "day": 15},
        "ssp_mismatch": {"enabled": True, "n_profiles": 32},
        "sediment": {"type": "database"},
    },
}
