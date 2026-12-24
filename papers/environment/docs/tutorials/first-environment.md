# Tutorial: Your First Environment

This tutorial walks through creating and interacting with a MARLIN
environment from scratch.

## 1. Create a config file

Save the following as `my_env.json`:

```json
{
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 300.0},
        "sound_speed": {"type": "constant", "value": 1500.0},
        "bathymetry": {"type": "flat", "depth_m": 300.0}
    },
    "source": {
        "type": "stationary",
        "position_m": [15000.0, 15000.0, 150.0],
        "frequency_hz": 100.0,
        "source_level_db": 180.0
    },
    "platform": {
        "position_m": [5000.0, 5000.0, 50.0],
        "velocity_ms": 1.0,
        "battery_hours": 12.0,
        "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 16}
    },
    "propagation": {"model": "spherical"},
    "noise": {"model": "constant", "level_db": 80.0},
    "observation": {"type": "flat", "normalize": true},
    "reward": {
        "type": "detect_with_terminal_bonus",
        "detection_reward": 1.0,
        "terminal_bonus": 1000.0
    },
    "termination": {"battery": true, "out_of_bounds": true, "min_range_m": 1000.0},
    "time_step_s": 300.0
}
```

## 2. Run a random agent

```python
from marlin.env.marlin_env import MarlinEnv

env = MarlinEnv(config="my_env.json")
obs, info = env.reset(seed=42)

total_reward = 0
for step in range(500):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    if terminated or truncated:
        print(f"Episode ended at step {step}: reward={total_reward:.0f}")
        print(f"  Reached source: {info.get('reached_source', False)}")
        break

env.close()
```

## 3. Train with PPO

```python
from stable_baselines3 import PPO
from marlin.env.marlin_env import MarlinEnv

env = MarlinEnv(config="my_env.json")
model = PPO("MlpPolicy", env, verbose=1, gamma=0.95)
model.learn(total_timesteps=500_000)
model.save("my_first_model")
```

## 4. Evaluate

```python
model = PPO.load("my_first_model")
env = MarlinEnv(config="my_env.json")

successes = 0
for ep in range(10):
    obs, info = env.reset(seed=ep)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    if info.get("reached_source", False):
        successes += 1

print(f"Success rate: {successes}/10")
```
