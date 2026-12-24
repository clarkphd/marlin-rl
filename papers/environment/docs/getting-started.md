# Quick Start

## Your first environment

```python
import gymnasium as gym
import marlin  # registers "Marlin-v3"

env = gym.make("Marlin-v3")
obs, info = env.reset(seed=42)

for step in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

## Custom configuration

Create an environment with a JSON config file (the commands on this page
are run from the repository root, where `examples/` is):

```python
from marlin.env.marlin_env import MarlinEnv

env = MarlinEnv(config="examples/configs/minimal.json")
obs, info = env.reset()
```

See the [Configuration Guide](config.md) for the full JSON schema, and run
`python examples/options_tour.py` to see each option (action spaces,
observation types, sensors, noise models, seabeds, propagation settings,
rewards) built and stepped, with the configuration fragment that selects it.

## Training with Stable-Baselines3

```python
from stable_baselines3 import PPO
from marlin.env.marlin_env import MarlinEnv

env = MarlinEnv(config="examples/configs/search_task.json")
model = PPO("MlpPolicy", env, gamma=0.995, verbose=1)
model.learn(total_timesteps=200_000)
model.save("my_model")
```

`examples/configs/search_task.json` is a small task with one reward, +1 on
arriving within 3 km of the source. `examples/train_sb3_minimal.py` is a
complete version of this that learns it in a few minutes and compares the
result with a random policy. (`examples/configs/minimal.json` shows the
named reward components and is for stepping through, not a training target:
its per-step detection bonus pays a policy for staying in detection range.) PPO and A2C accept either action space; SAC and TD3 need the
continuous one (`platform.movement.type: "continuous"`).

## From the CLI

```bash
# One-shot propagation
marlin propagate examples/configs/munk_pyram.json -o pl_field.png

# Train an agent
marlin run examples/configs/search_task.json -t examples/configs/training_ppo.json --seed 42

# A two-stage curriculum
marlin curriculum examples/configs/search_task.json examples/configs/training_curriculum.json

# Figures of a configuration: ocean, propagation-loss field, geometry
marlin figures examples/configs/munk_pyram.json -o figures

# The experiments of the system paper: what there is, and what can run now
python -m experiments.paper_a list
python -m experiments.paper_a status
```

## Next steps

- [Configuration Guide](config.md) — JSON schema reference
- [Training Guide](training.md) — SB3 integration and curriculum
- [Paper A reproduction](papers/paper-a.md) — reproduce all paper figures
