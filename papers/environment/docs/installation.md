# Installation

## From PyPI

```bash
pip install marlin3                  # core (includes Stable-Baselines3)
pip install 'marlin3[rl]'           # + W&B / Optuna / TensorBoard
pip install 'marlin3[gpu]'          # + CuPyRAM (CUDA)
pip install 'marlin3[dev]'          # + testing / linting
pip install 'marlin3[docs]'         # + MkDocs
```

## From source

```bash
git clone https://github.com/clarkphd/marlin-rl.git
cd marlin-rl/papers/environment
pip install -e ".[rl,docs,dev]"
```

## Requirements

- Python 3.10–3.13 (tested on 3.12)
- NumPy, SciPy, Matplotlib
- Gymnasium 1.0+
- For RL training: PyTorch, Stable-Baselines3
- For GPU propagation: CuPy, CUDA toolkit

## Verify installation

```python
import marlin
print(marlin.__version__)

import gymnasium as gym
env = gym.make("Marlin-v3")
obs, info = env.reset()
print(f"Observation shape: {obs.shape}")
env.close()
```

## Data setup

For real-ocean scenarios, see the [Data Setup Guide](DATA_SETUP.md) for
downloading CMEMS and GEBCO data (the BST2.0 sediment class grid is bundled).
