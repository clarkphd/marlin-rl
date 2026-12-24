# MARLIN3

**Marine Acoustic Reinforcement Learning INterface, version 3**

An open-source ocean acoustic environment for reinforcement learning: a
modular Python library that couples reference-verified acoustic propagation
with real oceanography (CMEMS), bathymetry (GEBCO), and seabed sediment
classes (NAVOCEANO BST2.0), and exposes the whole pipeline through a
Gymnasium-compatible interface with detection probability evaluated in the
loop.

## Features

- **Dual-use**: Standalone propagation modelling *and* Gymnasium RL environment
- **Switchable physics**: propagation-loss, detection, and ambient-noise
  models are resolved by name through a plugin registry — swap them from
  config, or register your own without touching MARLIN's source
- **Structured rewards**: rewards are declared as weighted, named components
  in config; every term's contribution is logged per step
- **No magic numbers**: every physical/tuning constant is named, unit-tagged,
  and cited in [`src/marlin/constants.py`](src/marlin/constants.py), audited
  in [`PARAMETERS.md`](PARAMETERS.md)
- **Doctrine baselines**: classical ASW/SAR search patterns from the
  literature (IAMSAR expanding square & sector search, barrier patrol,
  Archimedean spiral, lawnmower, privileged oracles incl. a myopic
  detection-probability planner) — registry-selectable for benchmarking
  learned policies against what an operator would actually fly
- **Three propagation settings**: Spherical, Range-independent and
  Range-dependent, over idealised or real-ocean (CMEMS, GEBCO) environments
- **Fast where it counts**: about 14,600 environment steps/s in the Spherical
  setting, 14,300 in the Range-independent setting and 50 in the
  Range-dependent setting at 15 Hz (one CPU core, Apple M4); full per-step
  parabolic-equation physics when you need it
- **Verified**: the parabolic-equation solver reproduces the RAM reference
  case to within 0.1 dB; 400+ tests including a specification conformance
  suite
- **Documented**: MkDocs site with Mermaid flow diagrams and an API reference

## How MARLIN relates to other open-source tools

[uacpy](https://github.com/ErVuL/uacpy) (2026) unifies the classical
Fortran solver families (Bellhop, Kraken, Scooter, SPARC, RAM, OASES)
behind one Python API; [arlpy](https://github.com/org-arl/arlpy) wraps
Bellhop; [UnderwaterAcoustics.jl](https://github.com/org-arl/UnderwaterAcoustics.jl)
does similar work in Julia. These are *solver front-ends*: excellent for
offline acoustic analysis, but none provides a learning interface, an
in-loop detection evaluator, or assimilated environmental data.

MARLIN is the *decision layer* above that stack, and can host those
solvers inside it:

| Capability | MARLIN3 | uacpy | arlpy |
|---|---|---|---|
| Gymnasium RL environment (reset/step, spaces, seeding) | ✅ | — | — |
| In-loop detection-probability fields (sub-ms fast mode) | ✅ | — | — |
| Structured, per-term-logged rewards | ✅ | — | — |
| Auto-ingested CMEMS / GEBCO / BST2.0 environments | ✅ | — | — |
| Pure-`pip` install (no Fortran toolchain) | ✅ | — | partial |
| Classical solver families (rays / modes / wavenumber) | via `uacpy` adapter | ✅ | Bellhop |
| Signal-level toolkits (comms, beamforming, time-freq) | — | ✅ | ✅ |
| Licence | MIT | GPL-3.0 | BSD-3 |

The bridge is the **`uacpy` propagation adapter** (experimental): install
uacpy separately and any of its solver families becomes a MARLIN
propagation backend —

```json
{"propagation": {"model": "uacpy", "params": {"backend": "bellhop"}}}
```

so policies trained on MARLIN's fast settings can be re-evaluated under
ray-traced or normal-mode physics from the config file. The adapter is
tested against a mocked uacpy only and has not yet been validated
numerically against a real uacpy build.

## Quick Start

```bash
pip install marlin3              # environment, propagation, Stable-Baselines3
pip install 'marlin3[rl]'        # adds W&B, Optuna, TensorBoard
```

### As an RL environment

```python
import gymnasium as gym
import marlin  # registers Marlin-v3

env = gym.make("Marlin-v3", config="examples/configs/minimal.json")
obs, info = env.reset(seed=42)
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    # info["reward_components"]  → per-term reward breakdown
    # info["noise_level_db"]     → sampled ambient noise level
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```

### Train a policy (Stable-Baselines3)

```bash
python examples/train_sb3_minimal.py        # PPO on a shrunk smoke-test scenario, ~minutes on CPU
```

This is a shrunk smoke test: spherical spreading on a 20 km domain with a
sparse terminal reward (`examples/configs/search_task.json`). The command
line trains the same task from two configuration files, with evaluations
and checkpoints, and runs a staged curriculum on it:

```bash
marlin run examples/configs/search_task.json -t examples/configs/training_ppo.json
marlin curriculum examples/configs/search_task.json examples/configs/training_curriculum.json
```

PPO and A2C take either action space; SAC and TD3 need the continuous one
(`platform.movement.type: "continuous"`). The Paper A training example is

```bash
python -m experiments.paper_a train atl3_cached_direct --seed 42
```

PPO in the Range-independent setting (`pyram`, `mode: median`, one PE solve
per episode) at 15 Hz in a 44 km ATL3 box with a flat seabed at 4924 m and
the CMEMS median profile; 120 h battery, 3-DOF actions (16 headings × 7 dive
options), reward −1 per step, +1 per detecting step and +1000 on arrival,
γ = 0.95, [256, 256] network, batch 256, 5 epochs, 2 × 10⁸ steps, ten seeds
42–51. The experiment record is
`experiments/paper_a/training/configs/atl3_cached_direct.json` with
`experiments/paper_a/training/configs/env_atl3.json`.

### Benchmark against doctrine search patterns

```python
import gymnasium as gym
import marlin  # registers Marlin-v3
from marlin.baselines import create_baseline, evaluate_policy

env = gym.make("Marlin-v3", config="examples/configs/minimal.json")
policy = create_baseline("expanding_square", env)   # IAMSAR SS pattern
stats = evaluate_policy(policy, n_episodes=50)
print(stats["success_rate"])
```

Built-ins: `oracle`, `greedy_pd` (privileged, acoustics-aware),
`lawnmower`, `expanding_square`, `sector_search`, `spiral`,
`barrier_patrol`, `gradient`, `lawnmower_gradient`, `random` — sources
in [`src/marlin/baselines/patterns.py`](src/marlin/baselines/patterns.py)
(IAMSAR Vol. II; Koopman 1980; Washburn 2002; Stone 1975). Run the full
comparison with
`python -m experiments.paper_a run eval-strategies`
(see [`experiments/paper_a`](experiments/paper_a/README.md)).

### As a propagation tool

```bash
# plot:
marlin propagate examples/configs/munk_pyram.json --output tl_field.png
# raw field (pl_grid, ranges, depths + metadata):
marlin propagate examples/configs/munk_pyram.json --output tl_field.npz
# or the scripted equivalent:
python examples/propagation_demo.py examples/configs/munk_pyram.json
```

```python
from marlin.config import load_config
from marlin.ocean import create_ocean
from marlin.acoustics import create_propagation

config = load_config("examples/configs/munk_pyram.json")
ocean = create_ocean(config.ocean)
prop = create_propagation(config.propagation)
slc = ocean.get_slice(
    start_xy=(0.0, 10_000.0),
    end_xy=(20_000.0, 10_000.0),
    source_depth=500.0,
    receiver_depth=100.0,
)
result = prop.run(slc, frequency=50.0, source_depth=500.0, receiver_depth=100.0)
print(f"PL grid shape: {result.pl_grid.shape}, PL at receiver: {result.pl_at_receiver:.1f} dB")
```

Configs are strict: unknown keys fail validation with the offending
field named (documentation keys starting with `$` or `_` are allowed),
so a config file is a trustworthy experiment record.

## Switching physics models from config

Propagation, detection, and noise models are selected by name:

```json
{
  "propagation": {"model": "pyram", "mode": "median"},
  "platform": {"sensor": {"type": "sigmoid", "threshold_db": 10.0, "slope": 1.0}},
  "noise": {"model": "wenz", "shipping": 4, "sea_state": 3,
             "temporal_correlation": 0.9}
}
```

- propagation: `spherical` | `pyram` | `cupyram` | `uacpy`
- sensor: `threshold` | `sigmoid` (P_d = 1/(1+exp(−κ(SNR−SNR₀)))) | `roc`
  (energy-detector, Whalen 1995)
- noise: `constant` | `gaussian` | `wenz` — Wenz exposes its shipping and
  wind components separately (`info["noise_components_db"]`), and
  `temporal_correlation` > 0 wraps any model in an AR(1) process so the
  ambient level evolves over an episode instead of being white in time

### Every option, built and stepped

```bash
python examples/options_tour.py             # one environment per option value
python examples/options_tour.py movement    # one group: movement, observation, source,
                                            # sensor, noise, ocean, propagation, reward
```

`examples/options_tour.py` holds one configuration fragment for each value
of each option (discrete and continuous action spaces, 2 and 3 degrees of
freedom, the three observation types, a fixed, re-placed or moving source,
the detection, noise, seabed and propagation models, the reward components
and functions) and prints the action and observation space each one gives.
`tests/test_options.py` checks every one of them against the Gymnasium
environment checker. An option the code cannot honour is refused when the
configuration is loaded, with the valid choices in the message.

The other examples: `examples/quickstart.py` (a first episode),
`examples/propagation_demo.py` (a propagation-loss field from a
configuration), `examples/record_gif.py` (an episode as an animation), and
`examples/configs/` (`minimal.json`, `search_task.json`, `munk_pyram.json`
and `pyram_cached.json` for the environment; `training_ppo.json` and
`training_curriculum.json` for training). `atl3_search_task.json` is the
search task of the paper on the ocean-data route; the paper's Appendix prints
it line by line, with a comment beside each setting naming the section that
describes it.

### Registering your own model

```python
from marlin.registry import PROPAGATION_MODELS

@PROPAGATION_MODELS.register("my_pe")
def _build(config):
    return MyPEModel(dr=config.slice_resolution_m)
```

then select `{"propagation": {"model": "my_pe"}}`. Installable plugins can
register through the `marlin3.plugins` entry-point group instead — see
[`src/marlin/registry.py`](src/marlin/registry.py).

## Structured rewards

```json
{
  "reward": {
    "components": [
      {"type": "terminal_bonus", "params": {"value": 1.0}},
      {"type": "step_penalty", "params": {"value": -0.001}},
      {"type": "proximity", "weight": 0.1,
       "params": {"mode": "potential", "gamma": 0.99}}
    ]
  }
}
```

Built-in components: `step_penalty`, `detection_bonus`, `terminal_bonus`,
`out_of_bounds_penalty`, `proximity` (potential-based shaping after
Ng, Harada & Russell 1999, or legacy linear), `fisher_information`,
`exclusive_terminal`. Each step, every term's weighted contribution is
written to `info["reward_components"]`, so reward design is auditable in
config and diagnosable in training logs. The legacy single-`type` rewards
(`detection`, `navigation`, …) remain available and now log the same
breakdown.

## Parameter provenance

Every physics/tuning constant is declared in
[`src/marlin/constants.py`](src/marlin/constants.py) with value, unit,
symbol, and literature source (Wenz 1962; Munk 1974; Thorp 1967; Mackenzie
1981; François & Garrison 1982; Urick 1983; McKenna et al. 2012; Jensen et
al. 2011). Constants whose numeric provenance is *not* yet verified
against a primary source are explicitly flagged `needs_review` rather than
loosely attributed. The full audit table is generated by

```bash
python -m marlin.constants > PARAMETERS.md
```

and kept in sync by a unit test.

## Reproducing the paper

The experiments of the MARLIN paper are the package `experiments/paper_a`:
one named step per figure, table, evaluation and benchmark, and the training
runs behind them.

```bash
python -m experiments.paper_a list                      # every step, what it makes and what it needs
python -m experiments.paper_a status                    # which inputs and stored runs are present
python -m experiments.paper_a run fig-detection-model   # one step
python -m experiments.paper_a train atl3_cached_direct --dry-run
```

[`experiments/paper_a/README.md`](experiments/paper_a/README.md) maps every
figure and table of the paper to its step and lists the data each one needs.

## Monitoring a training run

`experiments/dashboard.py` shows live progress, throughput and ETA for every
run it finds, reading only the files the training harness already writes:

```bash
python experiments/dashboard.py             # snapshot of all runs
python experiments/dashboard.py --watch 60  # refresh every minute
```

Point it at any results directory with `--root` (for the paper's runs,
`--root experiments/paper_a/results`). It is read-only and safe to run against
a job that is training at the time. `marlin dashboard --root <directory>`
serves the same runs as a web page with learning curves and recorded
episodes.
See [docs/training.md](docs/training.md#monitoring-with-the-dashboard).

## Troubleshooting

- **"PyRAM failed … falling back to spherical"** — the PE solver needs
  sound-speed points *below* the deepest bathymetry: set
  `ocean.domain.z_m` a couple of hundred metres deeper than
  `ocean.bathymetry.depth_m`. The common case is caught at config time;
  if a fallback does happen at runtime, the result is labelled
  (`result.model_name == "pyram→spherical_fallback"`) so it cannot be
  mistaken for PE output.
- **"Extra inputs are not permitted"** when loading a config — the key
  named in the error is not a MARLIN field (often a pre-3.1 name, e.g.
  `reward.id` → `reward.type`/`reward.components`,
  `detection_bonus` → `detection_reward`). Use `"$comment"` /
  `"_description"` keys for notes.
- **Slow first `reset()`** — `propagation.mode: "median"` runs one full
  PE solve at episode reset, then interpolates per step. Use
  `"model": "spherical"` for instant prototyping (the default config
  used by `gym.make("Marlin-v3")` is PE-based).

## Documentation

```bash
pip install 'marlin3[docs]'
mkdocs serve
```

## Development

```bash
pip install -e ".[rl,docs,dev]"
make test-fast        # unit tests (excludes slow/cmems/gpu markers)
make lint
make docs
```

`CONTRIBUTING.md` has the conventions: how options, tests and the
specification in `openspec/` fit together, and what CI enforces.

## Licence

MIT
