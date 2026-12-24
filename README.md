# MARLIN

**Marine Acoustic Reinforcement Learning INterface.** MARLIN simulates underwater vehicles that
listen, communicate, and navigate in a physically modelled ocean, and trains them with
reinforcement learning. You describe the ocean, the vehicles, and the task in one JSON file. Every
part can be changed there or replaced with your own.

![Two vehicles locate a source](docs/images/search.gif)

## What you can do with it

| | |
|---|---|
| **Model sound in the ocean** | Propagation loss from spherical spreading, the RAM parabolic equation, wavenumber integration, or [your own model](docs/extending.md), over an idealised ocean or a real site |
| **Simulate vehicles** | Underwater vehicles, gliders, surface craft, buoys, and aircraft, with currents, wind, navigation error, passive sonar, and ambient noise |
| **Let them talk** | [Acoustic modems](docs/communications.md) with travel time, bit errors, collisions, keys, and relaying |
| **Train policies** | [Gymnasium](https://gymnasium.farama.org) for one agent and [PettingZoo](https://pettingzoo.farama.org) for many, so that existing learning libraries work; a multi-agent PPO trainer is built in |
| **Compare strategies** | [Metrics, plots, and videos](docs/metrics-and-pictures.md) of trained policies and built-in search strategies on the same episodes |

New to Python or acoustics? [Getting started](docs/getting-started.md) assumes no experience.

## Install

```bash
git clone https://github.com/clarkphd/marlin-rl.git
cd marlin-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[pe,rl,sb3,plot,data]"
```

It needs Python 3.10 to 3.13. The names in brackets are optional: `pe` (RAM parabolic equation),
`rl` (PyTorch and the multi-agent trainer), `sb3` (Stable-Baselines3), `plot` (figures), and `data`
(NetCDF files, for real sites). Two more are `cmems` (Copernicus Marine downloads) and `dev` (tests
and linters).

## A first run

Build a scenario and step it 50 times with random actions:

```bash
marlin check examples/scenarios/first_search.json --steps 50
```

The same environment in Python:

```python
from marlin.config import make_single

env = make_single("examples/scenarios/first_search.json")
observation, info = env.reset(seed=0)
finished = False
while not finished:
    action = env.action_space.sample()  # your policy goes here
    observation, reward, terminated, truncated, info = env.step(action)
    finished = terminated or truncated
print("found the source:", info["success"])
```

Train a policy on it with Stable-Baselines3 and compare it with random movement (about ten
minutes on a laptop):

```bash
python examples/train_search.py
```

## Change a scenario

This is the whole of [`first_search.json`](examples/scenarios/first_search.json), in which one
vehicle searches for a source of sound:

```json
{
    "_description": "A small search task that trains in minutes on a laptop: source and vehicle anywhere in a 20 km box of deep water, 8 headings at one depth, 1000 s steps, and a reward for every kilometre closed.",
    "time_step_s": 1000.0,
    "ocean": {
        "type": "idealised",
        "x_km": 20.0,
        "y_km": 20.0,
        "z_m": 4000.0,
        "sound_speed": "munk",
        "bathymetry": {"type": "flat", "depth_m": 3900.0}
    },
    "propagation": {"model": {"type": "spherical"}, "mode": "per_path"},
    "noise": {"type": "constant", "level_db": 90.0},
    "platforms": [
        {
            "id": "source",
            "roles": ["target"],
            "placement": {"type": "random", "depth_m": 500.0},
            "tones": [{"frequency_hz": 100.0, "level_db": 190.0}]
        },
        {
            "id": "vehicle",
            "roles": ["searcher"],
            "placement": {"type": "random", "depth_m": 100.0, "min_separation_m": {"source": 6000.0}},
            "dynamics": {"type": "ideal", "speed_m_s": 1.0},
            "actions": {"type": "heading", "n_headings": 8},
            "sensors": {"sonar": {"type": "passive_sonar", "detector": {"type": "threshold", "threshold_db": 10.0}}},
            "endurance_h": 24.0
        }
    ],
    "task": {
        "type": "search",
        "arrival_radius_m": 2000.0,
        "reward": [
            {"type": "step", "value": -0.1},
            {"type": "approach", "value": 1.0},
            {"type": "event", "name": "arrived", "value": 10.0}
        ],
        "observation": [
            {"type": "heading"},
            {"type": "position", "horizontal_m": 20000.0},
            {"type": "history", "steps": 6, "relative": true, "horizontal_m": 4000.0, "low_db": 10.0, "high_db": 35.0}
        ]
    }
}
```

Each part is chosen by its `type`, and the other keys are its settings. A setting that you leave out
keeps its default, and a misspelt one is refused with its name.
**[Every setting and its default](docs/settings.md)** is on one page, and `marlin parts` lists the
types.

To make your own, copy the file, edit it, check it, and train on it:

```bash
cp examples/scenarios/first_search.json my_search.json
marlin check my_search.json --steps 50
python examples/train_search.py --scenario my_search.json --out runs/my_search
```

`marlin check` can also try a change without editing the file:

```bash
marlin check my_search.json --steps 50 --set platforms.0.tones.0.level_db=180
```

The path names the value, and lists count from 0, so `platforms.0` is the source and `platforms.1`
is the vehicle. Some changes to try after `--set`:

| Change | `--set` |
|---|---|
| A quieter source | `platforms.0.tones.0.level_db=180` |
| A faster AUV | `platforms.1.dynamics.speed_m_s=2` |
| An AUV that can also dive and climb | `'platforms.1.actions={"type": "heading_dive", "n_headings": 8}'` |
| An AUV that estimates its own position, with error | `'platforms.1.navigator={"type": "dead_reckoning"}'` |
| A larger reward for reaching the source | `task.reward.2.value=50` |
| Noise from wind and shipping | `'noise={"type": "wenz", "shipping": 0.5}'` |
| Sound from the RAM parabolic equation, solved at every step (slower) | `propagation.model.type=ram` |

The same changes in Python:

```python
from marlin.config import make_single, override

env = make_single(override("my_search.json", {"platforms.0.tones.0.level_db": 180}))
```

### Use a real site

Replace `ocean` with a map of the seabed and a set of sound speed profiles, and add the box to cut
out of the map. This one, in the Celtic Sea, comes with MARLIN:

```json
"frame": {"lon_min": -7.7, "lat_min": 49.37, "lon_max": -7.3, "lat_max": 49.63},
"ocean": {
    "type": "gridded",
    "bathymetry": "examples/data/celtic_sea/gebco_2024_subset.nc",
    "sound_speed": "examples/data/celtic_sea/sound_speed_profiles.npz"
}
```

For another site, give a [GEBCO](https://www.gebco.net) NetCDF file as `bathymetry` and your own
profiles as `sound_speed`, an `.npz` file with `depths` (metres) and `profiles` (metres per second,
one row for each profile). Change the `depth_m` of the source and the vehicle to suit the water
depth. [Data sources](docs/data-sources.md) lists where to get open ocean data.

## Several vehicles

Two vehicles locate a source together and share what they hear by acoustic modem:

```python
from marlin.config import make

env = make("examples/scenarios/two_auv_localisation.json")
observations, infos = env.reset(seed=0)
while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminated, truncated, infos = env.step(actions)
```

Train them with the built-in multi-agent PPO. `--batched` steps all environments as arrays, which
is about ten times faster for this scenario:

```bash
marlin train examples/scenarios/two_auv_localisation.json --out runs/demo --steps 20000000 --envs 1024 --batched --workers 4 --rollout 128
```

Score the policy against built-in strategies on the same episodes (a few minutes), and make a video
of a search:

```bash
marlin evaluate examples/scenarios/two_auv_localisation.json --policy runs/demo/policy.pt --policy space_aware_infotaxis --policy random
marlin animate examples/scenarios/two_auv_localisation.json --policy greedy --out search.gif
```

Training can also be spread over several machines that share a folder, with `marlin learner` and
`marlin actor`; `--help` after either name gives its options.

## Model propagation on its own

```bash
marlin field examples/scenarios/search_deep_water.json --model ram --frequency 50 --source-depth 500 --out loss.png
```

![Propagation loss of a 50 Hz source at 500 m in a Munk profile](docs/images/field.png)

Write to `loss.npz` in place of `loss.png` for the numbers. The same in Python:

```python
from marlin.ocean.idealised import IdealisedOcean
from marlin.propagation.base import MODELS
import marlin.propagation.ram  # registers 'ram'

ocean = IdealisedOcean(x_km=40, y_km=40, z_m=4000, sound_speed="munk")
section = ocean.section((0, 0), (40_000, 0), spacing_m=50)
field = MODELS.create("ram").solve(section, frequency_hz=50, source_depth_m=500)
field.loss_at(range_m=30_000, depth_m=1_000)  # dB re 1 m
```

## Example scenarios

All are in [`examples/scenarios`](examples/scenarios).

| Scenario | What it shows |
|---|---|
| `first_search.json` | A small search task that trains in minutes, with a reward for coming closer. |
| `search_deep_water.json` | One vehicle searches for a source in deep water. |
| `team_search_with_drift.json` | Three vehicles (two propelled, one glider) searching in a sheared current with dead-reckoning error. |
| `two_auv_localisation.json` | Two vehicles localise a source with on-board particle trackers that share measurements over an acoustic link; reward is localisation accuracy. |
| `four_auv_deep_water_modem.json` | Four vehicles locate a deep-water source; their reports travel through the same modelled ocean as the sound. Its table of modem loss takes about 10 minutes on ten cores the first time. |
| `four_auv_phorcys_relay.json` | Four vehicles with short-range modems, timed like the open Phorcys format, that pass each other's reports on. |
| `four_auv_one_way_modems.json` | The same with one vehicle that only transmits and one that only receives. |
| `celtic_sea_localisation.json` | Localisation on the shelf, over gridded bathymetry and sound speed. |

## Build on it

A new ocean, propagation model, sensor, vehicle, reward, or tracker is one Python class with a name.
A scenario file then uses it by that name, with no change to MARLIN itself. This is a complete new
reward:

```python
from marlin.config import make_single, override
from marlin.tasks.rewards import REWARDS, RewardTerm


@REWARDS.register("shallow_charge")
class ShallowCharge(RewardTerm):
    """Charge for every step above `depth_m`."""

    def __init__(self, depth_m: float = 50.0, value: float = -0.5) -> None:
        self.depth_m, self.value = depth_m, value

    def __call__(self, view) -> float:
        return self.value if view.platform.state.position[2] < self.depth_m else 0.0


env = make_single(
    override(
        "examples/scenarios/first_search.json",
        {"task.reward": [{"type": "shallow_charge", "depth_m": 200}]},
    )
)
```

* [Extending MARLIN](docs/extending.md): every kind of part, with a working plugin to copy
* [Architecture](docs/architecture.md): how the pieces fit together
* [What is built](docs/status.md) in version 4, which is in alpha, and what is not yet
* [Contributing](CONTRIBUTING.md): set-up, checks, and pull requests. Questions, bug reports, and
  ideas are welcome as [issues](https://github.com/clarkphd/marlin-rl/issues)

## Papers and thesis

The [papers page](papers/README.md) has the code, configurations, and seeds behind the published
papers and the thesis, on the versions of MARLIN that produced them, and draws their figures.

## Cite

[CITATION.cff](CITATION.cff) holds the reference; GitHub shows it under "Cite this repository".

## Licence

MIT. See [LICENSE](LICENSE).
