# MARLIN

**Marine Acoustic Reinforcement Learning INterface.** A simulator of
platforms that sense, communicate and navigate in a physically modelled
ocean, built for single- and multi-agent reinforcement learning.

MARLIN couples four things:

1. **Ocean and atmosphere**: sound speed, bathymetry, seabed, currents and
   wind, idealised or read from data.
2. **Propagation**: any model behind one interface (spherical spreading and
   the RAM parabolic equation are built in).
3. **Platforms**: underwater vehicles, gliders, surface craft, buoys and
   aircraft with vehicle dynamics, navigation error, sonars, modems and
   on-board trackers.
4. **Learning interfaces**: PettingZoo for many agents, Gymnasium for one.

This is version 4, in alpha: see [Status](#status). The versions behind the
published papers and the thesis are kept, with their figures and training runs,
in [papers/](papers/README.md).

| You want to | Start here |
|---|---|
| Begin, with no experience of Python or acoustics | [docs/getting-started.md](docs/getting-started.md) |
| Model propagation in an ocean | [Draw a propagation loss field](#draw-a-propagation-loss-field) |
| Train a search or localisation policy | [Train](#train) |
| Compare search strategies, make a video of a search | [docs/metrics-and-pictures.md](docs/metrics-and-pictures.md) |
| See and change what vehicles tell each other | [docs/communications.md](docs/communications.md) |
| Add your own model, ocean, sensor or reward | [docs/extending.md](docs/extending.md) |
| Draw the figures or repeat the training of a paper | [papers/README.md](papers/README.md) |

## Install

```bash
git clone https://github.com/clarkphd/marlin-rl.git
cd marlin-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[pe,rl,sb3,plot]"
```

Python 3.10 to 3.13. Extras: `pe` (RAM parabolic equation), `rl` (PyTorch, for
the built-in multi-agent PPO), `sb3` (Stable-Baselines3), `plot` (figures),
`data` (NetCDF, Zarr), `cmems` (Copernicus Marine downloads), `dev` (tests and
linters).

## Draw a propagation loss field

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

`marlin parts` lists every propagation model, ocean, sensor and reward there is.

## Step an environment

```bash
marlin check examples/scenarios/two_auv_localisation.json --steps 50
```

```python
from marlin.config import make

env = make("examples/scenarios/two_auv_localisation.json")
observations, infos = env.reset(seed=0)
while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminated, truncated, infos = env.step(actions)
```

`make_single` gives the Gymnasium interface for a scenario with one agent.

## Train

One vehicle that searches for a source, with Stable-Baselines3. The script
trains for about ten minutes, then scores the policy against random movement on
the same episodes:

```bash
python examples/train_search.py
```

Train the two-vehicle task with the built-in multi-agent PPO. `--batched`
steps all environments as arrays (about 9,000 steps a second per core for
this scenario, against about 800 one environment at a time):

```bash
marlin train examples/scenarios/two_auv_localisation.json --out runs/demo --steps 20000000 --envs 1024 --batched --workers 4 --rollout 128
```

Actors can also gather experience apart from the learner, on one machine
or on several that share a directory:

```bash
marlin learner examples/scenarios/celtic_sea_localisation.json --out runs/shelf --dir /shared/run1 --steps 5000000
```

```bash
marlin actor --dir /shared/run1 --envs 8
```

Score a policy against the built-in search strategies:

```bash
marlin evaluate examples/scenarios/two_auv_localisation.json --policy runs/demo/policy.pt --policy space_aware_infotaxis --policy random
```

Watch one search as a video, with the map, the sound field and the localisation error:

```bash
marlin animate examples/scenarios/two_auv_localisation.json --policy greedy --out search.gif
```

![Two vehicles locate a source](docs/images/search.gif)

[docs/metrics-and-pictures.md](docs/metrics-and-pictures.md) explains the metrics and the other pictures.

## Scenarios

A scenario is one JSON file. Every part in it is named by `type` and built
from a registry, so a scenario can swap the propagation model, the vehicle
dynamics or the task without code. `marlin parts` lists what is available.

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
| `thesis_search_deep_water.json` | The search task with the settings of the thesis experiment. |

## Status

| Area | State |
|---|---|
| Multi-platform world, PettingZoo and Gymnasium interfaces | built, tested |
| Spherical spreading; RAM parabolic equation (per path, or one field for a range-independent ocean) | built, tested against MARLIN3 |
| Wavenumber integration; loss averaged over a modem's band for a range-independent ocean | built, tested against the parabolic equation |
| Passive sonar, detectors, Wenz and map-driven ambient noise, Thorp absorption | built, tested |
| Vehicle dynamics (ideal, kinematic, glider, drifter), currents, wind shear | built, tested |
| Navigation error (compass, speed log, unmeasured current, bottom lock, satellite fixes) | built, tested |
| Acoustic communications (link budget, fading, bit errors, error correction, delay, collisions, keys, one-way modems, relaying) | built, tested |
| Particle tracker; localisation task | built, tested |
| Data layers from NetCDF, Zarr and CSV | built; file readers not yet tested in CI |
| Real-ocean sites (reanalysis, GEBCO, sediment database) | not yet ported |
| Multi-agent PPO trainer; infotaxis and other baselines; scoring on the same episodes | built, tested |
| Figures and training of the papers and the thesis | in [papers/](papers/README.md), on the versions that produced them |
| Curriculum training in this version | not yet ported; runs from `papers/curriculum` |
| Active sonar, ROS 2 bridge, magnetics | not yet built |

[docs/architecture.md](docs/architecture.md) explains the design and
[docs/extending.md](docs/extending.md) how to add to it.

## Contribute

[CONTRIBUTING.md](CONTRIBUTING.md) has the set-up, the checks and what a pull
request needs.

## Cite

[CITATION.cff](CITATION.cff) holds the reference; GitHub shows it under "Cite
this repository".

## Licence

MIT. See [LICENSE](LICENSE).
