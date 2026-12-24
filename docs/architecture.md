# Architecture

## Layers

```
                 scenario.json
                       |
                 marlin.config          builds everything below by name
                       |
   +-------------------+--------------------+
   |                                        |
 marlin.envs                           marlin.tasks
 PettingZoo / Gymnasium                observation terms, reward terms,
 (no physics, no task logic)           events, end of episode
   |                                        |
   +-------------------+--------------------+
                       |
                  marlin.world           one step of physics for all platforms
                       |
   +---------+---------+----------+-----------+-------------+
   |         |         |          |           |             |
 ocean   atmosphere  propagation  platforms  comms     localisation
 currents  wind      models +     dynamics   network   estimators
 data layers         service      navigation modem
                     acoustics    sensors
                     (noise, detection, absorption)
```

Dependencies point downwards only. The world knows nothing about rewards
or learning; a task knows nothing about how sound propagates; the
environments only translate between a task and a learning interface.

## One step

`World.step(actions)`:

1. **Move.** Each platform turns its action (or its scripted behaviour)
   into a `Command`; its `Dynamics` advances the true state under the
   local current or wind and keeps it inside its medium.
2. **Navigate.** Each platform's `Navigator` updates its *estimated*
   position and heading from what its instruments would report.
3. **Sense.** Each sensor reads the world. A passive sonar asks the
   propagation service for the loss from every radiating platform.
4. **Receive.** The network delivers the messages whose travel and
   transmission time have elapsed, subject to the link budget.
5. **Estimate.** On-board estimators take the platform's own measurement
   and the measurements received.
6. **Report.** Platforms with a modem broadcast their measurement.

`Task.step` then scores the step for each agent.

## Truth and belief

Every platform has a true state (`platform.state`) and a belief about
itself (`platform.navigator`). Observation terms and messages use the
belief; rewards and diagnostics may use the truth. Platforms never read
each other's state: what one knows of another arrives through the
network. This is what makes navigation drift and lost packets matter.

## Extension points

Each is an abstract class and a registry. Register a class and name it in
a scenario; plugins in other packages register through the
`marlin.plugins` entry-point group. [extending.md](extending.md) goes through
it with a working example.

| To add | Subclass | Registry |
|---|---|---|
| A propagation model | `marlin.propagation.PropagationModel` | `MODELS` |
| An ocean (data-backed, analytic) | `marlin.ocean.Ocean` | `OCEANS` |
| A current or wind field | `CurrentField`, `WindField` | `CURRENTS`, `WINDS` |
| A dataset of any kind | `marlin.data.Layer` | `LAYERS` |
| An ambient noise model | `marlin.acoustics.NoiseModel` | `NOISE` |
| A detector | `marlin.acoustics.Detector` | `DETECTORS` |
| Vehicle dynamics | `marlin.platforms.Dynamics` | `DYNAMICS` |
| An action set | `marlin.platforms.ActionMap` | `ACTIONS` |
| A navigation model | `marlin.platforms.Navigator` | `NAVIGATORS` |
| A scripted behaviour | `marlin.platforms.Behaviour` | `BEHAVIOURS` |
| A sensor (any modality) | `marlin.sensors.Sensor` | `SENSORS` |
| A communication channel | `marlin.comms.Network` | `NETWORKS` |
| A tracker | `marlin.localisation.Estimator` | `ESTIMATORS` |
| A task | `marlin.tasks.Task` or `ComposedTask` | `TASKS` |
| An observation or reward term | `ObservationTerm`, `RewardTerm` | `OBSERVATIONS`, `REWARDS` |

### Propagation models

A model implements `solve(section, frequency_hz, source_depth_m)` and
returns a `Field` of loss on a range-depth grid. Models with a closed form
also implement `point_loss`. The world never calls a model directly: it
asks a `PropagationService`, which decides how much solving a request
needs. `PerPathPropagation` solves the section between the two points;
`RangeIndependentPropagation` solves once per source depth and frequency
and serves every platform pair from that field, so its cost does not grow
with the number of platforms.

The scenario chooses between them with `mode`. For a range-dependent
parabolic equation, set

```json
"propagation": {"model": {"type": "ram"}, "mode": "per_path"}
```

PyRAM then solves the section from source to receiver, with its own depths,
sound speeds, and seabed, again at every step, because the section changes as
the vehicle moves. With `"mode": "range_independent"` it solves once and later
steps read that field. The cost differs accordingly: for one vehicle in a
40 km deep-water box over a sloping seabed, a step took 0.2 ms with a
range-independent field and 12 ms at 15 Hz, 73 ms at 50 Hz, and 365 ms at
100 Hz with a range-dependent one (one processor core). Train in the
range-independent mode and test in the range-dependent one where you can.

The batched environment (`--batched`, `marlin evaluate`, `marlin animate`,
and `marlin comms`) accepts only closed-form and range-independent
propagation. Range-dependent scenarios run in the ordinary environment
(`make_single`, `make`, and `marlin check`).

### Data

Any dataset enters as a `Layer` that can be sampled at a position and
time. Layers drive physics (`LayerCurrent`, `LayerNoise`), can be observed
by policies (the `layer` observation term) and can be read by rewards.

## Randomness

Every stochastic part draws from its own named stream derived from the
episode seed (`World.random`). Adding a sensor or a platform does not
change the random numbers the others see, and the same seed always gives
the same episode.

## Relation to MARLIN3

`tests/test_marlin3_parity.py` replays recorded MARLIN3 episodes of the
thesis search task. With spherical spreading the positions,
signal-to-noise ratios, rewards and observations agree to rounding. With
one parabolic equation field per episode they agree to 0.03 dB; the
difference is a MARLIN3 artefact (water sound speed overwritten below the
seabed) that the new ocean does not copy. The inputs handed to RAM for a
range-dependent section with a sediment gradient are identical.

## Roadmap

1. Real-ocean sites: reanalysis sound speed, GEBCO bathymetry, sediment
   classes, the nine thesis sites.
2. The curriculum of the thesis as a training runner of this version (today it
   runs from `papers/curriculum`), and a batched environment for the search task.
3. Active sonar (monostatic and bistatic, target strength, reverberation).
4. Bearing and time-difference sensors; cooperative navigation fixes.
5. ROS 2 bridge for external platforms.
6. Magnetics: background field, dipole targets, magnetometers.
