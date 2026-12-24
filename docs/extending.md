# Extending MARLIN

Every part of a scenario is an abstract class with a registry. You add a part
by writing one class and giving it a name; a scenario file then uses it by that
name. You do not edit MARLIN itself.

The folder [`examples/plugin`](../examples/plugin) is a complete, tested
example with two parts: a propagation model and a reward term. Copy it and
replace the classes.

## Try the example

```bash
pip install -e examples/plugin
marlin parts                                      # lists 'surface_image' and 'stay_deep'
marlin check examples/plugin/scenario.json        # builds the scenario and steps it
marlin field examples/plugin/scenario.json --out loss.png --source-depth 50
```

## Make your own

1. Copy `examples/plugin` and rename the module and the package.
2. Write a class from the table below and register it:

   ```python
   @MODELS.register("my_model")
   class MyModel(PropagationModel):
       def solve(self, section, frequency_hz, source_depth_m, receiver_depth_m=None):
           ...
           return Field(ranges, depths, loss_db, frequency_hz, source_depth_m, "my_model")
   ```

3. Name the module in `pyproject.toml`, so that MARLIN finds it once it is
   installed:

   ```toml
   [project.entry-points."marlin.plugins"]
   my_plugin = "my_module"
   ```

4. Use it in a scenario: `{"type": "my_model", ...}`. The other keys are passed
   to the class as arguments, and an argument it does not know is refused with
   its name.

In a script or a notebook, importing the module that holds the class is enough.

## The parts

| To add | Subclass | Registry | Write |
|---|---|---|---|
| A propagation model | `marlin.propagation.base.PropagationModel` | `MODELS` | `solve` |
| An ocean | `marlin.ocean.base.Ocean` | `OCEANS` | `sound_speed`, `water_depth`, `seabed` |
| A dataset | `marlin.data.layers.Layer` | `LAYERS` | `sample` |
| A current | `marlin.ocean.currents.CurrentField` | `CURRENTS` | `velocity` |
| Ambient noise | `marlin.acoustics.noise.NoiseModel` | `NOISE` | `level_db` |
| A detector | `marlin.acoustics.detection.Detector` | `DETECTORS` | `probability` |
| A sensor | `marlin.sensors.base.Sensor` | `SENSORS` | `sense` |
| Vehicle dynamics | `marlin.platforms.dynamics.Dynamics` | `DYNAMICS` | `advance` |
| An action set | `marlin.platforms.actions.ActionMap` | `ACTIONS` | `command` |
| A navigation model | `marlin.platforms.navigation.Navigator` | `NAVIGATORS` | `reset`, `update` |
| A scripted behaviour | `marlin.platforms.behaviour.Behaviour` | `BEHAVIOURS` | `command` |
| A communication channel | `marlin.comms.network.Network` | `NETWORKS` | `send`, `deliver` |
| A tracker | `marlin.localisation.base.Estimator` | `ESTIMATORS` | `reset`, `predict`, `update`, `mean`, `spread_m` |
| An observation | `marlin.tasks.observations.ObservationTerm` | `OBSERVATIONS` | `__call__` |
| A reward | `marlin.tasks.rewards.RewardTerm` | `REWARDS` | `__call__` |
| A whole task | `marlin.tasks.base.Task` | `TASKS` | `agents`, `observation_space`, `reset`, `step` |

Each class says in its docstring what its methods receive and return, with
units. Positions are metres in a local frame (x east, y north, depth
positive downwards) and times are seconds.

### An ocean from your own data

An ocean answers three questions: the sound speed profile, the water depth and
the seabed at a list of points. Everything else (sections for a propagation
model, the range-independent reduction) follows from those.

```python
@OCEANS.register("my_ocean")
class MyOcean(Ocean):
    def __init__(self, file: str) -> None:
        ...
        super().__init__(x_size, y_size, depths)

    def sound_speed(self, x, y, time_s=0.0):  # m/s, shape (points, depths)
        ...

    def water_depth(self, x, y):              # m, 0 on land
        ...

    def seabed(self, x, y):                   # density g/cm3, speed ratio, dB per wavelength
        ...
```

For data that is already on a grid, the built-in `gridded` ocean may be enough:
see [data-sources.md](data-sources.md).

### Another solver

Any solver that returns loss on a grid of range and depth fits behind
`PropagationModel`: write its input files from the `Section`, run it, and put
the result in a `Field`. The `Section` holds the sound speed along the path, the
water depth and the seabed properties. `src/marlin/propagation/ram.py` is the
example to follow. Check a new model against a case with a known answer, as
`tests/test_extending.py` does with the Lloyd mirror and
`tests/test_wavenumber.py` does with the parabolic equation.

## What a plugin has to respect

* **Truth and belief.** A platform knows only what its instruments report.
  Observations read `platform.navigator` and `readings`, never `platform.state`.
  Rewards may use the truth. `marlin check` lists the privileged information of a
  scenario.
* **Random numbers.** Draw from the generator that `reset` hands you, never
  from `numpy.random`, so that a seed always gives the same episode.
* **The batched environment** (`--batched`) steps many episodes as arrays and
  has its own code for the localisation task. It reaches your ocean
  and your propagation model through the same interfaces. A new reward or observation term also needs a
  batched version in `src/marlin/batched/localisation.py`; without one, train
  with the ordinary environment.

## Contributing a part to MARLIN

See [CONTRIBUTING.md](../CONTRIBUTING.md).
