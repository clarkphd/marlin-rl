# Tutorial: Propagation Modelling

This tutorial demonstrates MARLIN's three propagation settings (see
[Propagation Settings](../concepts/propagation.md)).

## Spherical spreading

```python
from marlin.config.loader import load_config
from marlin.ocean.factory import create_ocean
from marlin.acoustics.factory import create_propagation

cfg = load_config("experiments/paper_a/training/configs/env_atl3.json")
ocean = create_ocean(cfg.ocean)
prop = create_propagation(cfg.propagation)

ocean_slice = ocean.get_slice(
    start_xy=(0.0, 5_000.0), end_xy=(30_000.0, 5_000.0),
    source_depth=250.0, receiver_depth=100.0,
)
result = prop.run(ocean_slice, frequency=100.0, source_depth=250.0, receiver_depth=100.0)
print(f"PL at receiver: {result.pl_at_receiver:.1f} dB")
```

## Range-independent pyRAM (`median`)

Change the propagation config to the `median` mode:

```json
{
    "propagation": {
        "model": "pyram",
        "mode": "median",
        "slice_resolution_m": 10.0
    }
}
```

The PL field is solved once at episode reset over the range-independent
medium (the domain's median profile, a flat seabed at the median depth and
the most common sediment class) and interpolated at each step, so the step
cost is close to that of spherical spreading.

## Range-dependent pyRAM (`full`)

The field is re-solved along the source–platform bearing at every step
(`per_step` is an older spelling of `full`):

```json
{
    "propagation": {
        "model": "pyram",
        "mode": "full"
    }
}
```

## Visualising PL fields

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.pcolormesh(result.ranges, result.depths, result.pl_grid.T,
              cmap="viridis_r", vmin=40, vmax=120)
ax.set_xlabel("Range (m)")
ax.set_ylabel("Depth (m)")
ax.invert_yaxis()
plt.colorbar(ax.collections[0], label="PL (dB)")
plt.show()
```
