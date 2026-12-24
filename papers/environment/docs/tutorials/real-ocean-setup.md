# Tutorial: Real Ocean Setup

This tutorial shows how to configure MARLIN with real oceanographic data.

## Prerequisites

Download the required datasets (see [Data Setup](../DATA_SETUP.md)):

```bash
marlin download --region atlantic
```

This fetches the CMEMS temperature and salinity fields. GEBCO bathymetry is
a manual download (see [Data setup](../DATA_SETUP.md)); the BST2.0 sediment
class grid is bundled with the package.

## Configuration

Save the following as `real_ocean_config.json`:

```json
{
    "ocean": {
        "type": "real",
        "region": {
            "lat_min": 48.0,
            "lat_max": 49.0,
            "lon_min": -10.5,
            "lon_max": -9.5
        },
        "time": {"year": 2024, "month": 1, "day": 15},
        "gebco_path": "/Users/you/data/GEBCO_2024_sub_ice_topo.nc",
        "resolution": {
            "horizontal_m": 200.0,
            "vertical_m": 10.0
        }
    },
    "propagation": {
        "model": "pyram",
        "mode": "median"
    }
}
```

`region` is the geographic box (the domain size follows from it) and `time`
the CMEMS day (`hour` is accepted but unused by the download). Without
`gebco_path` the seabed is flat at `bathymetry.depth_m`; `max_depth_m` caps
the vertical grid at shallow sites. `mode: "median"` is the
Range-independent setting; `"full"` re-solves the field at every step.

## What happens at reset

1. CMEMS T/S fields are loaded and interpolated onto the modelling grid
2. Sound speed is computed via the Mackenzie equation
3. GEBCO bathymetry is sampled for the domain
4. The BST2.0 sediment class is mapped to geoacoustic parameters
5. pyRAM computes the initial PL field

## Inspecting the environment

```python
from marlin.env.marlin_env import MarlinEnv

env = MarlinEnv(config="real_ocean_config.json")
obs, info = env.reset()

# Access ocean state
print(f"Domain: {env.ocean.x_size:.0f} m x {env.ocean.y_size:.0f} m")
print(f"Grid depth: {env.ocean.z_size:.0f} m")
```
