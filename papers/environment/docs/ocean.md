# Ocean Module

The ocean module provides the environmental backdrop for MARLIN simulations:
sound-speed profiles, bathymetry, and sediment properties.

## Architecture

```mermaid
classDiagram
    class BaseOcean {
        <<abstract>>
        +get_slice() OceanSlice
        +get_bathymetry_at(x, y) float
        +get_ssp_at(x, y, z) float
        +x_size: float
        +y_size: float
        +z_size: float
    }

    class IdealisedOcean {
        Analytical SSP + synthetic bathymetry
    }

    class RealOcean {
        CMEMS data + GEBCO bathymetry
    }

    class MismatchOcean {
        SSP mismatch sampling
    }

    BaseOcean <|-- IdealisedOcean
    BaseOcean <|-- RealOcean
    RealOcean <|-- MismatchOcean
```

## Sound Speed Profiles

Three built-in SSP functions:

### Constant

Uniform sound speed at all depths (useful for testing).

```python
import numpy as np
from marlin.ocean.sound_speed import constant_ssp

depths = np.linspace(0.0, 5000.0, 501)  # m
speeds = constant_ssp(depths, c0=1500.0)
```

### Munk (1974)

The canonical deep-ocean profile with a sound channel axis at ~1300 m:

$$c(z) = 1500 \left[ 1 + \epsilon \left( \tilde{z} - 1 + e^{-\tilde{z}} \right) \right]$$

where $\tilde{z} = 2(z - z_a) / B$, $z_a = 1300$ m, $B = 1300$ m,
$\epsilon = 0.00737$.

```python
from marlin.ocean.sound_speed import munk_ssp
speeds = munk_ssp(depths)
```

### Mackenzie (1981)

Empirical equation using temperature, salinity, and depth:

```python
from marlin.ocean.sound_speed import mackenzie_ssp

temperature = np.full_like(depths, 10.0)  # °C
salinity = np.full_like(depths, 35.0)     # PSU
speeds = mackenzie_ssp(temperature, salinity, depths)
```

An idealised ocean takes `constant` or `munk` (`ocean.sound_speed.type`);
the Mackenzie equation is what a real-data ocean applies to the CMEMS
temperature and salinity fields.

## Bathymetry

| Type | Description |
|------|-------------|
| `flat` | Constant depth |
| `slope` | Linear depth gradient |
| `seamount` | Gaussian seamount on flat bottom |
| `gebco` | Real bathymetry from GEBCO NetCDF (real-data oceans, with `ocean.gebco_path`) |

`flat`, `slope` and `seamount` are the seabeds of an idealised ocean, and
`bathymetry.noise` adds roughness to any of them. A configuration that asks
an idealised ocean for `gebco` is refused.

## Sediment

Seabed sediment is a fluid half space described by density, compressional
sound-speed ratio (sediment speed over the water speed at the seabed) and
attenuation (dB per wavelength). Two sources are available
(`ocean.sediment.type`):

- `database`: the NAVOCEANO BST2.0 HFEVA classes (23 types) looked up by
  latitude and longitude, with the APL-UW geoacoustic parameters of each
  class (HFEVA categories 1-23; 0, 888 and 999 carry no class). Cells with no class default to clay.
- `uniform`: one set of values everywhere (`ocean.sediment.uniform`).

Along a propagation slice the class is sampled by nearest neighbour at every
range point, and a new seabed profile is passed to the PE solver wherever it
changes, so a class boundary crossed by the slice is represented at its range.

Sound speed in marine sediment increases with burial depth. The half space
can carry a linear gradient (`ocean.sediment.gradient`):

```json
{
  "ocean": {
    "sediment": {
      "type": "database",
      "gradient": {"preset": "terrigenous", "layer_m": 1000.0}
    }
  }
}
```

`preset` is `none` (default, constant speed), `terrigenous` (1.3 1/s),
`siliceous` (0.9 1/s), `calcareous` (1.9 1/s) — the sea-floor gradients of
Hamilton (1979), J. Acoust. Soc. Am. 65(4):909–922 — or `custom` with
`value_s`. The speed rises from its value at the seabed over `layer_m`
(default 1000 m, the depth range of Hamilton's fits) and is constant below.
With a gradient the solver receives a new seabed profile whenever the seabed
depth moves into a new 20 m quantum along the slice, which adds one matrix
setup per profile over rough bathymetry.

## Real Ocean Data

The `RealOcean` class downloads:

1. **Temperature & salinity** from CMEMS (Copernicus Marine)
2. **Bathymetry** from GEBCO
3. **Sediment** from the APL-UW table

And converts to local UTM coordinates for simulation.

## SSP Mismatch

The `MismatchOcean` samples random SSP profiles from a precomputed
cache of CMEMS time series.  This creates environmental uncertainty
during training, making agents more robust to real-world conditions.

```mermaid
sequenceDiagram
    participant Agent
    participant MismatchOcean
    participant SSPSampler
    participant Cache

    Agent->>MismatchOcean: reset()
    MismatchOcean->>SSPSampler: sample()
    SSPSampler->>Cache: random profile
    Cache-->>SSPSampler: SSP column
    SSPSampler-->>MismatchOcean: perturbed SSP
    MismatchOcean-->>Agent: new episode with different SSP
```
