# Ocean Models

MARLIN supports two ocean configuration modes:

## Idealised ocean

User-defined synthetic environment with configurable:

- Domain size (x, y, z)
- Sound speed: constant or Munk profile (`sound_speed.type` is `constant` or `munk`)
- Bathymetry: `flat`, `slope` or `seamount`, with optional roughness (`bathymetry.noise`)
- Sediment: uniform geoacoustic parameters (optionally with a sound-speed gradient below the seabed)

```json
{
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 40.0, "y_km": 40.0, "z_m": 700.0},
        "sound_speed": {"type": "constant", "value": 1500.0},
        "bathymetry": {"type": "flat", "depth_m": 500.0}
    }
}
```

## Real ocean

A geographic bounding box and a date trigger ingestion of:

- **CMEMS** temperature and salinity fields, converted to sound speed with
  the Mackenzie equation
- **GEBCO** 15 arc-second bathymetry when `gebco_path` names a GEBCO file;
  otherwise the `bathymetry` block gives a flat seabed
- **NAVOCEANO BST2.0** sediment classes (23 HFEVA classes)

```json
{
    "ocean": {
        "type": "real",
        "region": {"lat_min": 48.0, "lat_max": 49.0, "lon_min": -10.5, "lon_max": -9.5},
        "time": {"year": 2024, "month": 1, "day": 15},
        "gebco_path": "/Users/you/data/GEBCO_2024_sub_ice_topo.nc",
        "max_depth_m": null
    }
}
```

The domain size follows from `region`. `time.hour` is accepted but the daily
CMEMS download does not use it. `max_depth_m` cuts the vertical grid at a
shallow site so the PE solve does not extend to the full CMEMS depth.
`type: "mismatch"` adds the `ssp_mismatch` block (see
[SSP mismatch](ssp-mismatch.md)).

See the [Data Setup Guide](../DATA_SETUP.md) for downloading required datasets.
