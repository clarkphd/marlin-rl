# Observation System

The observation module converts the raw environment state into the format
seen by the RL agent.

## Observation Types

```mermaid
classDiagram
    class ObservationBuilder {
        <<abstract>>
        +build_space() Space
        +observe(state) array
    }

    class FlatObservation {
        Concatenated 1-D vector
    }

    class DictObservation {
        Named dict of arrays
    }

    class ImageObservation {
        (C, H, W) multi-channel
    }

    ObservationBuilder <|-- FlatObservation
    ObservationBuilder <|-- DictObservation
    ObservationBuilder <|-- ImageObservation
```

### Flat (default)

A single normalised 1-D vector suitable for MLP policies.  Components:

| Component | Dimensions | Range |
|-----------|-----------|-------|
| Platform position (x, y, z) | 3 | [0, 1] |
| Platform orientation (heading; 2 with `heading_encoding: "sincos"`) | 1 | [0, 1] |
| Platform velocity | 1 | [0, 1] |
| Ocean bounds (x_min, x_max, y_min, y_max, z_max) | 5 | [0, 1] |
| Battery remaining | 1 | [0, 1] |
| History: position and SNR of the last `history_steps` steps | 4 × `history_steps` | [0, 1] |
| Bathymetry profile (optional) | 16 | [0, 1] |
| Sound-speed profile (optional) | 16 | [0, 1] |
| Current SNR (optional) | 1 | [0, 1] |

The optional components are switched on in `observation.components`
(`bathymetry`, `sound_speed_profile`, `snr`);
`history_steps` defaults to 2.

The true source position is never observed, in any representation. The
source enters the observation only through the SNR the platform receives.
The `source_bearing` component of releases before 3.1.4 gave the bearing to
the true source and has been removed; a config that sets it to `true` is
refused.

### Dict

A `gymnasium.spaces.Dict` observation where each component has its own
named key.  Useful for multi-input architectures.

### Image

A `(C, H, W)` tensor suitable for CNN policies:

| Channel | Content |
|---------|---------|
| 0 | Normalised bathymetry |
| 1 | Platform position (one-hot) |
| 2 | Received SNR at the positions still in the platform's history (normalised; 0 elsewhere) |

## Normalisation

All components are min–max normalised to [0, 1] using the fixed scenario
envelopes in `marlin.constants.NORM_BOUNDS`, `(lo, hi)` per key:

| Key | Envelope | Unit |
|-----|----------|------|
| `position_xy` | 0 to 50,000 | m |
| `position_z` | 0 to 11,000 | m |
| `orientation` | −π to π | rad (heading from atan2) |
| `velocity` | −10 to 10 | m/s |
| `battery` | 0 to 24 | h |
| `snr` | 0 to 30 | dB |
| `source_level` | 100 to 220 | dB re 1 µPa at 1 m |
| `frequency` | 10 to 10,000 | Hz |
| `sound_speed` | 1400 to 1600 | m/s |

```python
from marlin.constants import NORM_BOUNDS

for key, bound in NORM_BOUNDS.items():
    print(f"{key:<13} {bound.lo:>9.1f} to {bound.hi:>9.1f} {bound.unit}")
```

The envelopes are fixed rather than derived from each scenario so that an
input means the same thing in every curriculum stage; a 120 h battery
saturates the battery input at 1.0 until its last 24 h. Individual envelopes
can be overridden per run with `observation.norm_ranges`.

## Custom Components

To add a new observation component:

1. Add an extraction function in `observation/components.py`
2. Register it in the appropriate builder class
3. Update the Pydantic schema in `config/schema.py`
