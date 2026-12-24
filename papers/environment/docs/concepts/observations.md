# Observation Space

MARLIN supports three observation modes to accommodate different agent architectures.

## Flat vector

Concatenates all sensor and environmental information into a single vector.
Suitable for MLP-based policies.

```json
{"observation": {"type": "flat", "normalize": true}}
```

Components (configurable):

- Platform location (x, y, z)
- Platform orientation and velocity
- SNR history (rolling window)
- Ocean bounds
- Bathymetry samples (optional)

## Dictionary

Organises observations into separate keys for modular feature processing.

```json
{"observation": {"type": "dict"}}
```

## Image tensor

Stacks spatial fields into multi-channel grids for convolutional architectures.

```json
{"observation": {"type": "image"}}
```

A `(3, 64, 64)` array: channel 0 the normalised bathymetry, channel 1 the
platform's grid cell, channel 2 the source's grid cell. The grid size is
fixed in `ImageObservation`; there is no `resolution` key.
