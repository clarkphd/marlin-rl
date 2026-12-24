# SSP Mismatch

Sound speed profile (SSP) mismatch occurs when the SSP used during
training differs from the SSP encountered at deployment time. This is a
key challenge for sim-to-real transfer in underwater acoustics.

## The problem

- Training SSP is typically a seasonal climatology or single snapshot
- Operational SSP varies with weather, season, mesoscale eddies
- Mismatch changes refraction patterns, shadow zones, convergence zones
- Policies trained on one SSP may fail when the acoustic environment shifts

## MARLIN's approach

The `marlin.ocean.mismatch` module provides tools for:

- Generating perturbed SSPs from a base profile
- Quantifying mismatch severity (RMS sound speed deviation)
- Domain randomisation over SSP ensembles during training
