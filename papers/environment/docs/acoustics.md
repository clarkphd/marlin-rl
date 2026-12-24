# Acoustics Module

The acoustics module computes **transmission loss (PL)** between a source
and all points in the ocean.

## Architecture

```mermaid
classDiagram
    class PropagationBase {
        <<abstract>>
        +run(slice, freq) PLResult
    }

    class SphericalSpreading {
        PL = 20 log₁₀(r)
    }

    class PyRAMModel {
        Range-dependent parabolic equation
    }

    class CuPyRAMModel {
        GPU-accelerated PyRAM
    }

    class CachedPropagation {
        Precompute + interpolate
    }

    PropagationBase <|-- SphericalSpreading
    PropagationBase <|-- PyRAMModel
    PropagationBase <|-- CuPyRAMModel
    PropagationBase <|-- CachedPropagation
    CachedPropagation o-- PropagationBase : inner model
```

## Models

### Spherical Spreading

The simplest model — purely geometric:

$$\text{PL}(r) = 20 \log_{10}(r)$$

where $r$ is the slant range from source to receiver.

**When to use:** Quick testing, very long ranges where mode structure
is unimportant, or as a fallback when PyRAM fails.

### PyRAM (CPU)

The **Parabolic Equation RAM** model solves the parabolic approximation
to the Helmholtz equation in range-dependent environments.  It handles:

- Range-dependent bathymetry
- Depth-varying sound speed
- Lossy sediment layers

Grid resolution is set via wavelength multiples:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `dr_coeff` | 2.0 | Range step = dr_coeff × λ |
| `dz_coeff` | 0.125 | Depth step = dz_coeff × λ |

### CuPyRAM (GPU)

GPU-accelerated version of PyRAM using CuPy.  Falls back to CPU PyRAM
if CUDA is unavailable.

### Cached Propagation

For the **median** mode (the Range-independent setting): the medium is
reduced to its range-independent form — the domain's median sound speed
profile, a flat seabed at the median domain depth and the most common
sediment class — the inner model runs once per episode, the full PL field
is cached, and each step **interpolates** it at its own range and depth.

Per step this is about 300 times faster than re-solving with PyRAM at every
step (the `full` mode, the Range-dependent setting): about 14,300 against
50 steps/s at 15 Hz on one core.

```mermaid
sequenceDiagram
    participant Env
    participant Cached
    participant PyRAM

    Env->>Cached: precompute(ocean_slice, freq)
    Cached->>PyRAM: run(median_slice, freq)
    PyRAM-->>Cached: full PL grid
    Note over Cached: Cache stored

    loop Each step
        Env->>Cached: run(slice, freq)
        Cached-->>Env: interpolated PL
    end
```

## PL Result

Every propagation call returns a `PLResult` dataclass:

| Field | Type | Description |
|-------|------|-------------|
| `pl_grid` | (Nr, Nz) array | Full PL field |
| `pl_at_receiver` | float | PL at receiver position |
| `ranges` | (Nr,) array | Range axis (m) |
| `depths` | (Nz,) array | Depth axis (m) |
| `frequency` | float | Frequency (Hz) |
| `source_depth` | float | Source depth (m) |
| `receiver_depth` | float | Receiver depth (m) |
| `runtime_s` | float | Wall-clock time (s) |
| `model_name` | str | Which model was used |

## Verification

Three scripts under `experiments/paper_a/` check the solver and the numerics it is run with.

- **Port check.** The RAM reference case distributed with pyRAM (`tests/data/tl_ref_correct.line`) is reproduced to round-off, and Collins's Fortran RAM v1.5 reproduces it to 3 × 10⁻³ dB (`benchmark_fortran_ram.py`).
- **Exact references** (`verify_pe_reference.py`). pyRAM against solutions that are not parabolic equations: Lloyd's mirror (image solution), the Pekeris waveguide (normal modes and wavenumber integration) and a wavenumber-integration solution of the range-independent profile of each Paper A site. At a depth step of λ/32 with an 80-wavelength absorbing layer the agreement is 0.05–1.3 dB in the mean with identical contact ranges; at the environment's default λ/8 with a 20-wavelength layer it is 1–13 dB.
- **Range-dependent benchmark** (`experiments/paper_a/verification/pe_wedge.py`, `tests/test_wedge_benchmark.py`). The ASA benchmark wedge of Jensen and Ferla (1990) written as an ordinary configuration (`experiments/paper_a/verification/configs/asa_wedge.json`: `ocean.bathymetry.type = "slope"`, a constant profile, `ocean.sediment.type = "uniform"`) and solved through the environment's slice extraction and propagation call, against COUPLE07's coupled modes and Collins's RAM built from the OALIB sources. With a range step of λ/10 the mean difference from COUPLE07 is 0.15 dB (30 m receiver) and 0.30 dB (150 m); the default 2λ step gives 1.0 and 1.6 dB with 8–15 dB on the nulls, because 2λ is 120 m on a 2.86° slope.
- **Convergence sweep** (`fidelity_convergence.py`). Absorbing-layer width, depth step, range step and Padé count at 15 geometries of five sites.

Recommendations that follow: solve at `dz_coeff = 0.03125` (λ/32) wherever the loss is read at a receiver; set `lyrw = 80` when losses beyond about 145 dB are reported (the width changes nothing below 100 dB); use `dr_coeff` of a tenth on slopes of degrees rather than the gentle slopes of 1 km GEBCO grids. The training defaults (λ/8, 2λ, 20 wavelengths) are unchanged so that trained policies keep the field they were trained on.

## Detection Pipeline

```mermaid
graph LR
    SL[Source Level] --> SNR
    PL[Transmission Loss] --> SNR
    NL[Noise Level] --> SNR
    SNR[SNR = SL - PL - NL] --> DET{Detection?}
    DET -->|Threshold| BINARY[Yes/No]
    DET -->|Sigmoid| PROB[Probability]
```
