# Noise and Detection

## Noise models

### Constant noise

Fixed noise floor across the domain.

```json
{"noise": {"model": "constant", "level_db": 90.0}}
```

### Wenz curves

Frequency-dependent ambient noise from the four-source parametric fit to the
Wenz (1962) deep-water spectra given by Stojanovic and Preisig (2009) after
Coates (1989): turbulence, shipping, wind and thermal terms summed in power.
The configuration gives the shipping density as an index 1 (remote) to 7
(heavy) and the sea state as a Beaufort number 0 to 9; the model maps them
to the fit's shipping activity in [0, 1] and to the mid-range wind speed of
the Beaufort number.

```json
{"noise": {"model": "wenz", "shipping": 4, "sea_state": 3, "frequency_hz": 100.0}}
```

`WenzNoise.band_levels()` returns every term and the total in
dB re 1 µPa²/Hz; `wenz_jitter_std_db` adds a Gaussian perturbation per
sample and `temporal_correlation` makes successive samples an AR(1) process.
