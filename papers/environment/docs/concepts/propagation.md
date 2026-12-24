# Propagation Settings

MARLIN provides three propagation settings spanning about 300 times in
computational cost between the fastest and the slowest. Their names say what each can represent: a field that
does not change with range or bearing, or one that does.

| Setting | Config | What is solved, and when | Environment it can represent | Steps/s (single env, M4) |
|---|---|---|---|---|
| Spherical | `{"model": "spherical"}` | Nothing; analytic spreading loss per step | None (geometry only) | ~14,600 |
| Range-independent | `{"model": "pyram", "mode": "median"}` | One pyRAM field per episode at reset over the range-independent medium (median profile, flat seabed at the median domain depth, most common sediment class), reused at every bearing | One profile, one sediment class and a flat seabed; exact at every bearing | ~14,300 after a 0.024 s solve at 15 Hz |
| Range-dependent | `{"model": "pyram", "mode": "full"}` | A pyRAM solution along the current bearing at every step | Range-dependent profile, bathymetry and sediment along the path | 160 to 8 from 10 to 100 Hz on a 500 m column; 40 to 70 at 15 Hz on a 4.9 km column, rising as the range to the source falls |

Measured 10 Sep 2026 on an Apple M4 (single-threaded, 15 Hz; see
`experiments/paper_a/output/benchmark_cache.json`). Older documentation called
these settings *Cached* and *Full / Per-step*; the configuration values have
not changed.

## Spherical spreading

Fast geometric loss on the slant range, `PL = 20 log10(r_s)`.

- **Use case:** rapid prototyping, hyperparameter sweeps, curriculum pre-training

## Range-independent parabolic equation

Solves a full pyRAM propagation-loss field once per episode reset and reads it
by bilinear interpolation at each step. The field is solved along one bearing,
so it is exact only when the water column and seabed do not vary with range or
bearing (a single profile over a flat seabed). Fields are cached across
episodes and keyed on everything that determines them, so an unchanged
scenario resets in under a millisecond; a randomised source needs a new solve
each episode.

- **Reset cost:** 0.024 s at 15 Hz, 0.43 s at 200 Hz (benchmark domain)
- **Use case:** training with wave physics at near-analytic step cost

## Range-dependent parabolic equation

Re-solves the parabolic equation along the source–platform bearing at every
step, with the bathymetry and sound speed sampled along that path.

- **Use case:** the reference setting; training when range dependence matters

## Cost per episode in a randomised environment

The rate that matters for training is the rate per episode. With an episode of
`L` steps, a step rate `r` and a per-episode solve `t_reset`, one environment
copy sustains `L / (L/r + t_reset)` steps/s. For the ATL3 example task at 15 Hz
(field solve at reset 0.040 s on the 4.9 km column, Range-dependent step 16 ms):

| Setting | 240-step episodes | 865-step episodes |
|---|---|---|
| Spherical | ~14,600 steps/s | ~14,600 steps/s |
| Range-independent | ~4,200 steps/s | ~8,600 steps/s |
| Range-dependent | ~60 steps/s | ~60 steps/s |

A battery-length episode is 865 steps: the 120 h battery is drained by the
500 s step before each check, and the floating-point residue after 864 steps
leaves endurance for one more.

Training over a range of dates, with a different profile each episode, costs the
same: the Range-independent solve is paid once per episode whether or not the
profile changed, and the other two settings never reuse a field. Spherical and
Range-independent step at nearly the same rate because neither pays for
propagation at step time (a formula or a bilinear lookup, both microseconds);
the ~70 µs step is the environment itself. In a vectorised training loop the
copies step in lockstep, so a reset in any copy stalls the others; eight
Range-independent copies sustained 3.7 to 4.6 thousand steps/s in total on the
ATL3 task.

Memory (resident, single environment): about 340 MB for Spherical and
490 MB for the two pyRAM settings once built; Range-dependent settles to
about 280 MB while stepping because each solve releases its buffers.
