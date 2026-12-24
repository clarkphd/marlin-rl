# Every setting of a scenario file

This page is made from the code by `python tools/list_settings.py`; edit the code, not this
page. The [README](../README.md#change-a-scenario) shows a whole scenario file and how to change it.

* A part is written `{"type": "name", "setting": value}`. A setting that is left out keeps the
  default listed here; one marked **required** has none.
* A setting that a part does not have is refused, with its name.
* Units are in the names: `_m` metres, `_km` kilometres, `_s` seconds, `_h` hours, `_m_s` metres
  per second, `_deg` degrees, `_hz` hertz, `_db` decibels. Depth is positive downwards.
* A key that starts with an underscore, such as `_description`, is a comment.
* File paths are relative to the folder in which you run the command.

## The file

| Setting | Default | Meaning |
|---|---|---|
| `time_step_s` | `60.0` | Time between two decisions |
| `confine` | `true` | Keep platforms inside the domain |
| `frame` | none | Box of a real site, in degrees: `lon_min`, `lat_min`, `lon_max`, `lat_max` |
| `ocean` | `{"type": "idealised"}` | The water and the seabed: see [Ocean](#ocean) |
| `sound_speed_profiles` | `[]` | Profiles to draw from, one per episode; batched environment only |
| `current` | none | A [current](#current), or `east` and `north` with the names of two data layers |
| `wind` | `{"type": "calm"}` | See [Wind](#wind) |
| `layers` | `{}` | Named maps read from files: see [Data layer](#data-layer) |
| `propagation` | `{"model": {"type": "spherical"}, "mode": "per_path"}` | How sound travels: see [Propagation](#propagation) |
| `noise` | `{"type": "constant", "level_db": 90.0}` | Ambient noise: see [Noise](#noise) |
| `network` | none | How platforms exchange messages; leave out for none: see [Network](#network) |
| `platforms` | **required** | List of everything that is in the water: see [Platform](#platform) |
| `task` | `{"type": "search"}` | The aim, the reward and the observation: see [Task](#task) |

## Platform

| Setting | Default | Meaning |
|---|---|---|
| `id` | **required** | Name of the platform |
| `roles` | `[]` | What it is to the task, such as `target` or `searcher` |
| `placement` | **required** | Where it starts: see [Placement](#placement) |
| `dynamics` | `{"type": "fixed"}` | How it moves: see [Dynamics](#dynamics) |
| `navigator` | `{"type": "perfect"}` | How well it knows where it is: see [Navigator](#navigator) |
| `actions` | none | What a policy can choose; without it, no policy steers it: see [Actions](#actions) |
| `behaviour` | `{"type": "hold"}` | What a platform without a policy does: see [Behaviour](#behaviour) |
| `sensors` | `{}` | Named sensors: see [Sensor](#sensor) |
| `tones` | `[]` | List of tones it radiates: see [Tone](#tone) |
| `modem` | none | Its acoustic modem: see [Modem](#modem) |
| `estimators` | `{}` | Named trackers on board: see [Tracker](#tracker) |
| `report_sensor` | none | Sensor whose measurements it sends to the others |
| `report_interval` | `1` | Steps between reports; 0 lets the policy choose when to send |
| `report_phase` | `0` | Step of the first report |
| `relays` | `false` | Pass on the newest report heard from every other platform |
| `target_strength_db` | none | Target strength |
| `magnetic_moment_a_m2` | none | Magnetic moment, three components |
| `endurance_h` | none | Hours until its battery is empty |

## Tone

A narrowband line a platform radiates (dB re 1 uPa at 1 m).

With `level_spread_db` the level of each episode is drawn uniformly
within that many decibels either side of `level_db`.

| Setting | Default |
|---|---|
| `frequency_hz` | **required** |
| `level_db` | **required** |
| `level_spread_db` | `0.0` |

## Modem

Link parameters of an acoustic modem.

Defaults are typical of a mid-frequency modem for ranges of a few
kilometres (compare the WHOI Micro-Modem: Freitag et al., Proc.
OCEANS 2005): binary frequency-shift keying without error correction.

`alphabet` orthogonal signals carry `log2(alphabet)` bits each, and
the receiver needs no phase reference. With `codeword_symbols` above
zero, a block code corrects up to `code_corrects` wrong symbols of
`code_symbol_bits` bits in each codeword, which carries
`code_data_bits` of the message; the last codeword is shortened.

| Setting | Default |
|---|---|
| `frequency_hz` | `12000.0` |
| `source_level_db` | `180.0` |
| `bandwidth_hz` | `4000.0` |
| `bit_rate_bps` | `200.0` |
| `max_packet_bits` | `2048` |
| `transmits` | `true` |
| `receives` | `true` |
| `key` | `""` |
| `security_bits` | `0` |
| `alphabet` | `2` |
| `code_symbol_bits` | `1` |
| `codeword_symbols` | `0` |
| `code_data_bits` | `0` |
| `code_corrects` | `0` |
| `preamble_s` | `0.0` |
| `frame_bits` | `[]` |

## Propagation

Goes in `propagation`: a `model`, and a `mode` that says how
often it is solved. The other settings depend on the mode.

### `"mode": "per_path"`

Solve the section between transmitter and receiver on every request.

| Setting | Default |
|---|---|
| `spacing_m` | `10.0` |
| `absorption` | `"none"` |

### `"mode": "range_independent"`

One solve per source depth and frequency over a range-independent ocean.

The field depends only on range and depth, so it serves every bearing
and every transmitter at that depth: with several platforms and sources
the number of solves does not grow with the number of pairs. Fields are
kept until the ocean's `version` changes.

| Setting | Default |
|---|---|
| `spacing_m` | `10.0` |
| `depth_tolerance_m` | `1.0` |
| `max_fields` | `16` |
| `absorption` | `"none"` |

## Propagation model

Goes in `model` of `propagation` or of a network.

### `band_field`

Loss averaged over `bandwidth_hz` about the frequency asked for.

`bind` gives it the ocean; the network does this. The table is worked
out once (some minutes for deep water at a kilohertz) and kept in the
cache directory (`MARLIN_CACHE`, or `~/.cache/marlin`) under a name
drawn from everything it depends on. `deepest_m` limits the rows where
no platform goes deep; depths below it read the last row.

| Setting | Default |
|---|---|
| `bandwidth_hz` | `100.0` |
| `frequencies` | `9` |
| `range_step_m` | `100.0` |
| `deepest_m` | `11000.0` |
| `points_per_wavelength` | `20.0` |

### `geometric`

Spherical spreading out to `transition_m`, then `beyond_db_per_decade`.

    PL = 20 log10(r)                                  r <= r_t
    PL = 20 log10(r_t) + k log10(r / r_t) + a (r - r_t)   r > r_t

with `k = 10` for cylindrical spreading in a duct or over a shelf
(Urick, Principles of Underwater Sound, 1983, ch. 6) and `a` an
attenuation in dB/km for boundary losses. It is a cheap stand-in for a
full model, for example inside a tracker.

| Setting | Default |
|---|---|
| `transition_m` | `1000.0` |
| `beyond_db_per_decade` | `10.0` |
| `attenuation_db_per_km` | `0.0` |

### `ram`

RAM parabolic equation model.

Grid steps are given in wavelengths at `reference_speed_m_s`: the
defaults are a range step of two wavelengths and a depth step of an
eighth of a wavelength, with eight Padé terms. `absorbing_layer_wavelengths`
sets the thickness of the absorbing layer under the seabed (PyRAM's own
default when `None`).

| Setting | Default |
|---|---|
| `range_step_wavelengths` | `2.0` |
| `depth_step_wavelengths` | `0.125` |
| `range_decimation` | `1` |
| `depth_decimation` | `1` |
| `pade_terms` | `8` |
| `reference_speed_m_s` | `1500.0` |
| `absorbing_layer_wavelengths` | none |

### `spherical`

Spherical spreading, 20 log10 of the slant range; the ocean has no effect on it.

No settings.

### `wavenumber`

Wavenumber integration on a regular grid of receiver depths and ranges.

| Setting | Default |
|---|---|
| `range_step_m` | `50.0` |
| `depth_step_m` | `25.0` |
| `points_per_wavelength` | `20.0` |

## Ocean

Goes in `ocean`.

### `gridded`

A real site: a bathymetry grid and a set of sound speed profiles.

`bathymetry` names a NetCDF file of seabed elevation on longitude and
latitude (GEBCO's layout: variable `elevation`, metres, positive up).
The domain is the scenario's `frame`; without one it is the extent of
the file.

`sound_speed` names an `.npz` file with `depths` (Nz) and
`profiles` (Np, Nz), for example one profile per date from a
reanalysis. `profile` chooses what an episode sees: `"random"`
draws one of them at every reset, `"median"` uses their point-wise
median, and an integer picks one. The profile is the same across the
domain; below the last valid level it is held constant.

| Setting | Default |
|---|---|
| `bathymetry` | **required** |
| `sound_speed` | **required** |
| `profile` | `"random"` |
| `vertical_spacing_m` | `5.0` |
| `max_depth_m` | none |
| `elevation_variable` | `"elevation"` |
| `seabed` | none |
| `current` | none |

### `idealised`

One sound speed profile everywhere, over a flat or sloping seabed.

`bathymetry` is `{"type": "flat", "depth_m": ...}` or
`{"type": "slope", "depth_m": ..., "slope_deg": ..., "direction_deg": ...}`
where `depth_m` is the depth at the domain centre and the seabed
deepens in `direction_deg`.

| Setting | Default |
|---|---|
| `x_km` | `40.0` |
| `y_km` | `40.0` |
| `z_m` | `4000.0` |
| `vertical_spacing_m` | `10.0` |
| `sound_speed` | `"munk"` |
| `bathymetry` | none |
| `seabed` | none |
| `current` | none |

## Current

Goes in `current`, or `current` inside the ocean.

### `none`

Still water.

No settings.

### `sheared`

A surface current that decays exponentially with depth.

`scale_depth_m` is the depth at which the speed has fallen to 1/e of
its surface value. An optional rotation with depth gives an Ekman-like
spiral (`turn_deg_per_scale` degrees per scale depth).

| Setting | Default |
|---|---|
| `east_m_s` | `0.0` |
| `north_m_s` | `0.0` |
| `scale_depth_m` | `100.0` |
| `turn_deg_per_scale` | `0.0` |

### `tidal`

A rectilinear tidal stream, sinusoidal in time, on a steady current.

| Setting | Default |
|---|---|
| `amplitude_m_s` | `0.5` |
| `direction_deg` | `0.0` |
| `period_h` | `12.42` |
| `phase_deg` | `0.0` |
| `mean_east_m_s` | `0.0` |
| `mean_north_m_s` | `0.0` |

### `uniform`

The same horizontal current everywhere.

| Setting | Default |
|---|---|
| `east_m_s` | `0.0` |
| `north_m_s` | `0.0` |

## Wind

Goes in `wind`.

### `calm`

No wind.

No settings.

### `log_law`

Neutral surface-layer shear, `U(h) = (u* / k) ln(h / z0)`.

Defined by the 10 m speed and the roughness length `z0` (about
0.0002 m for open sea; WMO Guide to Instruments, No. 8).

| Setting | Default |
|---|---|
| `speed_10m_m_s` | `5.0` |
| `direction_deg` | `0.0` |
| `roughness_length_m` | `0.0002` |

### `power_law`

Wind shear by the power law `U(h) = U10 (h / 10)^alpha`.

`alpha` = 0.11 is the usual value over open sea (Hsu, Meindl and
Gilhousen, J. Appl. Meteorol. 33, 1994). `veer_deg_per_km` turns the
wind direction with height. Below `minimum_height_m` the speed is
held at its value there.

| Setting | Default |
|---|---|
| `speed_10m_m_s` | `5.0` |
| `direction_deg` | `0.0` |
| `alpha` | `0.11` |
| `veer_deg_per_km` | `0.0` |
| `minimum_height_m` | `1.0` |

## Data layer

Goes in `layers`, each under a name of your choice.

### `constant`

The same value everywhere.

| Setting | Default |
|---|---|
| `value` | **required** |
| `units` | `""` |
| `source` | `""` |

### `csv`

A `PointLayer` from a CSV file with one observation per row.

| Setting | Default |
|---|---|
| `path` | **required** |
| `value` | **required** |
| `lon` | `"longitude"` |
| `lat` | `"latitude"` |
| `depth` | none |
| `units` | `""` |

### `file`

A `GridLayer` from one variable of a NetCDF or Zarr dataset.

The dataset is cut to the frame (with a one-cell border) before it is
read. `start_time` (ISO 8601) is the instant that episode time 0
refers to; it defaults to the first time in the file. `scale`
multiplies the values, for unit conversion.

| Setting | Default |
|---|---|
| `path` | **required** |
| `variable` | **required** |
| `start_time` | none |
| `lon` | none |
| `lat` | none |
| `depth` | none |
| `time` | none |
| `scale` | `1.0` |
| `units` | none |

### `grid`

Values on a regular grid, interpolated linearly.

`values` has one axis per coordinate given, in the order x, y, depth,
time: `(Nx, Ny)`, `(Nx, Ny, Nz)`, `(Nx, Ny, Nt)` (pass
`depths_m=None`) or `(Nx, Ny, Nz, Nt)`. Outside the grid the
nearest edge value is used. Missing values (NaN, as on land) are
filled from the nearest valid cell in the horizontal.

| Setting | Default |
|---|---|
| `x_m` | **required** |
| `y_m` | **required** |
| `values` | **required** |
| `depths_m` | none |
| `times_s` | none |
| `units` | `""` |
| `source` | `""` |

### `points`

Scattered observations, interpolated by inverse-distance weighting.

`positions_m` is `(N, 2)` or `(N, 3)`. The value at a point is
the weighted mean of the `neighbours` nearest observations with
weights `1 / distance^power`; beyond `max_distance_m` from every
observation the layer returns `fill`.

| Setting | Default |
|---|---|
| `positions_m` | **required** |
| `values` | **required** |
| `neighbours` | `4` |
| `power` | `2.0` |
| `max_distance_m` | none |
| `fill` | `0.0` |
| `units` | `""` |
| `source` | `""` |

## Noise

Goes in `noise`.

### `constant`

The same level everywhere, with optional Gaussian fluctuation.

| Setting | Default |
|---|---|
| `level_db` | `90.0` |
| `std_db` | `0.0` |

### `layers`

Noise read from predicted noise maps held as data layers.

`bands` maps a frequency in hertz to the name of a layer of noise
spectrum level (dB re 1 uPa2/Hz) at that frequency, for example the
output of a shipping or wind noise model, or a measured soundscape.
Between the listed frequencies the level is interpolated linearly in
log frequency; outside them the nearest band is used. A band may also
hold band levels: give `bandwidth_hz` for the maps and the model
converts to spectrum level.

| Setting | Default |
|---|---|
| `bands` | **required** |
| `bandwidth_hz` | `1.0` |
| `std_db` | `0.0` |

### `sum`

The power sum of several noise models.

Use it to build a soundscape from parts: wind and shipping from
`wenz`, a predicted shipping map from `layers`, a biological
chorus, rain. Each entry of `parts` is a noise model specification.

| Setting | Default |
|---|---|
| `parts` | **required** |

### `wenz`

Ambient noise from turbulence, shipping, wind and thermal agitation.

The four-term fit to the Wenz curves (G. M. Wenz, J. Acoust. Soc. Am.
34, 1962) in the form given by R. Coates, Underwater Acoustic Systems
(1989), with f in kHz, shipping activity s from 0 to 1 and wind speed w
in m/s at 10 m. The wind speed is read from the world's wind field at
the receiver, so noise follows the weather.

| Setting | Default |
|---|---|
| `shipping` | `0.5` |
| `std_db` | `0.0` |

## Placement

Goes in `placement` of a platform.

### `fixed`

Every episode starts at `position_m`, `[x, y, depth]`, facing `heading_deg`.

| Setting | Default |
|---|---|
| `position_m` | **required** |
| `heading_deg` | `0.0` |

### `random`

Uniform in the horizontal, inside a margin from the domain edge.

`depth_m` is the start depth, or a `[shallowest, deepest]` pair from
which each episode's depth is drawn; where the water is too shallow for it
the platform starts at `shallow_fraction` of the local water depth.
`min_separation_m` maps the ids of earlier platforms to the smallest
allowed horizontal distance from each; `min_separation_fraction` adds
a floor of that fraction of the shorter domain side;
`max_separation_m` maps ids to the largest allowed distance, for
training that starts close and moves out. Positions are
redrawn (up to `attempts` times) until they satisfy both and lie in
water.

| Setting | Default |
|---|---|
| `depth_m` | `100.0` |
| `shallow_fraction` | `0.5` |
| `margin_fraction` | `0.05` |
| `min_separation_m` | none |
| `min_separation_fraction` | `0.0` |
| `max_separation_m` | none |
| `random_heading` | `false` |
| `attempts` | `100` |

## Dynamics

Goes in `dynamics` of a platform.

### `drifter`

No propulsion: the platform goes where the current and wind take it.

| Setting | Default |
|---|---|
| `medium` | `"surface"` |
| `leeway` | `0.03` |

### `fixed`

A platform that does not move: a moored buoy or a bottomed source.

| Setting | Default |
|---|---|
| `medium` | `"water"` |

### `glider`

A buoyancy-driven glider: a sawtooth between two depths.

The glider sinks and rises at `vertical_speed_m_s` along a path
`glide_angle_deg` from the horizontal, turning round at `min_depth_m`
and `max_depth_m` (or 20 m above the seabed, whichever is shallower).
Only the heading is commanded. Typical values from Rudnick et al.,
Mar. Technol. Soc. J. 38, 2004.

| Setting | Default |
|---|---|
| `vertical_speed_m_s` | `0.1` |
| `glide_angle_deg` | `25.0` |
| `min_depth_m` | `5.0` |
| `max_depth_m` | `1000.0` |
| `max_turn_rate_deg_s` | `1.0` |
| `seabed_clearance_m` | `20.0` |
| `substep_s` | `10.0` |

### `ideal`

The commanded heading and pitch take effect at once, at constant speed.

The simplest model: one straight leg per decision step. It ignores how
long a vehicle takes to turn, so it suits long decision steps.

| Setting | Default |
|---|---|
| `speed_m_s` | `1.0` |
| `medium` | `"water"` |
| `leeway` | `0.0` |

### `kinematic`

A vehicle with limited turn rate, pitch and acceleration.

Heading, pitch and speed move towards their set-points at bounded
rates, integrated in sub-steps of `substep_s` with the drift sampled
at each. With a `depth_m` command the vehicle pitches towards the
depth and levels off on reaching it. The same model serves underwater
vehicles, surface vessels (`medium="surface"`) and aircraft
(`medium="air"`, where a `depth_m` command of -500 means 500 m
altitude).

| Setting | Default |
|---|---|
| `cruise_speed_m_s` | `1.5` |
| `min_speed_m_s` | `0.0` |
| `max_speed_m_s` | `2.5` |
| `acceleration_m_s2` | `0.05` |
| `max_turn_rate_deg_s` | `3.0` |
| `max_pitch_deg` | `20.0` |
| `max_pitch_rate_deg_s` | `2.0` |
| `medium` | `"water"` |
| `leeway` | `0.0` |
| `substep_s` | `5.0` |

## Actions

Goes in `actions` of a platform.

### `heading`

`n_headings` compass headings, equally spaced from east.

| Setting | Default |
|---|---|
| `n_headings` | `16` |

### `heading_dive`

Each heading combined with level flight, a dive or a climb.

`n_headings * (1 + 2 * len(dive_angles_deg))` actions, ordered by
heading and, within a heading, level, then dives by rising angle, then
climbs by rising angle. The defaults give the 112 actions of the
MARLIN search task.

| Setting | Default |
|---|---|
| `n_headings` | `16` |
| `dive_angles_deg` | `[3.0, 6.0, 9.0]` |

### `setpoint`

Continuous set-points in [-1, 1]: heading, then depth and speed if enabled.

Heading maps to (-pi, pi]. Depth maps to `depth_range_m` and speed to
`speed_range_m_s`; leave either as `None` to drop it from the action.

| Setting | Default |
|---|---|
| `depth_range_m` | none |
| `speed_range_m_s` | none |

### `turn`

Turn relative to the current heading: `turns_deg` picks the options.

| Setting | Default |
|---|---|
| `turns_deg` | `[-30.0, 0.0, 30.0]` |

## Navigator

Goes in `navigator` of a platform.

### `dead_reckoning`

Dead reckoning from a compass, a speed sensor and a pressure sensor.

Error sources, each drawn afresh every episode or step:

* compass: a constant bias (`heading_bias_std_deg`) plus a random
  walk (`heading_walk_deg_per_sqrt_h`), as in a gyrocompass or a
  MEMS inertial unit;
* speed: a constant scale error (`speed_scale_std`) plus white noise
  on each step's distance (`speed_noise_m_s`);
* drift: without bottom lock the speed sensor measures speed through
  the water, so the current (and wind leeway) is missed entirely. A
  Doppler velocity log holds bottom lock within
  `bottom_lock_range_m` of the seabed and then measures velocity
  over the ground; set it to 0 for a vehicle with no such log;
* depth: pressure gives depth directly (`depth_noise_m`), so depth
  error does not grow.

A satellite fix replaces the horizontal estimate whenever the platform
is shallower than `surface_fix_depth_m` (`gps_sigma_m` accuracy).
Set `surface_fix_depth_m` negative for a platform with no receiver.

| Setting | Default |
|---|---|
| `heading_bias_std_deg` | `1.0` |
| `heading_walk_deg_per_sqrt_h` | `0.5` |
| `speed_scale_std` | `0.01` |
| `speed_noise_m_s` | `0.01` |
| `bottom_lock_range_m` | `0.0` |
| `depth_noise_m` | `0.1` |
| `surface_fix_depth_m` | `0.5` |
| `gps_sigma_m` | `5.0` |
| `initial_sigma_m` | `0.0` |

### `perfect`

The estimate equals the truth.

No settings.

## Behaviour

Goes in `behaviour` of a platform.

### `hold`

Keep the present heading, depth and speed.

No settings.

### `transit`

Steer a straight course, turning back at the edge of the domain.

The course is `heading_deg`, or drawn at random each episode when it
is `None`.

| Setting | Default |
|---|---|
| `heading_deg` | none |
| `speed_m_s` | none |

### `waypoints`

Visit `points_m` (`[x, y]` or `[x, y, z]`) in order, then repeat.

| Setting | Default |
|---|---|
| `points_m` | **required** |
| `arrival_radius_m` | `100.0` |

## Sensor

Goes in `sensors` of a platform, each under a name of your choice.

### `passive_sonar`

An omnidirectional narrowband receiver.

For every tone in `band_hz` radiated by another platform the sonar
equation gives `SNR = SL - PL - NL + AG`, with NL the noise spectrum
level plus `10 log10(bandwidth_hz)`, and the detector decides.
`snr_noise_db` adds Gaussian measurement error to each SNR.

| Setting | Default |
|---|---|
| `detector` | `"threshold"` |
| `band_hz` | none |
| `array_gain_db` | `0.0` |
| `snr_noise_db` | `0.0` |
| `bandwidth_hz` | `1.0` |

## Detector

Goes in `detector` of a sensor.

### `energy`

Square-law detector integrating `BT` independent samples.

Gaussian approximation in the small-signal regime:
`Pd = Q(Q^-1(Pfa) - sqrt(BT) S/N)` with S/N the in-band power ratio
(McDonough and Whalen, Detection of Signals in Noise, 2nd ed., 1995,
ch. 9; Urick 1983, ch. 12).

| Setting | Default |
|---|---|
| `false_alarm_probability` | `0.0001` |
| `time_bandwidth` | `1.0` |

### `sigmoid`

Logistic detection probability, 0.5 at `threshold_db`.

| Setting | Default |
|---|---|
| `threshold_db` | `10.0` |
| `slope_per_db` | `1.0` |

### `threshold`

Detects whenever the signal-to-noise ratio exceeds the threshold.

| Setting | Default |
|---|---|
| `threshold_db` | `10.0` |

## Network

Goes in `network`.

### `acoustic`

Broadcast acoustic links between modems.

For each receiver with a modem the link budget is

    SNR = SL - PL(f) - [NL(f) + 10 log10(B)]

with PL from the world's propagation service at the modem frequency
(include absorption there: it dominates at modem frequencies) and NL
from the world's noise model. `Modem.success` turns that ratio into
the chance that a packet is read: for the default modem the bit error
rate of noncoherent binary FSK, `0.5 exp(-Eb/N0 / 2)` with
`Eb/N0 = SNR * B / R` (Proakis and Salehi, Digital Communications,
5th ed., 2008, sec. 4.5), and every bit has to arrive.

A platform whose modem does not transmit stays silent; one whose modem
does not receive hears nothing. A packet made with another key arrives
and cannot be read, but still collides with others.

A packet reaches its receiver after the acoustic travel time and
occupies it for its duration. Modems are half-duplex and
single-channel: two packets that overlap at a receiver are both lost,
and a platform cannot receive while it transmits. Positions are taken
at the time of sending.

`fading` is `"none"` (the signal holds its mean level) or
`"rayleigh"`: the sum of many paths with independent random phases
has an exponentially distributed intensity about its mean (I. Dyer, J.
Acoust. Soc. Am. 48, 337-345, 1970). One draw is made for each packet
and receiver, with no credit for diversity across the band or for
error correction.

| Setting | Default |
|---|---|
| `collisions` | `true` |
| `model` | none |
| `absorption` | `"none"` |
| `range_sigma_m` | none |
| `range_sigma_fraction` | `0.001` |
| `fading` | `"none"` |

### `perfect`

Every message reaches every other platform at the next step.

No settings.

## Tracker

Goes in `estimators` of a platform, each under a name of your choice.

### `particle`

Sequential Monte Carlo estimate of a source's position.

Each particle is a hypothesis `[x, y, z, source level]`. For a
measurement taken at an (estimated) receiver position the filter
predicts the signal-to-noise ratio each particle would give,

    SNR = SL - PL(particle, receiver) - noise,

using its own propagation `model` (which need not be the one the
world uses) and weights the particles by how well that matches:

* a detection contributes a Gaussian likelihood of the measured SNR
  with standard deviation `snr_sigma_db`;
* a step without a detection contributes the probability that the SNR
  was below `detection_threshold_db`, so silence also carries
  information: it empties the region where the source would be heard.

Between measurements the particles diffuse as a random walk
(`process_noise_m_per_sqrt_s`), which lets the filter follow a moving
source. When the effective sample size falls below
`resample_fraction` of the particles they are resampled
systematically and jittered (Arulampalam et al., IEEE Trans. Signal
Process. 50, 2002).

With `max_speed_m_s` above zero each particle also carries a velocity,
drawn with a speed up to that value on any course, moves with it between
measurements and turns back at the edge of the domain; the tracker then
follows a source on a steady course.

`model` is a closed-form propagation model, or `"world"` to predict
with the world's own propagation (range-independent fields included).
The noise level is the one the reporting sonar measured, unless
`noise_level_db` fixes it.

A cloud that has collapsed onto a wrong place cannot leave it: every
particle then fits badly by about the same amount, and weighting changes
nothing. With `restart_evidence` above one the filter tests for this.
At each measurement it compares the probability of the reading under
its belief with the probability under the prior, and accumulates the
logarithm of their ratio, held at zero or above (Page's cumulative sum
test, Biometrika 41, 1954). When the evidence that the belief is worse
than knowing nothing reaches `restart_evidence` to one, the particles
are drawn again from the prior.

The prior is uniform over the domain and over `depth_prior_m`, and
Gaussian in source level about `source_level_db` with standard
deviation `source_level_sigma_db` (0 when the level is known).

| Setting | Default |
|---|---|
| `n_particles` | `2000` |
| `source_level_db` | `190.0` |
| `source_level_sigma_db` | `0.0` |
| `noise_level_db` | none |
| `snr_sigma_db` | `3.0` |
| `detection_threshold_db` | `10.0` |
| `depth_prior_m` | `[0.0, 1000.0]` |
| `process_noise_m_per_sqrt_s` | `0.0` |
| `resample_fraction` | `0.5` |
| `roughening_m` | `50.0` |
| `model` | `"spherical"` |
| `absorption` | `"none"` |
| `max_speed_m_s` | `0.0` |
| `velocity_roughening_m_s` | `0.05` |
| `reciprocal` | `true` |
| `roughening_fraction` | `0.0` |
| `restart_evidence` | `0.0` |

### `policy_estimate`

Holds the target position the policy last gave.

No filter runs on board: the policy must work out where the target is
from what its vehicle senses and receives, and say so through its
action. Until it does, the estimate is the centre of the domain.

No settings.

## Task

Goes in `task`.

### `localise`

Agents are scored on how well their trackers place the target.

Each agent carries an estimator named `estimator`. The event
`localised` fires for an agent when its estimate is within
`error_tolerance_m` of the target and its belief has tightened to a
spread below `spread_tolerance_m`; when that has held for
`hold_steps` consecutive steps for every agent the episode ends in
success and the event `success` fires once for every agent. There is
no reward for approaching the target; add the
`standoff` term to charge for it.

| Setting | Default |
|---|---|
| `observation` | `[{"type": "position"}, {"type": "heading", "encoding": "sincos"}, {"type": "snr"}, {"type": "estimate"}, {"type": "reports", "count": 1}, {"type": "history", "steps": 8}]` |
| `reward` | `[{"type": "localisation_gain", "scale_m": 1000.0}, {"type": "event", "name": "success", "value": 10.0}, {"type": "step", "value": -0.05}]` |
| `shared_reward` | `false` |
| `agent_role` | `"searcher"` |
| `sonar` | `"sonar"` |
| `max_steps` | none |
| `history_length` | `64` |
| `error_tolerance_m` | `500.0` |
| `spread_tolerance_m` | `1000.0` |
| `hold_steps` | `5` |
| `estimator` | `"tracker"` |
| `target_role` | `"target"` |
| `arrival_radius_m` | none |

### `localise_many`

Find how many sources there are and where each one is.

The sonar watches the lines `lines_hz`. Each source sounds on one of
them and is present in an episode with probability
`presence_probability`; a line may have no source at all. On every
line, at every step, the sonar raises a false detection with
probability `false_alarm_probability`. Each agent keeps one tracker
per line that also weighs whether a source exists there, and declares
a track where that probability passes one half.

The error is the optimal sub-pattern assignment distance of Schuhmacher,
Vo and Vo (IEEE Trans. Signal Process. 56, 2008) of order 1 between the
declared tracks and the sources present: tracks and sources are paired
to give the smallest total distance, each distance is capped at
`cutoff_m`, each missing or surplus track costs `cutoff_m`, and the
total is divided by the larger of the two counts. It falls only when
both the number of tracks and their positions are right.

Runs on the batched environment.

| Setting | Default |
|---|---|
| `observation` | `[{"type": "position"}, {"type": "heading", "encoding": "sincos"}, {"type": "snr"}, {"type": "estimate"}, {"type": "reports", "count": 1}, {"type": "history", "steps": 8}]` |
| `reward` | `[{"type": "localisation_gain", "scale_m": 1000.0}, {"type": "event", "name": "success", "value": 10.0}, {"type": "step", "value": -0.05}]` |
| `shared_reward` | `false` |
| `agent_role` | `"searcher"` |
| `sonar` | `"sonar"` |
| `max_steps` | none |
| `history_length` | `64` |
| `error_tolerance_m` | `500.0` |
| `spread_tolerance_m` | `1000.0` |
| `hold_steps` | `5` |
| `estimator` | `"tracker"` |
| `target_role` | `"target"` |
| `arrival_radius_m` | none |
| `lines_hz` | `[200.0, 300.0, 400.0]` |
| `presence_probability` | `0.75` |
| `false_alarm_probability` | `0.02` |
| `cutoff_m` | `5000.0` |

### `search`

One or more searchers must come within `arrival_radius_m` of a target.

Searchers are the controllable platforms with the role `agent_role`
(all controllable platforms if none has it); targets are the platforms
with `target_role`. The episode succeeds when a searcher arrives
(`arrival="any"`) or when every searcher has (`arrival="all"`). A
searcher whose battery runs out is finished. Events: `arrived`,
`battery_exhausted`, `out_of_bounds`.

| Setting | Default |
|---|---|
| `observation` | `[{"type": "position"}, {"type": "heading"}, {"type": "speed"}, {"type": "domain"}, {"type": "battery"}, {"type": "history", "steps": 10, "detections_only": false}]` |
| `reward` | `[{"type": "step", "value": -1.0}, {"type": "detection", "value": 1.0}, {"type": "event", "name": "arrived", "value": 1000.0}]` |
| `shared_reward` | `false` |
| `agent_role` | `"searcher"` |
| `sonar` | `"sonar"` |
| `max_steps` | none |
| `history_length` | `64` |
| `arrival_radius_m` | `3000.0` |
| `arrival` | `"any"` |
| `target_role` | `"target"` |

## Reward

Goes in `reward` of the task, a list whose values are added.

### `approach`

Paid for every kilometre by which the agent comes closer to the nearest target.

It costs the same to move away. The term knows where the target is, so it
makes learning quicker in training; the agent never observes it.

| Setting | Default |
|---|---|
| `value` | `1.0` |
| `target_role` | `"target"` |

### `detection`

Paid on every step in which the named sonar detects.

| Setting | Default |
|---|---|
| `value` | `1.0` |
| `sensor` | `"sonar"` |

### `event`

Paid on the step a named task event occurs (`arrived`, `out_of_bounds`, ...).

| Setting | Default |
|---|---|
| `name` | **required** |
| `value` | **required** |

### `localisation_error`

Minus the localisation error over `scale_m`, every step.

| Setting | Default |
|---|---|
| `scale_m` | `1000.0` |
| `estimator` | `"tracker"` |
| `target_role` | `"target"` |

### `localisation_gain`

The fall in localisation error since the previous step, over `scale_m`.

Summed over an episode this is the total improvement of the estimate,
so it rewards measurements that sharpen the estimate and charges for
ones that mislead it.

| Setting | Default |
|---|---|
| `scale_m` | `1000.0` |
| `estimator` | `"tracker"` |
| `target_role` | `"target"` |
| `log` | `false` |

### `new_ground`

Paid for each square of the domain the agent adds to its record of visited ground.

The squares are those of the `coverage` observation, `cells` a side;
a square a team-mate reported first earns nothing. It pays a team for
spreading over water nobody has listened in yet. Only the batched
environment supports it.

| Setting | Default |
|---|---|
| `value` | `0.02` |
| `cells` | `10` |

### `own_position_gain`

The fall in the error of the agent's own position since the previous step.

The position scored is the agent's dead reckoning corrected by what it
has learnt from ranges to its teammates: the average of the team's
charts as the agent knows them. Dead reckoning alone only gets worse,
so the term charges for drift and pays for exchanges that hold the
team's charts together. Over `scale_m`, or with `log` per tenfold
fall. Runs on the batched environment.

| Setting | Default |
|---|---|
| `scale_m` | `1000.0` |
| `log` | `false` |

### `standoff`

A charge for every step spent closer than `distance_m` to a target.

| Setting | Default |
|---|---|
| `distance_m` | `2000.0` |
| `value` | `-1.0` |
| `target_role` | `"target"` |

### `step`

A constant every step; negative values charge for time.

| Setting | Default |
|---|---|
| `value` | `-1.0` |

## Observation

Goes in `observation` of the task, a list joined in order.

### `battery`

Hours of battery left, saturating at `full_scale_h`.

| Setting | Default |
|---|---|
| `full_scale_h` | `24.0` |

### `belief_map`

Where the tracker puts the target, as probability by bearing and range.

The plane around the platform's estimated position is cut into
`n_bearings` sectors (the first starts at west and they run
anticlockwise) and into range bands at `range_edges_km`, with a last
band beyond the largest edge. Each value is the probability that the
target is in that cell; the values sum to one. A mean and a spread
cannot describe a belief shaped like a ring or split into several
patches; this can.

| Setting | Default |
|---|---|
| `estimator` | `"tracker"` |
| `n_bearings` | `8` |
| `range_edges_km` | `[5.0, 20.0]` |

### `coverage`

Which parts of the domain the team is known to have visited.

The domain is cut into `cells` by `cells` squares. A square is 1 once
the agent has been in it by its own navigation, or a team-mate's report
placed that team-mate in it, and 0 otherwise. It is the agent's record of
ground already listened over, for policies that search without a tracker's
belief to steer by. Only the batched environment keeps this record.

| Setting | Default |
|---|---|
| `cells` | `10` |

### `domain`

The edges of the domain: `[0, x_size, 0, y_size, z_size]`, scaled as positions are.

| Setting | Default |
|---|---|
| `horizontal_m` | `50000.0` |
| `depth_m` | `11000.0` |

### `estimate`

The on-board tracker's belief: offset to its mean, and its spread.

`[dx, dy]` from the platform's estimated position to the tracker's
mean, scaled so `+-range_m` maps to 0..1, then the belief's spread
scaled by `range_m`.

| Setting | Default |
|---|---|
| `estimator` | `"tracker"` |
| `range_m` | `50000.0` |

### `heading`

Estimated heading: one scaled angle, or sine and cosine.

| Setting | Default |
|---|---|
| `encoding` | `"angle"` |

### `history`

The last `steps` estimated positions and signal-to-noise ratios.

Four values per step (x, y, depth, SNR), oldest first. Steps before the
start of the episode are zeros. As for `snr`, a step without a
detection holds `low_db` unless `detections_only` is false.

| Setting | Default |
|---|---|
| `steps` | `10` |
| `horizontal_m` | `50000.0` |
| `depth_m` | `11000.0` |
| `low_db` | `0.0` |
| `high_db` | `30.0` |
| `detections_only` | `true` |
| `relative` | `false` |

### `layer`

A data layer sampled at the platform's estimated position.

| Setting | Default |
|---|---|
| `name` | **required** |
| `low` | **required** |
| `high` | **required** |

### `own_estimate`

Where the agent last placed the target, as an offset from itself.

`[dx, dy]` from the platform's estimated position to the estimate it
gave at the previous step, scaled so `+-range_m` maps to 0..1. For a
policy that gives the estimate itself, this feeds its own answer back
to it, so that steering towards the estimate is a simple thing to learn.

| Setting | Default |
|---|---|
| `estimator` | `"tracker"` |
| `range_m` | `50000.0` |

### `position`

Estimated `[x, y, depth]`, scaled by fixed envelopes.

With `resolution_m` the horizontal position is given only to the
centre of a square of that size, for a vehicle with a coarse idea of
where it is. Depth, which pressure gives directly, stays exact.

| Setting | Default |
|---|---|
| `horizontal_m` | `50000.0` |
| `depth_m` | `11000.0` |
| `resolution_m` | `0.0` |

### `reports`

What teammates last reported over the network.

For each of `count` teammates (in id order): the offset `[dx, dy]`
to the position it reported, the SNR it reported (`low_db` when it
reported no detection) and the age of the report. A teammate never
heard from gives zero offset (0.5), zero SNR and age 1. Nothing here
bypasses the network: if packets are lost the values go stale.

| Setting | Default |
|---|---|
| `count` | `1` |
| `range_m` | `50000.0` |
| `low_db` | `0.0` |
| `high_db` | `30.0` |
| `max_age_s` | `3600.0` |
| `estimates` | `false` |

### `snr`

Signal-to-noise ratio from a passive sonar this step, clipped to a range.

A sonar measures the ratio of a tone only once it has detected the
tone, so without a detection the value is `low_db`.
`detections_only=False` gives the ratio at every step, which no real
sonar could; it exists to reproduce the thesis policies.

| Setting | Default |
|---|---|
| `sensor` | `"sonar"` |
| `low_db` | `0.0` |
| `high_db` | `30.0` |
| `detections_only` | `true` |

### `sound_speed_profile`

The sound speed at fixed depths, as a vehicle would have from a cast or a forecast.

One value per entry of `depths_m`, scaled so `low_m_s..high_m_s` maps to 0..1.

| Setting | Default |
|---|---|
| `depths_m` | `[0.0, 100.0, 250.0, 500.0, 1000.0, 1500.0, 2500.0, 4000.0]` |
| `low_m_s` | `1470.0` |
| `high_m_s` | `1560.0` |

### `speed`

Speed through the water or air.

| Setting | Default |
|---|---|
| `low_m_s` | `-10.0` |
| `high_m_s` | `10.0` |

### `teammates`

Offsets to the other agents, nearest first: `[dx, dy, dz]` each.

Uses the teammates' own position estimates, as they would report them.
Offsets are scaled so that `+-range_m` maps to 0..1; slots beyond the
number of teammates hold 0.5 (zero offset). Until communications are
modelled in a scenario this assumes the estimates are shared freely.

| Setting | Default |
|---|---|
| `count` | `1` |
| `range_m` | `50000.0` |

### `tracks`

One track per monitored line: is a source there, and where.

For each line: the probability that a source exists on it, the offset
`[dx, dy]` from the platform to the track's mean, the track's spread,
and the platform's own signal-to-noise ratio on that line (`low_db`
without a detection).

| Setting | Default |
|---|---|
| `lines` | `3` |
| `range_m` | `50000.0` |
| `low_db` | `0.0` |
| `high_db` | `30.0` |
