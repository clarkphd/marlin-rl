# Changelog

## 3.1.4 — 2026-11-10 (release with the system paper)

### Fixed

- **The lawnmower baseline sweeps the ocean's own extent.** It read its area from
  `ocean.domain`, which only describes an idealised ocean; an ocean built from
  data takes its extent from the region. In the ATL3 task that left the sweep
  on a 40 km square inside the 44 km box. The lawnmower and the expanding
  square on contact, which sweeps with it, were re-run on the paper's 100 test
  episodes: lawnmower 89% to 100%, expanding square 93% to 82%. Every other
  strategy reproduced its stored result exactly.

### Changed

- **The true source position is never observed.** The image observation's
  third channel was a one-hot map of the true source position; it is now the
  received SNR at the positions still in the platform's history. The optional
  `source_bearing` vector component, which gave the sine and cosine of the
  bearing to the true source, is removed; a config that sets it to `true` is
  refused, and stored configs that carry `"source_bearing": false` still load.
  Neither was used by any reported experiment.
- **Seabed collision is tested against the local water depth.** With the limit
  endings enabled (`termination.out_of_bounds`), the episode ended only when
  the platform reached the depth extent of the domain, which the platform's
  own seabed clamp makes unreachable over any seabed shallower than the
  domain. It now ends when the platform reaches the local seabed,
  `z >= D(x, y)`. The surface and seabed endings apply only in the 3-DOF
  action set. The endings are off in the reported experiments, which are
  unchanged.
- `MarlinEnv.render()` returns the frame only in `rgb_array` mode and `None`
  otherwise, as the Gymnasium API specifies; the full
  `gymnasium.utils.env_checker.check_env`, render check included, passes and
  is tested for the flat, dict and image observations.
- **An option the code cannot honour is refused, not replaced by a default.**
  Each of these used to load and then do something else:
  - `source.type` was never read; whether the source moved depended only on
    `source.velocity_ms`. `stationary` with a speed, and `random_walk`
    without a positive one, are now refused. `waypoint`, which had no
    implementation, is removed.
  - `platform.movement.type: "continuous"` with 3 degrees of freedom gave
    the discrete planar action set; it is refused (the continuous action is
    a turn in the horizontal).
  - `ocean.sound_speed.type: "custom"` gave a constant profile and
    `ocean.bathymetry.type: "custom"` a flat seabed; both values are
    removed. `gebco` in an idealised ocean gave a flat seabed and is
    refused (it belongs to a real-data ocean).
  - A wrong parameter name in a reward component raised a bare `TypeError`;
    the error now names the component.
- **Training runner.** A2C failed on a PPO-only argument and now trains;
  SAC and TD3 on a discrete action space are refused with a message naming
  `platform.movement.type` instead of failing inside Stable-Baselines3; an
  unknown `algorithm` trained PPO and is now refused; checkpoints were
  written every `save_freq / n_envs` steps and are now written every
  `checkpoint.save_freq` environment steps as `checkpoint_<steps>.zip`.
- `marlin figures` failed on a configuration with a `"random"` source or
  platform position and now uses the same fallback depths as
  `marlin propagate`; `marlin --version` reports the version of the code
  that is running.
- Configuration fields that nothing reads (`eval.gif_freq`,
  `ocean.ssp_mismatch.keep_raw_data`, `curriculum.target_stage`) say so in
  the reference.

### Added

- The code is formatted with `ruff format`, and CI checks formatting and
  runs `mypy src`. Modules that do not yet pass the strict type settings
  are listed as exempt in `pyproject.toml`; every other module is checked.
  The formatting commit changes layout only: each file's syntax tree is
  unchanged, apart from the indentation of one docstring, which the
  experiments' `--help` text restores.
- `examples/configs/atl3_search_task.json`: the paper's search task at ATL3
  as one configuration file on the ocean-data route, with blocks in the order
  of the paper's sections; the paper's Appendix prints it with a comment
  beside each line.
- `examples/options_tour.py`: one configuration fragment per value of each
  option (action spaces, observation types, source, sensor, noise, ocean,
  propagation, reward), each built and stepped. `tests/test_options.py`
  runs every one through the Gymnasium environment checker, checks what
  each option changes, and fails if an option value has no case.
- `examples/configs/search_task.json`, `training_ppo.json` and
  `training_curriculum.json`: the task of `examples/train_sb3_minimal.py`
  as configuration files for `marlin run` and `marlin curriculum`.
- Tests of the command line (`tests/test_cli.py`), of the training runner
  with each algorithm (`tests/test_training_runner.py`), and of the
  documentation (`tests/test_docs.py`: every command, option, path, import,
  keyword argument and configuration block in the README and the user
  guide is checked against the code).
- Three requirements in `openspec/specs/reinforcement-learning` (options
  are honoured or refused; the action space follows the movement option;
  training algorithms match the action space) with conformance tests.

- **The Fisher information reward term is computed.** Nothing wrote
  `info["fisher_information"]`, so the `fisher_information` component and the
  legacy `fisher` reward were identically zero. The environment now computes
  the Fisher information of the SNR reading from finite differences of the
  propagation loss about the platform (`marlin.reward.fisher`), only when the
  configured reward uses it.
- `observation.heading_encoding: "sincos"` gives the platform heading as a
  sine–cosine pair, continuous where the single angle wraps. The default
  (`"angle"`) and the 51-component observation of the reported experiments
  are unchanged.
- `experiments/paper_a` is a package with one entry point,
  `python -m experiments.paper_a`, that trains the reported policies and
  makes the figures and table rows of the system paper. Its README maps each
  figure and table to the step that makes it, lists the tables assembled by
  hand, and records how the stored training runs were made
  (`experiments/paper_a/README.md`).
  The module paths under `experiments/paper_a` named in the entries below
  are those of the time; the README gives the present ones.

## 3.1.3 — 2026-09-21 (sediment mosaic registration)

### Fixed

- `ocean.ssp_mismatch.profile_cache` given as a repository-relative path was
  resolved from the working directory; a run started elsewhere rebuilt a
  different pool from CMEMS, saved it there and used it silently. The path is
  now resolved against the repository root first, a rebuild is logged as a
  warning, and a stale copy under `experiments/paper_a/experiments/` that had
  changed scratch runs of the ATL3 policies was removed (23 Sep 2026).

- The HFEVA sediment mosaic (`stitched_data.npy`) is stored north-up, but
  `SedimentDB` labelled its rows south-up, so every lookup returned the
  class at the mirror latitude (Sahara and Tibet read as clay; the southern
  North Sea read the Southern Ocean's no-data band). The grid is now flipped
  on load so that row index rises with latitude; `SedimentDB.code_at` exposes
  the raw code; `tests/test_ocean.py::TestSedimentRegistration` pins land and
  ocean points. The global map (`fig_global_sediment_classes.py`) drew row 0
  at the top and was therefore right by accident; it now draws with
  `origin="lower"`. Every sediment-dependent result at a non-equatorial site
  is being recomputed; ATL3 (0°N) is unaffected.

## 3.1.2 — 2026-09-18 (solver convergence)

### Added

- `propagation.pyram.lyrw`: the width of PyRAM's absorbing layer in
  wavelengths (default unchanged: PyRAM's 20). The layer ramps the
  attenuation up from the sediment's own value, so over a low-loss sediment
  in shallow water 20 wavelengths is not converged for losses beyond about
  145 dB; 80 is (`experiments/paper_a/fidelity_convergence.py`).
- `experiments/paper_a/verify_pe_reference.py`: pyRAM against references
  that are not parabolic equations (Lloyd's mirror, Pekeris normal modes,
  wavenumber integration on the Range-independent profile of every
  comparison site). At λ/32 with an 80-wavelength layer the agreement is
  0.05–2.3 dB in the mean with contact ranges within one range step; at
  the default λ/8 the depth step is not converged in shallow water (up to
  9 dB below 145 dB over sand and gravel, and contact ranges that move by
  kilometres where the loss sits near the contact threshold).
- `experiments/paper_a/numerics.py`: the Paper A evaluations solve at λ/32.

### Fixed

- Nine-site comparison: the flat-seabed settings moved a source or receiver
  that lay below the flat seabed into the sediment (up to 39 % of
  geometries at North-west Australia); endpoints are now held inside the
  flat column, as the environment's lookup does, and counted. The fixed
  source of the fixed-grid field is half the flat seabed depth.
- cupyram accepts and forwards `lyrw`.

## 3.1.1 — 2026-09-16 (parameter and provenance audit)

Three independent review passes over the package after the seabed-table
drift of 15 September; every finding was checked by hand before a change.

### Fixed

- Sediment: HFEVA categories are 1–23 (Chu et al. 2017, Table 2; 888 no
  data, 999 land, 0 along the mosaic's stitching seams). The lookup indexed
  a 24-row table from 0 with an invented "Fine Clay" row, so every category
  except clay was read one row too fine and seam zeros were read as Rough
  Rock (the Celtic Sea transfer box). `properties_for_code(c)` is row c − 1;
  0, 888 and 999 take the clay default. Site-dependent Paper A results are
  being recomputed.
- Bathymetry: GEBCO is read at the geographic position of every UTM node
  (`marlin.data.gebco.sample_on_utm_grid`), the frame the hydrography and
  the sediment already use; the equirectangular placement from the box
  corner displaced the seabed by up to kilometres on a 200 km box.
- Real ocean: land columns take the nearest water column's profile; the
  Range-independent reduction takes its medians and mode over water cells.
- Cached field lookup: the surface band above PyRAM's first row uses the
  first row plus 20 log10 of the depth ratio, and one step below the last
  row uses the last row (both were the fill value).
- Noise: the Wenz model is the four-source fit of Stojanovic and Preisig
  (2009) after Coates (1989) with a Beaufort wind-speed mapping; the
  previous two-term coefficients had no located source and were 8–17 dB
  low for wind noise at sea states 3–6.
- Detection: `detection_probability_roc` is the energy-detector Gaussian
  approximation with the power SNR (it implemented the coherent form).
- Absorption: Thorp's depth factor per kg cm⁻² of pressure (the per-foot
  coefficient had been applied to metres).
- cupyram: the CPU fallback delegates to the PyRAM wrapper (it imported the
  module as the class and always fell through to spherical spreading).
- Configuration: the real-seabed rule for the Range-dependent setting also
  covers the `per_step` spelling; `training.seeds` is read by
  `run_experiments.py`; the curriculum honours `lr_schedule`; evaluation
  determinism follows `eval.deterministic`; stage defaults aligned with
  the schema; citations (McDonough and Whalen 1995; APL-UW Section IV
  Table 2).

### Changed

- `docs/config.md` is generated from the schema by
  `docs/gen_config_reference.py`; `PARAMETERS.md` regenerated.
- Paper A: the nine-site fidelity comparison is reimplemented in
  `experiments/paper_a/fidelity_sites.py` (depth-matched Range-independent
  solves, companion solves that separate profile, sediment and seabed
  effects); `figures/fig_fidelity.py` draws Fig. 7 and the S-B figures from
  its outputs; the transcribed `fig_fidelity_sites.py` is removed.

## Before 3.1.1

Development versions (3.0 and the 3.1.0 alphas, June to September 2026) were
not released. The ten-seed training run of the system paper was made on the
last of them; `experiments/paper_a/README.md` records what that means for
reproducing it.
