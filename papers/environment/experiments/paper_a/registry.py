"""The steps of the paper's experiments: what each makes, what it needs and what it costs.

A step is one module with a ``main(argv)``; this table is the only place that
names them, and the command line (``python -m experiments.paper_a``) is driven
by it. Steps are listed in the order they can be run: a step never needs one
that comes after it.

``needs`` holds names of :data:`INPUTS` (files that come from outside the
output directory: the trained policies, downloaded data, reference codes) and
names of earlier steps (whose stored results the step reads).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import paths, runs

KINDS = {
    "data": "Data: inputs that are cut or downloaded once",
    "verification": "Verification: the parabolic-equation solver against reference solutions",
    "fidelity": "Fidelity: the three propagation settings compared at nine sites",
    "benchmark": "Benchmarks: timings and memory on this machine",
    "evaluation": "Evaluation: the trained policies scored after training",
    "figure": "Figures",
}


@dataclass(frozen=True)
class Input:
    """Something a step reads that no step of the output directory makes."""

    what: str
    how: str  # how to get it
    present: Callable[[], bool]


@dataclass(frozen=True)
class Step:
    name: str
    module: str  # relative to experiments.paper_a
    kind: str
    makes: str
    needs: tuple[str, ...] = ()
    cost: str = (
        "light"  # "light": seconds to a few minutes; "heavy": longer, or needs an idle machine
    )
    options: tuple[
        str, ...
    ] = ()  # options always passed to the module (steps that share a module)
    redraw: tuple[
        str, ...
    ] = ()  # options that rebuild the figures and tables from the stored results in seconds
    stored: str | None = (
        None  # file under the output directory that shows the step's results are there
    )
    in_run_all: bool = True


def _both(directory) -> bool:
    return (directory / "temp.nc").exists() and (directory / "sal.nc").exists()


_RUN = "python -m experiments.paper_a"

INPUTS = {
    "policies": Input(
        "the trained Range-independent policies (atl3_cached_direct, seeds 42-51)",
        f"{_RUN} train atl3_cached_direct, or point MARLIN_PAPER_A_RESULTS at the stored runs",
        lambda: any(runs.RESULTS.glob(f"seed_*/{runs.STAGE}/model.zip")),
    ),
    "gebco-global": Input(
        "the global GEBCO_2024 grid (sub-ice topography, netCDF, 7.5 GB)",
        "download it from https://www.gebco.net and point MARLIN_GEBCO at the file",
        lambda: paths.GEBCO_GLOBAL.exists(),
    ),
    "gebco-atl3": Input(
        "the GEBCO seabed around ATL3",
        f"{_RUN} run fetch-gebco-atl3",
        lambda: paths.GEBCO_ATL3.exists(),
    ),
    "cmems-atl3": Input(
        "CMEMS temperature and salinity about ATL3, 1.6 degree window",
        f"{_RUN} run fetch-cmems --window atl3",
        lambda: _both(paths.CMEMS_WINDOW),
    ),
    "cmems-atl3-wide": Input(
        "CMEMS temperature and salinity about ATL3, 2.6 degree window",
        f"{_RUN} run fetch-cmems --window atl3-wide",
        lambda: _both(paths.CMEMS_WIDE_WINDOW),
    ),
    "sediment-map": Input(
        "the BST v2.0 sediment classes at five arc minutes (stitched_data.npy), needed at the shelf sites",
        "released by the US Naval Oceanographic Office on request; put the file in a folder and "
        "point MARLIN_SEDIMENT_DIR at it",
        lambda: (paths.SEDIMENT / "stitched_data.npy").exists(),
    ),
    "sediment-map-global": Input(
        "the full BST v2.0 grid, 180W to 180E (bst2_5min.npz)",
        "as sediment-map; put it in the same folder",
        lambda: (paths.SEDIMENT / "bst2_5min.npz").exists(),
    ),
    "reference-codes": Input(
        "COUPLE07 solution of the ASA wedge (Ocean Acoustics Library)",
        "build COUPLE07, run its test case 2 and put COUPLE.TL in "
        "<MARLIN_PAPER_A_REFERENCE_CODES>/couple/run_test2/",
        lambda: (paths.REFERENCE_CODES / "couple" / "run_test2" / "COUPLE.TL").exists(),
    ),
}

_LAST_SITE = (
    "indian_ocean"  # the last of sites.SITES: its files show a nine-site step has finished
)

STEPS = [
    # ── data ────────────────────────────────────────────────────────────────
    Step(
        "fetch-gebco-atl3",
        "data.gebco_atl3",
        "data",
        "the GEBCO seabed around ATL3, cut from the global grid",
        needs=("gebco-global",),
    ),
    Step(
        "fetch-cmems",
        "data.cmems",
        "data",
        "CMEMS temperature and salinity about ATL3, 2022-2026 (needs a Copernicus Marine account)",
        in_run_all=False,
    ),
    # ── verification ────────────────────────────────────────────────────────
    Step(
        "verify-pe-reference",
        "verification.pe_reference",
        "verification",
        "PyRAM against Lloyd's mirror, Pekeris modes and wavenumber integration (supplement, two figures)",
        needs=("gebco-global", "sediment-map"),
        redraw=("--figures-only",),
        stored="verification/pe_reference.json",
    ),
    Step(
        "verify-pe-wedge",
        "verification.pe_wedge",
        "verification",
        "the ASA benchmark wedge against coupled modes (supplement figure)",
        needs=("reference-codes",),
        redraw=("--figure-only",),
        stored="verification/wedge.json",
    ),
    # ── fidelity ────────────────────────────────────────────────────────────
    Step(
        "fidelity-sites",
        "fidelity.site_statistics",
        "fidelity",
        "600 geometries at each of nine sites in every setting; tables of the difference medians and parts",
        needs=("gebco-global", "sediment-map"),
        cost="heavy",
        redraw=("--collect",),
        stored="fidelity_sites/fidelity_sites.json",
    ),
    Step(
        "fidelity-relief",
        "fidelity.relief",
        "fidelity",
        "the seabed term against the relief of each slice",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
        stored="fidelity_sites/relief.json",
    ),
    Step(
        "fidelity-convergence",
        "fidelity.convergence",
        "fidelity",
        "convergence of the solves against absorbing layer, depth step, range step and Pade terms",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
        cost="heavy",
        stored="fidelity_sites/convergence.json",
    ),
    Step(
        "fidelity-checks",
        "fidelity.checks",
        "fidelity",
        "regime and gravel checks; the medium-sand companion table of the supplement",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
        cost="heavy",
        redraw=("--collect-sand",),
        stored="fidelity_sites/sand_companion.json",
    ),
    Step(
        "fidelity-ri-deepest",
        "fidelity.ri_deepest",
        "fidelity",
        "the Range-independent medium with its seabed at the deepest depth of the box (supplement table)",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
        cost="heavy",
        redraw=("--collect",),
        stored="fidelity_sites/fidelity_ri_deepest.json",
    ),
    # ── benchmarks ──────────────────────────────────────────────────────────
    Step(
        "bench-geometry-scaling",
        "benchmarks.geometry_scaling",
        "benchmark",
        "Range-dependent solve time against frequency for three domain sizes",
        cost="heavy",
        stored="performance_benchmarks/geometry_scaling.npz",
    ),
    Step(
        "bench-training-rate",
        "benchmarks.training_rate",
        "benchmark",
        "training-loop step rate in each propagation setting (training_rates.json)",
        needs=("policies",),
        cost="heavy",
        stored="training_rates.json",
    ),
    Step(
        "bench-memory",
        "benchmarks.memory",
        "benchmark",
        "resident memory of one environment through build, reset, stepping and idling (printed)",
        in_run_all=False,
    ),
    # ── evaluation ──────────────────────────────────────────────────────────
    Step(
        "eval-strategies",
        "evaluation.strategies",
        "evaluation",
        "the ten policies against the search strategies on 100 held-out episodes (strategy table)",
        needs=("policies",),
        cost="heavy",
        stored="atl3_strategies/strategies.json",
    ),
    Step(
        "eval-strategies-depth",
        "evaluation.strategies_depth",
        "evaluation",
        "the search patterns again at the depth of greatest coverage (rows 'at <depth> m')",
        needs=("eval-strategies", "policies"),
        cost="heavy",
    ),
    Step(
        "eval-strategies-rd",
        "evaluation.strategies",
        "evaluation",
        "the strategy comparison stepped over the GEBCO seabed (supplement table)",
        needs=("policies", "gebco-atl3"),
        cost="heavy",
        options=("--setting", "range_dependent"),
        stored="atl3_strategies/strategies_rd.json",
    ),
    Step(
        "eval-sensitivity",
        "evaluation.sensitivity",
        "evaluation",
        "success against source frequency and profile change (supplement table and figure); "
        "--task-values sweeps four task values instead",
        needs=("policies",),
        cost="heavy",
        redraw=("--figure-only",),
        stored="atl3_sensitivity/sensitivity.json",
    ),
    Step(
        "eval-environment-differences",
        "evaluation.environment_differences",
        "evaluation",
        "how far each site's seabed, sediment and profile are from the training scenario (supplement table)",
        needs=("policies", "gebco-global", "sediment-map"),
        stored="transfer_sites/site_differences.json",
    ),
    Step(
        "eval-transfer-sites",
        "evaluation.transfer_sites",
        "evaluation",
        "the ten policies at the nine sites in the Range-dependent setting (supplement table and panels)",
        needs=("policies", "gebco-global", "sediment-map"),
        cost="heavy",
        redraw=("--collect",),
        stored="transfer_sites/transfer_sites.json",
    ),
    Step(
        "eval-median-policy-sites",
        "evaluation.median_policy_sites",
        "evaluation",
        "the median policy at the nine sites (transfer table of the paper, supplement panels)",
        needs=("eval-strategies", "policies", "gebco-global", "sediment-map"),
        cost="heavy",
        redraw=("--figures",),
        stored=f"transfer_sites/median_{_LAST_SITE}.json",
    ),
    # ── figures ─────────────────────────────────────────────────────────────
    Step(
        "fig-global-sediment-classes",
        "figures.global_sediment_classes",
        "figure",
        "world map of the sediment groups",
        needs=("sediment-map-global",),
    ),
    Step(
        "fig-action-space",
        "figures.action_space",
        "figure",
        "the AUV's headings and dive angles",
    ),
    Step(
        "fig-reward",
        "figures.reward",
        "figure",
        "episode return against arrival time, from the reward definition (supplement)",
    ),
    Step(
        "fig-env-inputs",
        "figures.env_inputs",
        "figure",
        "the environmental inputs at ATL3: bathymetry, sound-speed volume, profiles",
        needs=("cmems-atl3", "gebco-atl3"),
    ),
    Step(
        "fig-case-propagation",
        "figures.case_propagation",
        "figure",
        "the Reference and ATL3 propagation cases (supplement)",
        needs=("cmems-atl3", "gebco-atl3"),
    ),
    Step(
        "fig-detection-model",
        "figures.detection_model",
        "figure",
        "from propagation loss to detection probability on one section",
        needs=("cmems-atl3-wide", "gebco-atl3"),
    ),
    Step(
        "fig-time-sequenced-pd",
        "figures.time_sequenced_pd",
        "figure",
        "detection region of an AUV that approaches a stationary source",
        needs=("cmems-atl3-wide", "gebco-atl3"),
    ),
    Step(
        "fig-acoustic-validation",
        "figures.acoustic_validation",
        "figure",
        "the solver against the Fortran RAM reference case",
    ),
    Step(
        "fig-performance-benchmarks",
        "figures.performance_benchmarks",
        "figure",
        "step time, build time and memory of the three settings (measures what is not yet cached)",
        cost="heavy",
        redraw=("--skip-new",),
        stored="benchmark_cache.json",
    ),
    Step(
        "fig-site-map",
        "figures.site_map",
        "figure",
        "the nine comparison sites on a world map (supplement)",
        needs=("gebco-global",),
    ),
    Step(
        "fig-fidelity",
        "figures.fidelity",
        "figure",
        "the nine-site fidelity figure of the paper and the supplement's histograms, slices and relief",
        needs=("fidelity-sites",),
    ),
    Step(
        "fig-fidelity-env",
        "figures.fidelity_env",
        "figure",
        "sediment, profiles and one slice of each comparison site (supplement)",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
    ),
    Step(
        "fig-fidelity-gradient-test",
        "figures.fidelity_gradient_test",
        "figure",
        "the sediment sound-speed gradient at the three shallow sites (supplement)",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
        cost="heavy",
    ),
    Step(
        "fig-fidelity-shelf-test",
        "figures.fidelity_shelf_test",
        "figure",
        "a shelf-break slice over the database sediment and over sand (supplement)",
        needs=("fidelity-sites", "gebco-global", "sediment-map"),
        cost="heavy",
    ),
    Step(
        "fig-atl3-learning",
        "figures.atl3_learning",
        "figure",
        "the learning curve of the ten seeds and their rollouts at three checkpoints",
        needs=("policies",),
    ),
    Step(
        "fig-atl3-trajectory-3d",
        "figures.atl3_trajectory_3d",
        "figure",
        "one policy on the episode of the learning figure, in three dimensions",
        needs=("policies",),
    ),
    Step(
        "fig-atl3-strategies",
        "figures.atl3_strategies",
        "figure",
        "arrival against time, success per strategy and the path of each strategy",
        needs=("eval-strategies", "policies"),
    ),
    Step(
        "fig-atl3-strategies-rd",
        "figures.atl3_strategies",
        "figure",
        "the strategy figures stepped over the GEBCO seabed (supplement)",
        needs=("eval-strategies", "eval-strategies-rd", "policies", "gebco-atl3"),
        cost="heavy",
        options=("--setting", "range_dependent"),
        redraw=("--panels-only",),
        stored="atl3_strategies/strategies_rd.json",
    ),
    Step(
        "fig-atl3-ri-in-rd",
        "figures.atl3_ri_in_rd",
        "figure",
        "the ten policies on six test episodes over the GEBCO seabed of ATL3 (supplement)",
        needs=("policies", "gebco-atl3"),
        cost="heavy",
    ),
    Step(
        "fig-transfer-sites-3d",
        "figures.transfer_sites_3d",
        "figure",
        "the median policy at the nine sites in three dimensions",
        needs=("eval-strategies", "policies", "gebco-global", "sediment-map"),
        cost="heavy",
        redraw=("--draw",),
        stored=f"transfer_sites_3d/{_LAST_SITE}.npz",
    ),
]

_BY_NAME = {s.name: s for s in STEPS}


def step(name: str) -> Step:
    return _BY_NAME[name]


def has_results(s: Step) -> bool:
    """Whether the step's stored results are in the output directory."""
    return s.stored is not None and (paths.OUTPUT / s.stored).exists()


def missing(s: Step) -> list[str]:
    """The inputs and earlier steps ``s`` needs that are not there yet."""
    lacking = []
    for name in s.needs:
        there = INPUTS[name].present() if name in INPUTS else has_results(step(name))
        if not there:
            lacking.append(name)
    return lacking
