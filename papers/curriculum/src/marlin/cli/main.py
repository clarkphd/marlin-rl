"""``marlin`` CLI — Click application with sub-commands.

Usage
-----
.. code-block:: bash

    marlin run config.json               # Run RL training
    marlin propagate config.json -o pl.png  # One-shot propagation
    marlin download --region atlantic     # Download CMEMS/GEBCO data
    marlin figures config.json -o figs/   # Generate publication figures
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

logger = logging.getLogger("marlin")


@click.group()
@click.version_option(package_name="marlin")
@click.option("-v", "--verbose", is_flag=True, help="Enable DEBUG logging.")
def app(verbose: bool) -> None:
    """MARLIN — Marine Acoustic Reinforcement Learning Intelligence."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ──────────────────────────────────────────────────────────────────────
# marlin run
# ──────────────────────────────────────────────────────────────────────


@app.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option(
    "--training-config",
    "-t",
    type=click.Path(exists=True),
    default=None,
    help="Training hyper-parameter config (JSON).",
)
@click.option("--seed", "-s", type=int, default=42)
@click.option("--steps", "-n", type=int, default=None, help="Override total_timesteps.")
@click.option("--device", type=click.Choice(["cpu", "cuda", "auto"]), default="auto")
def run(
    config_path: str,
    training_config: str | None,
    seed: int,
    steps: int | None,
    device: str,
) -> None:
    """Train an RL agent from a config file."""
    from marlin.config.loader import load_config, load_training_config
    from marlin.training.runner import train

    cfg = load_config(config_path)
    t_cfg = load_training_config(training_config) if training_config else None

    overrides = {}
    if steps is not None:
        overrides["total_timesteps"] = steps

    train(cfg, training_config=t_cfg, seed=seed, device=device, **overrides)


# ──────────────────────────────────────────────────────────────────────
# marlin curriculum
# ──────────────────────────────────────────────────────────────────────


@app.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.argument("training_config_path", type=click.Path(exists=True), required=False)
@click.option("--seed", "-s", type=int, default=42)
@click.option("--output-dir", "-o", type=click.Path(), default="curriculum_runs")
@click.option(
    "--stages",
    type=click.Choice(["s1-s6", "s1-s3", "no-curriculum", "mismatch-interp", "mismatch-full"]),
    default=None,
    help="Use built-in stage definitions instead of training config.",
)
def curriculum(
    config_path: str,
    training_config_path: str | None,
    seed: int,
    output_dir: str,
    stages: str | None,
) -> None:
    """Run curriculum learning (S1-S6 by default).

    \b
    Built-in stage presets (--stages):
      s1-s6          Full 6-stage curriculum (default)
      s1-s3          Spatial stages only (spherical propagation)
      no-curriculum   No-curriculum baseline (random-random from scratch)
      mismatch-interp  S1-S6 + S7a (interp PE mismatch)
      mismatch-full    S1-S6 + S7b (full PE mismatch)
    """
    from marlin.config.loader import load_config, load_training_config
    from marlin.training.curriculum import (
        CurriculumRunner,
        CurriculumStage,
        create_curriculum,
        create_curriculum_with_mismatch,
        create_no_curriculum_baseline,
    )

    cfg = load_config(config_path)
    t_cfg = None

    if stages is not None:
        # Use built-in stage definitions
        stage_map = {
            "s1-s6": lambda: create_curriculum(),
            "s1-s3": lambda: create_curriculum()[:3],
            "no-curriculum": create_no_curriculum_baseline,
            "mismatch-interp": lambda: create_curriculum_with_mismatch(propagation_mode="median"),
            "mismatch-full": lambda: create_curriculum_with_mismatch(propagation_mode="per_step"),
        }
        stage_list = stage_map[stages]()
        if training_config_path:
            t_cfg = load_training_config(training_config_path)
    elif training_config_path:
        t_cfg = load_training_config(training_config_path)
        if not t_cfg.curriculum.enabled:
            click.echo("Error: curriculum.enabled is False in training config", err=True)
            sys.exit(1)
        stage_list = [
            CurriculumStage(
                name=s.name,
                config_overrides=s.env_overrides,
                success_threshold=s.success_threshold,
                min_timesteps=s.min_timesteps,
                max_timesteps=s.timesteps,
                eval_episodes=s.n_eval_episodes,
                eval_freq=s.eval_freq,
            )
            for s in t_cfg.curriculum.stages
        ]
    else:
        # Default: S1-S6
        stage_list = create_curriculum()

    click.echo(f"Running {len(stage_list)} stages: {', '.join(s.name for s in stage_list)}")

    runner = CurriculumRunner(
        base_config=cfg,
        stages=stage_list,
        training_config=t_cfg,
        seed=seed,
        save_dir=output_dir,
    )
    results = runner.run()

    for r in results:
        status = "+" if r.promoted else "x"
        click.echo(
            f"  {status} {r.stage_name}: success={r.success_rate:.1%}, steps={r.timesteps_used}"
        )


# ──────────────────────────────────────────────────────────────────────
# marlin propagate
# ──────────────────────────────────────────────────────────────────────


@app.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output",
    type=click.Path(),
    default="pl_field.png",
    help=(
        "Output path. Image formats (.png/.pdf/.svg) save a PL plot; "
        ".npz saves the raw field (pl_grid, ranges, depths + metadata)."
    ),
)
@click.option("--source-depth", type=float, default=None, help="Override source depth (m).")
@click.option("--receiver-depth", type=float, default=None, help="Override receiver depth (m).")
@click.option("--frequency", type=float, default=None, help="Override frequency (Hz).")
def propagate(
    config_path: str,
    output: str,
    source_depth: float | None,
    receiver_depth: float | None,
    frequency: float | None,
) -> None:
    """Run a single propagation; save a PL image or raw .npz field."""
    from marlin.acoustics.factory import create_propagation
    from marlin.config.loader import load_config
    from marlin.ocean.factory import create_ocean

    cfg = load_config(config_path)
    ocean = create_ocean(cfg.ocean)

    def _depth_of(position_m: object, fallback: float, label: str) -> float:
        if isinstance(position_m, str):  # "random" — only meaningful in the env
            click.echo(
                f"{label} position is 'random' in this config; "
                f"using {fallback:.0f} m (override with --{label}-depth)."
            )
            return fallback
        return float(position_m[2])  # type: ignore[index]

    freq = frequency if frequency is not None else cfg.source.frequency_hz
    s_depth = (
        source_depth
        if source_depth is not None
        else _depth_of(cfg.source.position_m, 500.0, "source")
    )
    r_depth = (
        receiver_depth
        if receiver_depth is not None
        else _depth_of(cfg.platform.position_m, 100.0, "receiver")
    )

    total_range = ocean.x_size
    mid_y = ocean.y_size / 2.0
    ocean_slice = ocean.get_slice(
        start_xy=(0.0, mid_y),
        end_xy=(total_range, mid_y),
        resolution=cfg.propagation.slice_resolution_m,
        source_depth=s_depth,
        receiver_depth=r_depth,
    )

    prop = create_propagation(cfg.propagation)
    result = prop.run(ocean_slice, freq, s_depth, r_depth)
    click.echo(
        f"{result.model_name}: PL at receiver = {result.pl_at_receiver:.1f} dB "
        f"({result.runtime_s:.3f} s)"
    )

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.suffix.lower() == ".npz":
        import numpy as np

        np.savez_compressed(
            out,
            pl_grid=result.pl_grid,
            ranges=result.ranges,
            depths=result.depths,
            bathymetry=result.bathymetry_section,
            frequency_hz=freq,
            source_depth_m=s_depth,
            receiver_depth_m=r_depth,
            pl_at_receiver_db=result.pl_at_receiver,
            model_name=result.model_name,
        )
        click.echo(f"Saved PL field data to {out}")
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    r_km = result.ranges / 1000
    ax.pcolormesh(
        r_km,
        result.depths,
        result.pl_grid.T,
        cmap="viridis_r",
        vmin=20,
        vmax=120,
        shading="auto",
    )
    ax.set_xlabel("Range (km)")
    ax.set_ylabel("Depth (m)")
    ax.set_ylim(result.depths[-1], 0)
    ax.set_title(f"PL @ {freq} Hz (source {s_depth} m, receiver {r_depth} m)")
    fig.colorbar(ax.collections[0], ax=ax, label="PL (dB)")
    fig.tight_layout()
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    click.echo(f"Saved PL field plot to {out}")


# ──────────────────────────────────────────────────────────────────────
# marlin download
# ──────────────────────────────────────────────────────────────────────


_REGIONS = {
    "atlantic": {"lat_min": 30, "lat_max": 50, "lon_min": -60, "lon_max": -10},
    "mediterranean": {"lat_min": 30, "lat_max": 46, "lon_min": -6, "lon_max": 36},
    "pacific": {"lat_min": 10, "lat_max": 50, "lon_min": 120, "lon_max": 180},
}


@app.command()
@click.option(
    "--region",
    "-r",
    type=click.Choice(list(_REGIONS.keys())),
    default="atlantic",
    help="Predefined region.",
)
@click.option("--lat-min", type=float, default=None)
@click.option("--lat-max", type=float, default=None)
@click.option("--lon-min", type=float, default=None)
@click.option("--lon-max", type=float, default=None)
@click.option("--output-dir", "-o", type=click.Path(), default="cmems_data")
@click.option("--save-cache/--no-cache", default=True, help="Save SSP cache .npz.")
def download(
    region: str,
    lat_min: float | None,
    lat_max: float | None,
    lon_min: float | None,
    lon_max: float | None,
    output_dir: str,
    save_cache: bool,
) -> None:
    """Download CMEMS ocean data for a region."""
    from marlin.data.cache import SSPCache
    from marlin.data.cmems import download_cmems_ssp

    bounds = _REGIONS[region].copy()
    if lat_min is not None:
        bounds["lat_min"] = lat_min
    if lat_max is not None:
        bounds["lat_max"] = lat_max
    if lon_min is not None:
        bounds["lon_min"] = lon_min
    if lon_max is not None:
        bounds["lon_max"] = lon_max

    data = download_cmems_ssp(output_dir=output_dir, **bounds)
    click.echo(
        f"Downloaded {len(data.times)} time steps, "
        f"{len(data.depths)} depths, "
        f"{len(data.latitudes)}×{len(data.longitudes)} grid"
    )

    if save_cache:
        cache = SSPCache(Path(output_dir) / "ssp_cache.npz")
        Nt, Nd, Nlat, Nlon = data.sound_speed.shape
        import numpy as np

        profiles = data.sound_speed.reshape(Nt * Nlat * Nlon, Nd)
        valid = ~np.any(np.isnan(profiles), axis=1)
        cache.build_from_array(data.depths, profiles[valid])
        cache.save()
        click.echo(f"Saved SSP cache ({cache.n_profiles} profiles)")


# ──────────────────────────────────────────────────────────────────────
# marlin figures
# ──────────────────────────────────────────────────────────────────────


@app.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(),
    default="figures",
    help="Output directory for figures.",
)
@click.option(
    "--format", "fmt", type=click.Choice(["png", "pdf", "svg"]), default="png"
)
def figures(config_path: str, output_dir: str, fmt: str) -> None:
    """Generate publication-quality figures from a config."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from marlin.acoustics.factory import create_propagation
    from marlin.config.loader import load_config
    from marlin.ocean.factory import create_ocean

    cfg = load_config(config_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ocean = create_ocean(cfg.ocean)

    # --- Figure 1: Bathymetry ---
    x_vals = np.linspace(0, ocean.x_size, 200)
    y_vals = np.linspace(0, ocean.y_size, 200)
    bathy = np.array([[ocean.get_bathymetry_at(x, y) for y in y_vals] for x in x_vals])

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.pcolormesh(
        x_vals / 1000, y_vals / 1000, bathy.T, cmap="terrain", shading="auto"
    )
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Bathymetry")
    fig.colorbar(im, ax=ax, label="Depth (m)")
    fig.tight_layout()
    fig.savefig(str(out / f"bathymetry.{fmt}"), dpi=200)
    plt.close(fig)

    # --- Figure 2: SSP ---
    mid_x = ocean.x_size / 2.0
    mid_y = ocean.y_size / 2.0
    depths, ssp = ocean.get_ssp_at(mid_x, mid_y)

    fig, ax = plt.subplots(figsize=(5, 8))
    ax.plot(ssp, depths, "b-", linewidth=2)
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Sound Speed Profile")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out / f"ssp.{fmt}"), dpi=200)
    plt.close(fig)

    # --- Figure 3: PL field ---
    s_depth = cfg.source.position_m[2] if len(cfg.source.position_m) > 2 else 500.0
    r_depth = cfg.platform.position_m[2] if len(cfg.platform.position_m) > 2 else 100.0
    total_range = ocean.x_size
    ocean_slice = ocean.get_slice(
        start_xy=(0.0, mid_y),
        end_xy=(total_range, mid_y),
        resolution=cfg.propagation.slice_resolution_m,
        source_depth=s_depth,
        receiver_depth=r_depth,
    )
    prop = create_propagation(cfg.propagation)
    result = prop.run(ocean_slice, cfg.source.frequency_hz, s_depth, r_depth)

    fig, ax = plt.subplots(figsize=(12, 6))
    r_km = result.ranges / 1000
    ax.pcolormesh(
        r_km,
        result.depths,
        result.pl_grid.T,
        cmap="viridis_r",
        vmin=20,
        vmax=120,
        shading="auto",
    )
    ax.set_xlabel("Range (km)")
    ax.set_ylabel("Depth (m)")
    ax.set_ylim(result.depths[-1], 0)
    ax.set_title(f"Transmission Loss @ {cfg.source.frequency_hz} Hz")
    fig.colorbar(ax.collections[0], ax=ax, label="PL (dB)")
    fig.tight_layout()
    fig.savefig(str(out / f"pl_field.{fmt}"), dpi=200)
    plt.close(fig)

    click.echo(f"Saved 3 figures to {out}/")


# ──────────────────────────────────────────────────────────────────────
# marlin dashboard
# ──────────────────────────────────────────────────────────────────────


@app.command()
@click.option(
    "--root",
    "-r",
    "roots",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Results tree or single run directory (repeatable). "
    "Default: every experiments/*/results tree found upward of CWD.",
)
@click.option("--filter", "pattern", default="", help="Only runs whose path contains this.")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", "-p", type=int, default=8765, show_default=True)
@click.option(
    "--stale-after",
    type=float,
    default=90.0,
    show_default=True,
    help="Minutes without a new evaluation before a run is flagged stale.",
)
def dashboard(
    roots: tuple[Path, ...],
    pattern: str,
    host: str,
    port: int,
    stale_after: float,
) -> None:
    """Serve the live training dashboard (curves, episodes, environments)."""
    from marlin.dashboard.server import serve

    resolved = list(roots)
    if not resolved:
        # Find experiments/*/results trees at or above the working directory.
        cwd = Path.cwd().resolve()
        for base in (cwd, *cwd.parents):
            hits = sorted((base / "experiments").glob("*/results"))
            if hits:
                resolved = hits
                break
    if not resolved:
        raise click.UsageError(
            "No results trees found — pass --root explicitly."
        )
    click.echo("Serving runs from:")
    for r in resolved:
        click.echo(f"  {r}")
    raise SystemExit(
        serve(resolved, pattern, host, port, stale_after * 60.0)
    )


if __name__ == "__main__":
    app()
