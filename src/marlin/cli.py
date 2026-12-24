"""Command line: ``marlin``."""

from __future__ import annotations

import json
from typing import Any

import click
import numpy as np

from marlin import __version__


@click.group()
@click.version_option(__version__)
def main() -> None:
    """MARLIN: ocean acoustic simulation for reinforcement learning."""


@main.command()
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option("--steps", default=10, show_default=True, help="Steps to run with random actions.")
@click.option("--seed", default=0, show_default=True)
@click.option(
    "--set",
    "changes",
    multiple=True,
    metavar="PATH=VALUE",
    help="Change one value of the scenario, for example network.model.frequencies=1; repeatable.",
)
def check(scenario: str, steps: int, seed: int, changes: tuple[str, ...]) -> None:
    """Validate SCENARIO, build it and step it with random actions."""
    from marlin.config import make, override
    from marlin.realism import audit

    env = make(override(scenario, dict(_change(c) for c in changes)) if changes else scenario)
    findings = audit(env.world, env.task)
    env.reset(seed=seed)
    for agent in env.possible_agents:
        env.action_space(agent).seed(seed)
    taken = 0
    while env.agents and taken < steps:
        env.step({a: env.action_space(a).sample() for a in env.agents})
        taken += 1
    click.echo(
        json.dumps(
            {
                "agents": env.possible_agents,
                "observation_size": {
                    a: int(np.prod(env.observation_space(a).shape or ()))
                    for a in env.possible_agents
                },
                "steps_run": taken,
                "propagation_solves": env.world.propagation.solves,
                "privileged_information": findings.privileged,
                "assumed_knowledge": findings.assumed,
            },
            indent=2,
        )
    )


def _change(text: str) -> tuple[str, Any]:
    """Split ``path=value``; the value is JSON, or a plain string when it is not."""
    path, equals, value = text.partition("=")
    if not equals:
        raise click.BadParameter(f"'{text}' is not PATH=VALUE", param_hint="--set")
    try:
        return path, json.loads(value)
    except json.JSONDecodeError:
        return path, value


@main.command("field")
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", required=True, type=click.Path(dir_okay=False), help="A .png or .npz file.")
@click.option("--frequency", default=100.0, show_default=True, help="Hz.")
@click.option("--source-depth", default=100.0, show_default=True, help="Metres.")
@click.option("--from", "start", nargs=2, type=float, help="Source position x y (km).")
@click.option("--to", "end", nargs=2, type=float, help="End of the section x y (km).")
@click.option("--spacing", default=50.0, show_default=True, help="Range spacing of the inputs (m).")
@click.option(
    "--model", default=None, help="A model from 'marlin parts', in place of the scenario's own."
)
def loss_field(
    scenario: str, out: str, frequency: float, source_depth: float,
    start: tuple[float, float] | None, end: tuple[float, float] | None, spacing: float,
    model: str | None,
) -> None:  # fmt: skip
    """Propagation loss over range and depth in the ocean of SCENARIO.

    The section runs along the middle of the domain unless --from and --to
    are given. A .npz file holds the ranges, the depths, the loss and the
    inputs; a .png file is a plot of them.
    """
    from marlin.config import build_world, load_scenario
    from marlin.propagation.base import MODELS

    world = build_world(load_scenario(scenario))
    ocean = world.ocean
    solver = world.propagation.model if model is None else MODELS.create(model)
    first = (0.0, ocean.y_size / 2) if not start else (start[0] * 1e3, start[1] * 1e3)
    last = (ocean.x_size, ocean.y_size / 2) if not end else (end[0] * 1e3, end[1] * 1e3)
    if not (ocean.contains((*first, 0.0)) and ocean.contains((*last, 0.0))):
        raise click.UsageError(
            f"the section leaves the domain, {ocean.x_size / 1e3:g} by {ocean.y_size / 1e3:g} km"
        )
    section = ocean.section(first, last, spacing)
    if not 0.0 < source_depth < float(section.water_depth[0]):
        raise click.UsageError(
            f"the source must be in the water, which is {section.water_depth[0]:g} m deep there"
        )
    solved = solver.solve(section, frequency, source_depth)
    if out.endswith(".npz"):
        np.savez_compressed(
            out,
            range_m=solved.ranges,
            depth_m=solved.depths,
            loss_db=solved.loss_db,
            frequency_hz=frequency,
            source_depth_m=source_depth,
            section_range_m=section.ranges,
            water_depth_m=section.water_depth,
            section_depth_m=section.depths,
            sound_speed_m_s=section.sound_speed,
        )
    else:
        try:
            from marlin.plot.field import plot_field
        except ImportError as error:  # pragma: no cover - depends on the installation
            raise click.ClickException("a figure needs matplotlib: the 'plot' extra") from error

        plot_field(solved, section, out)
    click.echo(f"{solved.model}: {solved.runtime_s:.2f} s, written to {out}")


@main.command()
def parts() -> None:
    """List every registered part a scenario can name."""
    import marlin.config  # noqa: F401 - imports register the built-in parts
    from marlin.acoustics.detection import DETECTORS
    from marlin.acoustics.noise import NOISE
    from marlin.atmosphere.wind import WINDS
    from marlin.comms.network import NETWORKS
    from marlin.data.layers import LAYERS
    from marlin.localisation.base import ESTIMATORS
    from marlin.ocean.base import OCEANS
    from marlin.ocean.currents import CURRENTS
    from marlin.platforms.actions import ACTIONS
    from marlin.platforms.behaviour import BEHAVIOURS
    from marlin.platforms.dynamics import DYNAMICS
    from marlin.platforms.navigation import NAVIGATORS
    from marlin.platforms.placement import PLACEMENTS
    from marlin.propagation.base import MODELS
    from marlin.sensors.base import SENSORS
    from marlin.tasks.base import TASKS
    from marlin.tasks.observations import OBSERVATIONS
    from marlin.tasks.rewards import REWARDS

    for registry in (
        OCEANS,
        CURRENTS,
        WINDS,
        LAYERS,
        MODELS,
        NOISE,
        DETECTORS,
        DYNAMICS,
        ACTIONS,
        NAVIGATORS,
        BEHAVIOURS,
        PLACEMENTS,
        SENSORS,
        NETWORKS,
        ESTIMATORS,
        TASKS,
        OBSERVATIONS,
        REWARDS,
    ):
        click.echo(f"{registry.kind}: {', '.join(registry.names())}")


@main.command()
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", required=True, type=click.Path(file_okay=False), help="Output directory.")
@click.option("--steps", default=2_000_000, show_default=True, help="Environment steps.")
@click.option("--envs", default=16, show_default=True, help="Parallel environments.")
@click.option("--seed", default=0, show_default=True)
@click.option("--batched", is_flag=True, help="Step all environments as arrays (much faster).")
@click.option("--workers", default=1, show_default=True, help="Processes for --batched.")
@click.option("--rollout", default=256, show_default=True, help="Steps per update.")
@click.option("--entropy", default=0.01, show_default=True, help="Weight of the entropy bonus.")
@click.option("--hidden", default=128, show_default=True, help="Width of the network layers.")
@click.option("--epochs", default=5, show_default=True, help="Passes over each batch.")
@click.option("--learning-rate", default=3e-4, show_default=True, help="Optimiser step size.")
@click.option(
    "--settle",
    default=0,
    show_default=True,
    help="Steps at the end over which the learning rate falls evenly to zero.",
)
@click.option("--minibatch", default=4096, show_default=True, help="Samples per gradient step.")
@click.option(
    "--start",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Saved policy to continue from.",
)
@click.option(
    "--teacher",
    nargs=2,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="For a tracker-free scenario: a scenario with trackers and a policy trained on it, "
    "which the network is fitted to in place of reinforcement.",
)
@click.option(
    "--teacher-flies",
    default=3_000_000,
    show_default=True,
    help="Steps over which the teacher's share of the flying falls to none.",
)
def train(
    scenario: str,
    out: str,
    steps: int,
    envs: int,
    seed: int,
    batched: bool,
    workers: int,
    rollout: int,
    entropy: float,
    hidden: int,
    epochs: int,
    learning_rate: float,
    settle: int,
    minibatch: int,
    start: str | None,
    teacher: tuple[str, str] | None,
    teacher_flies: int,
) -> None:
    """Train a shared policy on SCENARIO with multi-agent PPO.

    A scenario whose agents carry a 'policy_estimate' in place of a tracker
    is trained with the recurrent network that also localises and chooses
    when to transmit.
    """
    from pathlib import Path

    from marlin.train.mappo import MappoConfig
    from marlin.train.mappo import train as run

    config = MappoConfig(
        total_steps=steps,
        n_envs=envs,
        seed=seed,
        rollout_steps=rollout,
        entropy=entropy,
        hidden=hidden,
        epochs=epochs,
        learning_rate=learning_rate,
        settle_steps=settle,
        minibatch_size=minibatch,
    )
    if teacher is not None:
        from marlin.train.taught import train_taught

        policy = train_taught(
            scenario,
            teacher[0],
            teacher[1],
            out,
            config,
            workers=workers,
            start=start,
            teacher_flies_steps=teacher_flies,
        )
    elif '"policy_estimate"' in Path(scenario).read_text():
        from marlin.train.recurrent import train_recurrent

        policy = train_recurrent(scenario, out, config, workers=workers, start=start)
    else:
        policy = run(
            scenario,
            out,
            config,
            backend="batched" if batched else "process",
            workers=workers,
            start=start,
        )
    click.echo(f"policy written to {policy}")


@main.command()
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", required=True, type=click.Path(file_okay=False), help="Output directory.")
@click.option(
    "--dir",
    "shared",
    type=click.Path(file_okay=False),
    help="Shared directory for actors on other machines; without it, actors are local processes.",
)
@click.option(
    "--actors", default=4, show_default=True, help="Local actor processes (without --dir)."
)
@click.option("--envs", default=8, show_default=True, help="Environments per local actor.")
@click.option("--batched", is_flag=True, help="Local actors step their environments as arrays.")
@click.option("--steps", default=2_000_000, show_default=True, help="Environment steps.")
@click.option("--batch", default=4096, show_default=True, help="Environment steps per update.")
@click.option("--chunk", default=64, show_default=True, help="Steps per chunk of experience.")
@click.option("--seed", default=0, show_default=True)
def learner(
    scenario: str, out: str, shared: str | None, actors: int, envs: int, batched: bool,
    steps: int, batch: int, chunk: int, seed: int,
) -> None:  # fmt: skip
    """Train SCENARIO with actors that run apart from the learner.

    With --dir, start actors anywhere that can see the directory with
    'marlin actor'; the run ends when the step budget is used.
    """
    from marlin.train.distributed import DirectoryTransport, run_learner, train_distributed
    from marlin.train.mappo import MappoConfig

    config = MappoConfig(total_steps=steps, n_envs=1, rollout_steps=batch, seed=seed)
    if shared is None:
        backend = "batched" if batched else "serial"
        policy = train_distributed(scenario, out, config, actors, envs, backend, chunk)
    else:
        policy = run_learner(DirectoryTransport(shared), scenario, out, config, chunk)
    click.echo(f"policy written to {policy}")


@main.command()
@click.option(
    "--dir",
    "shared",
    required=True,
    type=click.Path(file_okay=False),
    help="The learner's shared directory.",
)
@click.option("--envs", default=8, show_default=True, help="Environments in this actor.")
@click.option("--batched", is_flag=True, help="Step the environments as arrays.")
@click.option("--seed", default=None, type=int, help="Defaults to a value unique to this process.")
def actor(shared: str, envs: int, batched: bool, seed: int | None) -> None:  # fmt: skip
    """Gather experience for the learner that owns the shared directory."""
    import os
    from pathlib import Path

    from marlin.train.distributed import DirectoryTransport, Job, run_actor

    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    job = Job.load(Path(shared))
    sent = run_actor(
        DirectoryTransport(shared), job, envs, "batched" if batched else "serial", seed
    )
    click.echo(f"actor finished after {sent} chunks")


@main.command()
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--policy",
    "policies",
    multiple=True,
    required=True,
    help="A baseline name, a policy.pt file, or hand_over:<policy.pt>[:<spread m>]; repeatable.",
)
@click.option("--episodes", default=256, show_default=True)
@click.option("--seed", default=1000, show_default=True)
@click.option("--out", type=click.Path(dir_okay=False), help="Write the full results as JSON.")
@click.option(
    "--trace", default=0, show_default=True, help="Episodes whose tracks are kept in --out."
)
@click.option(
    "--plot",
    type=click.Path(dir_okay=False),
    help="Draw the error before and after the first detection, and the time each phase takes.",
)
def evaluate(
    scenario: str, policies: tuple[str, ...], episodes: int, seed: int, out: str | None, trace: int,
    plot: str | None,
) -> None:  # fmt: skip
    """Compare policies on SCENARIO over the same episodes.

    Baselines: random, greedy (steer at the belief), infotaxis,
    space_aware_infotaxis (level headings), space_aware_infotaxis_dive (every
    climb and dive too), space_aware_infotaxis_standoff (level headings, and
    keeps the distance to the source that the task asks for). Localisation
    scenarios the batched environment can run.
    """
    import json
    from pathlib import Path

    from marlin.baselines import evaluate as run
    from marlin.baselines import named_policy

    if plot:
        _needs_matplotlib()
        trace = episodes
    results = {}
    for name in policies:
        policy = named_policy(name, scenario)
        results[name] = run(scenario, policy, episodes, seed, trace)
        r = results[name]
        timed = r["length_when_successful"]
        click.echo(
            f"{name}: success {r['success']:.3f} +- {r['success_se']:.3f}, "
            f"steps {r['length']:.1f} +- {r['length_se']:.1f}, "
            f"steps when successful {'n/a' if timed is None else format(timed, '.1f')}, "
            f"error {r['localisation_error_m']:.0f} m, return {r['return']:.2f}"
        )
    if out:
        Path(out).write_text(json.dumps(results))
    if plot:
        from marlin.config import load_scenario
        from marlin.plot import plot_phases

        plot_phases(results, plot, load_scenario(scenario).time_step_s)
        click.echo(f"written to {plot}")


@main.command()
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--policy",
    default="space_aware_infotaxis",
    show_default=True,
    help="A baseline's name or the path of a saved policy.",
)
@click.option("--seed", default=0, show_default=True, help="Which episode to show.")
@click.option("--out", default="episode.gif", show_default=True, help="A .gif or .mp4 file.")
@click.option("--every", default=1, show_default=True, help="Draw one step in this many.")
def animate(scenario: str, policy: str, seed: int, out: str, every: int) -> None:
    """Video of one episode of SCENARIO: map, sound field and localisation error.

    For the localisation scenarios that ``marlin evaluate`` can run. A .mp4
    needs ffmpeg.
    """
    from pathlib import Path
    from shutil import which

    from marlin.baselines import named_policy

    _needs_matplotlib()
    if out.endswith(".mp4") and which("ffmpeg") is None:
        raise click.ClickException("a .mp4 needs ffmpeg; name the file .gif to do without")
    from marlin.plot import animate_episode, record_episode

    episode = record_episode(scenario, named_policy(policy, scenario), seed)
    title = f"{Path(scenario).stem}, {Path(policy).stem}, episode {seed}"
    animate_episode(episode, out, title, every=every)
    found = "succeeded" if episode["summary"]["success"] else "did not succeed"
    click.echo(f"the search {found} in {len(episode['frames'])} steps; written to {out}")


@main.command()
@click.argument("scenario", type=click.Path(exists=True, dir_okay=False))
@click.option("--policy", default="space_aware_infotaxis", show_default=True)
@click.option("--episodes", default=1, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--out", type=click.Path(dir_okay=False), help="Every message as a .csv table.")
@click.option("--plot", type=click.Path(dir_okay=False), help="Draw who hears whom, as a .png.")
def comms(
    scenario: str, policy: str, episodes: int, seed: int, out: str | None, plot: str | None
) -> None:
    """Every message of SCENARIO: who sent it, who heard it, and why not."""
    from marlin.baselines import named_policy
    from marlin.comms.log import plot_messages, record_messages, summarise, write_csv

    if plot:
        _needs_matplotlib()

    log = record_messages(scenario, named_policy(policy, scenario), seed, episodes)
    click.echo(summarise(log))
    if out:
        write_csv(log, out)
        click.echo(f"written to {out}")
    if plot:
        plot_messages(log, plot)
        click.echo(f"written to {plot}")


@main.command()
@click.argument("runs", nargs=-1, required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--out", default="training.png", show_default=True)
def curves(runs: tuple[str, ...], out: str) -> None:
    """Training curves of the folders RUNS that ``marlin train`` wrote."""
    from pathlib import Path

    _needs_matplotlib()
    from marlin.plot import plot_training

    plot_training({Path(run).name: Path(run) / "progress.jsonl" for run in runs}, out)
    click.echo(f"written to {out}")


def _needs_matplotlib() -> None:
    from importlib.util import find_spec

    if find_spec("matplotlib") is None:  # pragma: no cover - depends on the installation
        raise click.ClickException("a figure needs matplotlib: the 'plot' extra")
