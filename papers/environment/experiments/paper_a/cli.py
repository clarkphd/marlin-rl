"""Command line of the paper's experiments: ``python -m experiments.paper_a``.

list [--kind K]            the steps, what each makes and what it needs
status                     where things are read and written, and which steps can run now
run <step> [options]       one step; ``run <step> --help`` shows its own options
run-all [--light]          every step whose inputs are present, in order; with --light only
                           the quick ones, and the redraw of the others from stored results
train <name> [--seed N]    one training run (``train --help``)
manifest [--write]         check the stored runs against ``MANIFEST.sha256``
"""

from __future__ import annotations

import argparse
import importlib
import sys
import textwrap
import time

from . import paths
from .registry import INPUTS, KINDS, STEPS, Step, has_results, missing, step


def _print_steps(steps: list[Step]) -> None:
    width = max(len(s.name) for s in steps)
    for kind in KINDS:
        group = [s for s in steps if s.kind == kind]
        if not group:
            continue
        print(f"\n{KINDS[kind]}")
        for s in group:
            print(f"  {s.name:<{width}}  {s.cost:<5}  {s.makes}")
            if s.needs:
                print(f"  {'':<{width}}         needs: {', '.join(s.needs)}")
            if s.redraw:
                print(f"  {'':<{width}}         from stored results: {' '.join(s.redraw)}")


def cmd_list(args) -> int:
    steps = [s for s in STEPS if args.kind in (None, s.kind)]
    _print_steps(steps)
    print("\nRun one with:  python -m experiments.paper_a run <step> [--help]")
    return 0


def cmd_status(_args) -> int:
    print("Locations")
    for label, path in (
        ("training runs", paths.RESULTS_ROOT),
        ("output", paths.OUTPUT),
        ("downloaded inputs", paths.CACHE),
        ("reference codes", paths.REFERENCE_CODES),
    ):
        print(f"  {label:<18} {path}")
    print("\nInputs")
    for name, item in INPUTS.items():
        print(f"  {'present' if item.present() else 'absent ':<8} {name:<16} {item.what}")
        if not item.present():
            print(f"  {'':<8} {'':<16} -> {item.how}")
    print("\nSteps")
    width = max(len(s.name) for s in STEPS)
    for s in STEPS:
        lacking = missing(s)
        state = "ready" if not lacking else "needs " + ", ".join(lacking)
        if has_results(s):
            state += "; results stored"
        print(f"  {s.name:<{width}}  {s.cost:<5}  {state}")
    print(
        "\nThe nine-site steps also download each site's CMEMS field on first use "
        "(Copernicus Marine account)."
    )
    return 0


def _run(s: Step, argv: list[str]) -> None:
    module = importlib.import_module(f"{__package__}.{s.module}")
    module.main([*s.options, *argv])


def cmd_run(args) -> int:
    s = step(args.step)
    wants_help = any(a in ("-h", "--help") for a in args.options)
    lacking = [] if wants_help else missing(s)
    if lacking:
        # With options of its own a step may not need everything (a redraw, a subset), so it is tried.
        print(
            f"{s.name} needs:" if args.options else f"{s.name} cannot run yet; it needs:",
            file=sys.stderr,
        )
        for name in lacking:
            how = (
                INPUTS[name].how if name in INPUTS else f"python -m experiments.paper_a run {name}"
            )
            print(f"  {name}: {how}", file=sys.stderr)
        if not args.options:
            return 1
    _run(s, args.options)
    return 0


def cmd_run_all(args) -> int:
    """Run the steps in order. A step that is not run in full (inputs missing, or
    heavy under ``--light``) is redrawn from its stored results where it has them."""
    chosen = [s for s in STEPS if s.in_run_all and args.kind in (None, s.kind)]
    done, skipped, failed = 0, [], []
    for s in chosen:
        lacking = missing(s)
        if not lacking and (s.cost == "light" or not args.light):
            options, label = [], s.name
        elif s.redraw and has_results(s):
            options, label = list(s.redraw), f"{s.name} {' '.join(s.redraw)}"
        else:
            skipped.append(
                (s, "needs " + ", ".join(lacking) if lacking else "heavy; run it without --light")
            )
            continue
        print(f"\n=== {label}", flush=True)
        start = time.time()
        try:
            _run(s, options)
        except (Exception, SystemExit) as error:
            failed.append((s, error))
            print(f"=== {label} FAILED: {error!r}", flush=True)
            continue
        done += 1
        print(f"=== {label} done in {time.time() - start:.0f} s", flush=True)
    print()
    for s, why in skipped:
        print(f"skipped {s.name}: {why}")
    for s, error in failed:
        print(f"failed  {s.name}: {error!r}")
    print(f"{done} of {len(chosen)} steps run; output in {paths.OUTPUT}")
    return 1 if failed else 0


def _description() -> str:
    """The module docstring with its command list indented, for ``--help``."""
    title, _, commands = (__doc__ or "").partition("\n\n")
    return f"{title}\n\n{textwrap.indent(commands, '    ')}"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # ``train`` and ``manifest`` have their own parsers; hand the rest of the line over.
    if argv[:1] == ["train"]:
        from .training import run as training

        training.main(argv[1:])
        return 0
    if argv[:1] == ["manifest"]:
        from . import manifest

        return manifest.main(argv[1:])

    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a",
        description=_description(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("list", help="the steps, what each makes and what it needs")
    p.add_argument("--kind", choices=list(KINDS), default=None)
    p.set_defaults(run=cmd_list)

    p = sub.add_parser("status", help="locations, inputs present, and which steps can run now")
    p.set_defaults(run=cmd_status)

    p = sub.add_parser("run", help="run one step", add_help=False)
    p.add_argument("step", choices=[s.name for s in STEPS], metavar="step")
    p.add_argument("options", nargs=argparse.REMAINDER, help="options of the step itself")
    p.set_defaults(run=cmd_run)

    p = sub.add_parser("run-all", help="run every step whose inputs are present")
    p.add_argument(
        "--light",
        action="store_true",
        help="quick steps in full; the others only redrawn from their stored results",
    )
    p.add_argument("--kind", choices=list(KINDS), default=None)
    p.set_defaults(run=cmd_run_all)

    sub.add_parser("train", help="one training run (see train --help)")
    sub.add_parser("manifest", help="check the stored runs against MANIFEST.sha256")

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
