#!/usr/bin/env python3
"""Pull the data behind a paper, draw its figures and repeat its training.

    python papers/reproduce.py list                      the papers, and what each needs
    python papers/reproduce.py list environment          the figures of one paper
    python papers/reproduce.py setup environment         make the paper's own Python environment
    python papers/reproduce.py pull environment          download and check its stored data
    python papers/reproduce.py figures environment       draw every figure whose inputs are here
    python papers/reproduce.py figures environment learning strategies
    python papers/reproduce.py train environment         the training runs; add a name to start one
    python papers/reproduce.py check environment         compare with the stored numbers

Data that has to come from its owner (papers/DATA.md goes through each source):

    python papers/reproduce.py sediment BST.zip          make the seabed map from the US Navy's database
    python papers/reproduce.py login                     sign in to Copernicus Marine, once
    python papers/reproduce.py store access              test the Copernicus Marine account
    python papers/reproduce.py store fetch               then `store build` and `store check`
    python papers/reproduce.py try                       run the configuration file printed in the MARLIN paper

Every paper has its own environment because the versions of MARLIN behind the papers
share the import name ``marlin``. This file uses only the standard library, and
``papers.json`` beside it holds everything it knows about a paper.

Finished figures are collected in ``papers/output/<paper>/<figure>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from string import Template

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))

from download import download  # noqa: E402

PAPERS = Path(__file__).resolve().parent
OUTPUT = PAPERS / "output"

#: What a figure can need, and how to get it.
NEEDS = {
    "archive": "the stored data of the paper: `reproduce.py pull {paper}`",
    "atl3": "the ATL3 repository: `reproduce.py pull atl3`",
    "gebco": "the GEBCO_2024 grid, sub-ice topography, netCDF, 7.5 GB: papers/DATA.md, section 3",
    "gebco-atl3": "the seabed about ATL3, cut from that grid: `reproduce.py step environment fetch-gebco-atl3`",
    "cmems": "Copernicus Marine fields about ATL3 (free account: papers/DATA.md, section 1): "
    "`reproduce.py step environment fetch-cmems`",
    "sediment": "the US Navy's seabed classes, which are not redistributed here: papers/DATA.md, section 2",
    "sediment-world": "the same: papers/DATA.md, section 2",
    "store": "the 1994 to 2021 sound speed store: `reproduce.py store fetch`, then `store build` "
    "(papers/DATA.md, section 4)",
    "pdflatex": "LaTeX with TikZ: TeX Live or MacTeX",
    "gmt": "GMT 6 and `pip install pygmt` in the atl3 environment",
}


def data_folder() -> Path:
    return Path(os.environ.get("MARLIN_PAPERS_DATA", PAPERS / "data")).expanduser().resolve()


def papers() -> dict[str, dict]:
    return json.loads((PAPERS / "papers.json").read_text(encoding="utf-8"))


def fill(text: str, **more: str) -> str:
    """Put the folders into a string of ``papers.json``."""
    values = {"papers": str(PAPERS), "data": str(data_folder()), **more}
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text


def folder_of(paper: dict, figure: dict | None = None) -> Path:
    folder = (figure or {}).get("folder", paper["folder"])
    return Path(fill(folder)) if folder.startswith("{") else PAPERS / folder


def interpreter(name: str) -> Path:
    """The Python of a paper's own environment."""
    root = (
        Path(os.environ.get("MARLIN_PAPERS_VENVS", PAPERS / ".venvs")).expanduser().resolve() / name
    )
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


#: Inputs that are used when they are where papers/DATA.md puts them.
USUAL_PLACES = {
    "MARLIN_SEDIMENT_DIR": "{data}/sediment",
    "MARLIN_GEBCO": "{data}/gebco/GEBCO_2024_sub_ice_topo.nc",
    "ATL3_ZARR_PATH": "{data}/ocean_store/sound_speed_1994_2021.zarr",
}


def variables(paper: dict) -> dict[str, str]:
    """The environment of a command. A variable that the user has set is kept."""
    env = dict(os.environ)
    for key, value in paper.get("variables", {}).items():
        env.setdefault(key, fill(value))
    for key, value in USUAL_PLACES.items():
        if Path(fill(value)).exists():
            env.setdefault(key, fill(value))
    env.setdefault("MPLBACKEND", "Agg")
    return env


def run(command: list[str], folder: Path, env: dict[str, str], log: Path | None = None) -> int:
    if log is None:
        print("  $ " + " ".join(command), flush=True)
        return subprocess.run(command, cwd=folder, env=env, check=False).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as out:
        out.write("$ " + " ".join(command) + "\n")
        out.flush()
        return subprocess.run(
            command, cwd=folder, env=env, check=False, stdout=out, stderr=subprocess.STDOUT
        ).returncode


# --- what is here ------------------------------------------------------------------------


def present(need: str, name: str, paper: dict, everything: dict) -> bool:
    """Whether an input is on this machine."""
    env = variables(paper)
    if need == "archive":
        return Path(fill(everything[name]["archive"]["marker"])).exists()
    if need == "atl3":
        return (Path(env.get("MARLIN_ATL3_REPO", data_folder() / "atl3")) / "products").is_dir()
    if need == "gebco":
        return Path(env.get("MARLIN_GEBCO", "/nonexistent")).expanduser().exists()
    if need == "gebco-atl3":
        cache = PAPERS / "environment" / "experiments" / "paper_a" / "cache"
        return (
            Path(env.get("MARLIN_PAPER_A_CACHE", cache)).expanduser() / "gebco_atl3_subset.nc"
        ).exists()
    if need == "cmems":
        cache = Path(env.get("MARLIN_CACHE_DIR", Path.home() / ".cache" / "marlin")).expanduser()
        return (cache / "ssp_data" / "atl3_voxel_win").is_dir()
    if need in ("sediment", "sediment-world"):
        file = "stitched_data.npy" if need == "sediment" else "bst2_5min.npz"
        assets = PAPERS / "environment" / "src" / "marlin" / "data" / "assets"
        return (Path(env.get("MARLIN_SEDIMENT_DIR", assets)).expanduser() / file).exists()
    if need == "store":
        return Path(env.get("ATL3_ZARR_PATH", "/nonexistent")).expanduser().exists()
    return shutil.which(need) is not None


def used_by(paper: dict, name: str, item: dict) -> str:
    """The paper whose environment and stored data an item uses."""
    return item.get("environment", name)


def missing(name: str, paper: dict, item: dict, everything: dict) -> list[str]:
    owner = used_by(paper, name, item)
    return [need for need in item.get("needs", []) if not present(need, owner, paper, everything)]


# --- commands ----------------------------------------------------------------------------


def cmd_list(args: argparse.Namespace, everything: dict) -> int:
    if args.paper is None:
        for name, paper in everything.items():
            print(f"{name:<13} {paper['title']}")
            print(
                f"{'':<13} {paper['short']}; {len(paper['figures'])} figure groups, {len(paper['train'])} training runs"
            )
        print("\nNext: python papers/reproduce.py list <paper>")
        return 0
    paper = everything[args.paper]
    print(f"{paper['title']}\n")
    wanted: set[str] = set()
    for figure in paper["figures"]:
        lacking = missing(args.paper, paper, figure, everything)
        wanted.update(lacking)
        state = "ready" if not lacking else "needs " + ", ".join(lacking)
        slow = " (slow)" if figure.get("heavy") else ""
        print(
            f"  {figure['id']:<20} Fig. {figure['number']:<16} {figure['title'] + slow:<72} {state}"
        )
    if paper.get("not_drawn"):
        print(f"\n{paper['not_drawn']}")
    if wanted:
        print("\nTo get what is missing:")
        for need in sorted(wanted):
            print(f"  {need:<9} {fill(NEEDS[need], paper=args.paper)}")
    return 0


def cmd_setup(args: argparse.Namespace, everything: dict) -> int:
    paper = everything[args.paper]
    for name in paper.get("uses", [args.paper]):
        target, folder = everything[name], folder_of(everything[name])
        if not folder.exists():
            print(f"{folder} is not here: run `python papers/reproduce.py pull {name}` first")
            return 1
        python = interpreter(name)
        root = python.parents[1]
        uv = shutil.which("uv")
        if not python.exists():
            exact = target["python"].startswith("==")
            if uv:
                make = [uv, "venv", "--python", target["python"], str(root)]
            elif exact and f"{sys.version_info[0]}.{sys.version_info[1]}" not in target["python"]:
                print(
                    f"{name} needs Python {target['python']}. Run this file with that Python, or install uv."
                )
                return 1
            else:
                make = [sys.executable, "-m", "venv", str(root)]
            if run(make, folder, dict(os.environ)):
                return 1
        pip = (
            [uv, "pip", "install", "--python", str(python)]
            if uv
            else [str(python), "-m", "pip", "install"]
        )
        for arguments in target["install"]:
            if run([*pip, *arguments], folder, dict(os.environ)):
                return 1
        print(f"{name}: ready in {root}")
    return 0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def clone(repository: dict, target: Path) -> int:
    """Fetch one commit of a repository."""
    if (target / ".git").exists():
        print(f"{target} is already here")
        return 0
    target.mkdir(parents=True, exist_ok=True)
    for command in (
        ["git", "init", "-q"],
        ["git", "fetch", "-q", "--depth", "1", repository["url"], repository["commit"]],
        ["git", "checkout", "-q", "FETCH_HEAD"],
    ):
        if run(command, target, dict(os.environ)):
            shutil.rmtree(
                target / ".git", ignore_errors=True
            )  # so that the next attempt starts again
            return 1
    return 0


def unpack(archive: dict, source: Path | None) -> int:
    """Download, check and unpack the parts of an archive described in ``papers.json``."""
    target = Path(fill(archive["unpack"]))
    downloads = source or data_folder() / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    for part in archive["parts"]:
        file = downloads / part["name"]
        if not file.exists():
            if source or not archive["url"]:
                print(f"{part['name']} is not in {downloads}.")
                if not archive["url"]:
                    print(
                        "The archive has no public address yet: get the parts from the authors and use --from FOLDER."
                    )
                return 1
            print(f"downloading {part['name']}")
            if not download(f"{archive['url']}/{part['name']}", file):
                return 1
        if part["sha256"] is None:
            print(f"warning: no checksum is recorded for {part['name']}; it is unpacked unchecked")
        elif sha256(file) != part["sha256"]:
            print(f"{file} does not match its checksum: delete it and pull again")
            return 1
        print(f"unpacking {part['name']} into {target}")
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(file) as tar:
            if not hasattr(tarfile, "data_filter"):
                print(
                    "This Python cannot unpack an archive safely; use 3.10.12, 3.11.4, 3.12 or later."
                )
                return 1
            tar.extractall(target, filter="data")
    return 0


def cmd_pull(args: argparse.Namespace, everything: dict) -> int:
    source = args.source.expanduser().resolve() if args.source else None
    not_pulled = []
    for name in everything[args.paper].get("uses", [args.paper]):
        paper = everything[name]
        print(f"{name}:")
        if "repository" in paper:
            failed = clone(paper["repository"], folder_of(paper))
        elif "fetch" in paper["archive"]:
            command = [
                part.replace("{python}", sys.executable) for part in paper["archive"]["fetch"]
            ]
            failed = run(
                command + (["--from", str(source)] if source else []),
                folder_of(paper),
                dict(os.environ),
            )
        else:
            failed = unpack(paper["archive"], source)
        if failed:
            not_pulled.append(name)
    print("not pulled: " + ", ".join(not_pulled) if not_pulled else "done")
    return 1 if not_pulled else 0


def command_of(item: dict, name: str, paper: dict, **more: str) -> list[str]:
    python = str(interpreter(used_by(paper, name, item)))
    return [fill(part, python=python, **more) for part in item["run"]]


def need_environment(name: str, paper_name: str) -> bool:
    if interpreter(name).exists():
        return False
    print(
        f"The {name} environment is not here: run `python papers/reproduce.py setup {paper_name}` first"
    )
    return True


def prepare(name: str, everything: dict) -> int:
    """Run the step that a paper's figures share, once."""
    first = everything[name].get("first")
    if not first or Path(fill(first["marker"])).exists():
        return 0
    print(f"{name}: {first['what']}", flush=True)
    log = OUTPUT / "logs" / f"{name}_first.log"
    if run(
        command_of(first, name, everything[name]),
        folder_of(everything[name]),
        variables(everything[name]),
        log,
    ):
        print(f"  some steps failed; see {log}")
    return 0


def collect(figure: dict, paper: dict, into: Path) -> None:
    """Copy drawings of another paper to the names that this one gives them."""
    env = variables(paper)
    for pattern, target in figure.get("copy", []):
        source = Path(Template(fill(pattern)).substitute(env))
        for file in sorted(source.parent.glob(source.name)):
            place = into / target / file.name if target.endswith("/") else into / target
            place.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, place)


def last_line(log: Path) -> str:
    lines = [
        line.strip()
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    return lines[-1][:200] if lines else ""


def cmd_figures(args: argparse.Namespace, everything: dict) -> int:
    paper = everything[args.paper]
    known = {figure["id"]: figure for figure in paper["figures"]}
    unknown = [name for name in args.figure if name not in known]
    if unknown:
        print(
            f"unknown figure: {', '.join(unknown)}. `python papers/reproduce.py list {args.paper}` names them."
        )
        return 2
    chosen = [known[name] for name in args.figure] or [
        f for f in paper["figures"] if args.slow or not f.get("heavy")
    ]
    drawn, skipped, failed = [], [], []
    for figure in chosen:
        owner = used_by(paper, args.paper, figure)
        # A figure asked for by name is tried in any case, and its own error is shown.
        lacking = [] if args.figure else missing(args.paper, paper, figure, everything)
        if lacking:
            skipped.append((figure, lacking))
            continue
        if need_environment(owner, args.paper):
            return 1
        if "archive" in figure.get("needs", []):
            prepare(owner, everything)
        log = OUTPUT / "logs" / f"{args.paper}_{figure['id']}.log"
        print(f"  {figure['id']:<20} ", end="", flush=True)
        code = run(
            command_of(figure, args.paper, paper), folder_of(paper, figure), variables(paper), log
        )
        source = (
            Path(variables(paper).get("MARLIN_PAPER_A_OUTPUT", ""))
            if args.paper == "environment"
            else None
        )
        source = source or Path(fill(paper["figures_in"]))
        if not code:
            collect(figure, paper, source)
        files = sorted({file for pattern in figure["files"] for file in source.glob(pattern)})
        if code or not files:
            failed.append(figure)
            print(f"FAILED: {last_line(log)}\n{'':<23}see {log}")
            continue
        target = OUTPUT / args.paper / figure["id"]
        target.mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copy2(file, target / file.name)
        drawn.append(figure)
        print(f"{len(files)} files in {os.path.relpath(target)}")
    print(f"\n{len(drawn)} drawn, {len(failed)} failed, {len(skipped)} skipped")
    for figure, lacking in skipped:
        print(f"  {figure['id']:<20} needs {', '.join(lacking)}")
    for need in sorted({need for _, lacking in skipped for need in lacking}):
        print(f"    {need}: {fill(NEEDS[need], paper=args.paper)}")
    return 1 if failed else 0


def cmd_train(args: argparse.Namespace, everything: dict) -> int:
    paper = everything[args.paper]
    if not paper["train"]:
        print(
            f"{args.paper} trains nothing"
            + (f"; see {' and '.join(paper['uses'])}" if "uses" in paper else "")
        )
        return 0
    if args.run is None:
        for item in paper["train"]:
            print(f"{item['id']}: {item['what']}\n  seeds {item['seeds']}; {item['time']}")
        print(f"\nStart one: python papers/reproduce.py train {args.paper} <name> --seed <seed>")
        return 0
    items = {item["id"]: item for item in paper["train"]}
    if args.run not in items:
        print(f"unknown run: {args.run}. The runs are {', '.join(items)}.")
        return 2
    item = items[args.run]
    lacking = missing(args.paper, paper, item, everything)
    for need in lacking:
        print(f"needs {need}: {fill(NEEDS[need], paper=args.paper)}")
    if lacking or need_environment(args.paper, args.paper):
        return 1
    seed = str(item["seed"] if args.seed is None else args.seed)
    command = command_of(
        item, args.paper, paper, seed=seed, stage=args.stage or item.get("stage", "")
    )
    # New runs stay apart from the stored ones, which would otherwise count as finished.
    own = {key: fill(value) for key, value in paper.get("train_variables", {}).items()}
    if own and not args.dry_run:
        print(f"The run is written to {', '.join(own.values())}.")
    options = ["--dry-run"] if args.dry_run else []
    return run(command + options, folder_of(paper), {**variables(paper), **own})


def cmd_step(args: argparse.Namespace, everything: dict) -> int:
    """One step of the environment paper, including those that draw no figure."""
    paper = everything["environment"]
    if need_environment("environment", "environment"):
        return 1
    command = [str(interpreter("environment")), "-m", "experiments.paper_a"]
    command += ["run", *args.step] if args.step else ["list"]
    return run(command, folder_of(paper), variables(paper))


def cmd_check(args: argparse.Namespace, everything: dict) -> int:
    paper = everything[args.paper]
    status = 0
    if "needs_files" in paper:
        root = Path(fill(paper["figures_in"])).parent
        wanted = (PAPERS / paper["needs_files"]).read_text(encoding="utf-8").split()
        absent = [name for name in wanted if not (root / name).exists()]
        print(f"{len(wanted) - len(absent)} of the {len(wanted)} files that it includes are drawn")
        for name in absent:
            print(f"  not drawn: {name}")
    for name in paper.get("uses", [args.paper]):
        if need_environment(name, args.paper):
            return 1
        prepare(name, everything)
        for command in everything[name]["check"]:
            print(f"{name}:")
            full = command_of({"run": command}, name, everything[name])
            status |= run(full, folder_of(everything[name]), variables(everything[name]))
    return 1 if status else 0


def tool(name: str, arguments: list[str], environment: str = "environment", **more: str) -> int:
    """Run a script of this folder with the Python of a paper, from that paper's folder."""
    if need_environment(environment, environment):
        return 1
    paper = papers()[environment]
    command = [str(interpreter(environment)), str(PAPERS / name), *arguments]
    return run(command, folder_of(paper), {**variables(paper), **more})


def cmd_sediment(args: argparse.Namespace, everything: dict) -> int:
    file = args.file.expanduser().resolve()
    return tool("tools/sediment.py", [str(file), "--out", str(data_folder() / "sediment")])


def cmd_try(args: argparse.Namespace, everything: dict) -> int:
    """Run one episode of a configuration with random actions."""
    example = PAPERS / "environment" / "examples" / "configs" / "atl3_search_task.json"
    config = args.config.expanduser().resolve() if args.config else example
    options = ["--steps", str(args.steps)] if args.steps else []
    return tool("tools/try_config.py", [str(config), *options])


def cmd_login(args: argparse.Namespace, everything: dict) -> int:
    if need_environment("environment", "environment"):
        return 1
    program = interpreter("environment").with_name(
        "copernicusmarine.exe" if os.name == "nt" else "copernicusmarine"
    )
    return run([str(program), "login"], PAPERS, dict(os.environ))


def cmd_store(args: argparse.Namespace, everything: dict) -> int:
    folder = {"MARLIN_PAPERS_DATA": str(data_folder())}
    return tool("ocean_store/ocean_store.py", args.arguments or ["--help"], **folder)


def cmd_pack(args: argparse.Namespace, everything: dict) -> int:
    """For the maintainer: pack STAGE/results and STAGE/output into the parts that ``pull`` reads."""
    stage, out = args.stage.expanduser().resolve(), args.out.expanduser().resolve()
    skip = {".pdf", ".png", ".log", ".pyc"}
    # The seabed classes are not ours to share; this file holds the whole map.
    not_ours = {"sediment_classes_data.npz", "stitched_data.npy", "bst2_5min.npz"}
    for part in everything["environment"]["archive"]["parts"]:
        top = part["name"].removeprefix("environment_").removesuffix(".tar.gz")
        files = [
            f for f in sorted((stage / top).rglob("*")) if f.is_file() and f.suffix not in skip
        ]
        files = [f for f in files if not f.name.startswith(".") and f.name not in not_ours]
        if not files:
            print(f"nothing in {stage / top}")
            return 1
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out / part["name"], "w:gz", compresslevel=6) as tar:
            for file in files:
                tar.add(file, arcname=str(file.relative_to(stage)))
        size = (out / part["name"]).stat().st_size / 1e9
        print(
            f"{part['name']}: {len(files)} files, {size:.2f} GB, sha256 {sha256(out / part['name'])}"
        )
    print("Next: python papers/tools/zenodo.py", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    everything = papers()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, action, text: str, optional: bool = False) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("paper", choices=list(everything), nargs="?" if optional else None)
        command.set_defaults(action=action)
        return command

    add(
        "list",
        cmd_list,
        "the papers, or the figures of one paper and what each needs",
        optional=True,
    )
    add("setup", cmd_setup, "make the Python environment of a paper")
    pull = add("pull", cmd_pull, "download, check and unpack the stored data of a paper")
    pull.add_argument(
        "--from",
        dest="source",
        type=Path,
        metavar="FOLDER",
        help="use parts already in this folder",
    )
    figures = add("figures", cmd_figures, "draw the figures of a paper")
    figures.add_argument(
        "figure", nargs="*", help="names from `list`; without one, all whose inputs are here"
    )
    figures.add_argument(
        "--slow",
        action="store_true",
        help="also draw the slow ones, which solve the propagation at every step",
    )
    train = add("train", cmd_train, "list the training runs of a paper, or start one")
    train.add_argument("run", nargs="?")
    train.add_argument("--seed", type=int)
    train.add_argument("--stage", help="the stage of the curriculum to train")
    train.add_argument("--dry-run", action="store_true", help="show the run without starting it")
    add("check", cmd_check, "compare the results here with the stored numbers of a paper")

    step = commands.add_parser(
        "step", help="run one step of the environment paper; without a name, list them"
    )
    step.add_argument("paper", choices=["environment"])
    step.add_argument("step", nargs=argparse.REMAINDER)
    step.set_defaults(action=cmd_step)
    text = "make the seabed map from the US Navy's database (papers/DATA.md, section 2)"
    sediment = commands.add_parser("sediment", help=text, description=text)
    sediment.add_argument(
        "file", type=Path, help="BST.zip or BST_2.0.msi, or the hfevav2.h5 inside it"
    )
    sediment.set_defaults(action=cmd_sediment)
    text = "sign in to Copernicus Marine, once (papers/DATA.md, section 1)"
    commands.add_parser("login", help=text, description=text).set_defaults(action=cmd_login)
    text = "make the 1994 to 2021 sound speed store of thesis Chapter 5 (papers/DATA.md, section 4)"
    store = commands.add_parser("store", help=text, description=text, add_help=False)
    store.add_argument("arguments", nargs=argparse.REMAINDER, help="access, fetch, build or check")
    store.set_defaults(action=cmd_store)
    text = (
        "run one episode of a MARLIN 3 configuration file, by default the one printed in the paper"
    )
    attempt = commands.add_parser("try", help=text, description=text)
    attempt.add_argument("config", type=Path, nargs="?")
    attempt.add_argument("--steps", type=int, help="stop after this many steps")
    attempt.set_defaults(action=cmd_try)
    pack = commands.add_parser(
        "pack", help="for the maintainer: make the data archive of the environment paper"
    )
    pack.add_argument("stage", type=Path, help="folder that holds results/ and output/")
    pack.add_argument("out", type=Path)
    pack.set_defaults(action=cmd_pack)

    args = parser.parse_args(argv)
    return args.action(args, everything)


if __name__ == "__main__":
    sys.exit(main())
