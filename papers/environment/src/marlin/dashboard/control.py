"""Process control for the dashboard: stop and restart training runs.

The dashboard binds to loopback only, so these actions are available to
whoever is at this machine — the same person who could run ``kill`` and
the relaunch line by hand.  The value here is doing both *safely*:

* a process is only ever matched by its full command line — it must be a
  ``run_experiments.py`` invocation carrying exactly this training run's
  ``-e <experiment>`` and ``--seed <seed>`` — so a run's buttons cannot
  touch any other process;
* restart is the harness's own resume path (completed stages skip-load,
  the current stage resumes from its latest checkpoint), launched under
  ``caffeinate`` with output appended to the run's standard log file.

The harness convention is a launcher script ``run_experiments.py`` beside the
``results/`` tree, taking ``-e <experiment> --seed <seed> --results-root
<name>``.  Runs started any other way (``CurriculumRunner`` directly, or
``python -m experiments.paper_a train``) are monitored but not controlled:
restart reports that no harness was found, and such a run is resumed by
repeating its own launch command.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from marlin.dashboard.core import Run

KILL_WAIT_S = 6.0


def _match_pids(ps_output: str, experiment: str, seed: str) -> list[int]:
    """PIDs in ``ps -axo pid=,command=`` output for this exact training run.

    Only direct interpreter invocations are matched: the executable must
    be python (any version) or its ``caffeinate`` wrapper, and
    ``run_experiments.py`` must appear as its own argument.  Shells,
    editors, or tool processes whose command line merely *mentions* the
    launch text are never touched — matching plain substrings would kill
    the very shell a user launches or inspects the run from.
    """
    pat_e = re.compile(rf"(^|\s)-e\s+{re.escape(experiment)}(\s|$)")
    pat_s = re.compile(rf"(^|\s)--seed\s+{re.escape(seed)}(\s|$)")
    pids: list[int] = []
    for line in ps_output.splitlines():
        line = line.strip()
        if "run_experiments.py" not in line:
            continue
        pid_str, _, cmd = line.partition(" ")
        tokens = cmd.split()
        if not tokens:
            continue
        exe = tokens[0].rsplit("/", 1)[-1].lower()
        if not (exe.startswith("python") or exe == "caffeinate"):
            continue
        if not any(t.endswith("run_experiments.py") for t in tokens):
            continue
        if pat_e.search(cmd) and pat_s.search(cmd):
            try:
                pids.append(int(pid_str))
            except ValueError:
                continue
    return pids


def find_live_pids(experiment: str, seed: str) -> list[int]:
    """Live PIDs (trainer and its caffeinate wrapper) for one training run."""
    try:
        out = subprocess.run(
            ["ps", "-axo", "pid=,command="],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return _match_pids(out, experiment, seed.removeprefix("seed_"))


def launch_parts(
    run: Run,
    root_resolved: Path | None = None,
    root_display: Path | None = None,
) -> tuple[Path, str, str, str]:
    """(harness, results_root, experiment, seed) for this stage's training run.

    Mirrors :func:`marlin.dashboard.core.restart_command`; the display
    root keeps the harness path inside the repository when the results
    tree is a symlink onto external storage.
    """
    exp_root = run.path.parent.parent.parent
    results_root = exp_root.name
    harness = exp_root.parent.parent / "run_experiments.py"
    if root_resolved is not None and root_display is not None:
        try:
            rel = run.path.relative_to(root_resolved)
            results_root = rel.parts[0]
            harness = root_display.parent / "run_experiments.py"
        except (ValueError, IndexError):
            pass
    return harness, results_root, run.experiment, run.seed.removeprefix("seed_")


def stop_training_run(run: Run) -> dict:
    """SIGTERM every process of this training run; wait for exit."""
    pids = find_live_pids(run.experiment, run.seed)
    if not pids:
        return {"stopped": [], "message": "no live process for this run"}
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue
    deadline = time.monotonic() + KILL_WAIT_S
    while time.monotonic() < deadline:
        if not find_live_pids(run.experiment, run.seed):
            return {
                "stopped": pids,
                "message": f"stopped PID(s) {', '.join(map(str, pids))}",
            }
        time.sleep(0.3)
    left = find_live_pids(run.experiment, run.seed)
    return {
        "stopped": [p for p in pids if p not in left],
        "still_alive": left,
        "message": f"PID(s) {', '.join(map(str, left))} did not exit within {KILL_WAIT_S:.0f}s",
    }


def restart_training_run(
    run: Run,
    root_resolved: Path | None = None,
    root_display: Path | None = None,
) -> dict:
    """Stop the training run if live, then relaunch it (resumes the same model)."""
    harness, results_root, experiment, seed = launch_parts(run, root_resolved, root_display)
    if not harness.exists():
        return {"error": f"harness not found: {harness}"}

    stop = stop_training_run(run)
    if stop.get("still_alive"):
        return {"error": stop["message"], **stop}

    log_path = harness.parent / "logs" / results_root / f"{experiment}_seed{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    caff = shutil.which("caffeinate")
    cmd = ([caff, "-ims"] if caff else []) + [
        sys.executable,
        str(harness),
        "-e",
        experiment,
        "--seed",
        seed,
        "--results-root",
        results_root,
    ]
    try:
        with open(log_path, "ab") as logf:
            proc = subprocess.Popen(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(harness.parent),
            )
    except OSError as exc:
        return {"error": f"launch failed: {exc}"}
    return {
        "stopped": stop.get("stopped", []),
        "started_pid": proc.pid,
        "log": str(log_path),
        "message": (
            f"restarted as PID {proc.pid} (resumes from completed stages / "
            f"latest checkpoint); log: {log_path.name}"
        ),
    }
