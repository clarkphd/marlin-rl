"""HTTP server for the MARLIN training dashboard.

Read-only over the training artefacts.  Endpoints:

``/``                    the single-page UI (:mod:`marlin.dashboard.web`)
``/api/overview``        training runs (curriculum stage chains) with live status
``/api/run?path=``       full curve series + env summary for one stage
``/api/episodes?path=&step=``  recorded or rolled-out episode trajectories
``/api/envfig?path=``    rendered environment figure (PNG, cached)

Every ``path`` parameter is resolved and required to be a directory under
one of the served roots, so the API cannot be used to read outside the
results trees.  Rollout and figure rendering run in subprocesses and are
serialised; the server never writes into a directory except the run's own
``dashboard_cache``.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from marlin.dashboard import episodes as ep
from marlin.dashboard import envinfo
from marlin.dashboard.core import (
    DEFAULT_STALE_AFTER_S,
    Run,
    TrainingRun,
    collect_training_runs,
    restart_command,
    run_series,
)
from marlin.dashboard.web import PAGE


def _stage_payload(r: Run) -> dict:
    from marlin.dashboard.core import read_effective_config

    dom = None
    cfg = read_effective_config(r.path)
    if cfg:
        d = (cfg.get("ocean", {}) or {}).get("domain", {}) or {}
        if d.get("x_km") and d.get("y_km"):
            dom = [d["x_km"], d["y_km"]]
    return {
        "path": str(r.path),
        "experiment": r.experiment,
        "seed": r.seed,
        "stage": r.stage,
        "stage_index": r.stage_index,
        "stage_name": r.stage_name,
        "status": r.status,
        "steps": r.steps,
        "budget": r.budget,
        "elapsed_s": r.elapsed_s,
        "steps_per_s": r.steps_per_s,
        "eta_s": r.eta_s,
        "success": None if r.success != r.success else r.success,
        "lcb": None if r.lcb != r.lcb else r.lcb,
        "best": None if r.best != r.best else r.best,
        "reward": None if r.reward != r.reward else r.reward,
        "promoted": r.promoted,
        "promoted_step": (
            None if r.promoted_step != r.promoted_step else r.promoted_step
        ),
        "completed": r.completed,
        "n_evals": r.n_evals,
        "resumes": r.resumes,
        "has_config": r.has_config,
        "has_checkpoints": r.has_checkpoints,
        "episode_steps": r.episode_steps,
        "propagation": r.propagation,
        "domain_km": dom,
        "live_steps": None if r.live_steps != r.live_steps else r.live_steps,
        "live_rate": None if r.live_rate != r.live_rate else r.live_rate,
        "live_age_s": (
            None if r.live_age_s == float("inf") else r.live_age_s
        ),
        "live_source": r.live_source,
        "error": r.error,
    }


def _run_payload(a: TrainingRun) -> dict:
    cur = a.current
    return {
        "label": a.label,
        "experiment": a.experiment,
        "seed": a.seed,
        "status": a.status,
        "total_steps": a.total_steps,
        "total_elapsed_s": a.total_elapsed_s,
        "stages": [_stage_payload(r) for r in a.stages],
        "current": None if cur is None else _stage_payload(cur),
    }


def serve(
    roots: list[Path],
    pattern: str = "",
    host: str = "127.0.0.1",
    port: int = 8765,
    stale_after_s: float = DEFAULT_STALE_AFTER_S,
) -> int:
    root_pairs = [(r.resolve(), r) for r in roots]
    roots = [rp[0] for rp in root_pairs]

    # Overview responses are cached briefly so several tabs (or an eager
    # poller) cost one results-tree walk per interval, not one per request.
    overview_cache: dict[str, object] = {"t": 0.0, "body": None}
    OVERVIEW_TTL_S = 10.0
    import threading
    import time as _time

    overview_lock = threading.Lock()

    def _root_pair_for(p: Path) -> tuple[Path, Path] | None:
        for resolved, display in root_pairs:
            if p.is_relative_to(resolved):
                return resolved, display
        return None

    def _enrich_live(r) -> None:
        """Log-tail fallback for pre-evaluation runs without a heartbeat."""
        if r.live_source or r.n_evals:
            return
        from marlin.dashboard.control import launch_parts
        from marlin.dashboard.core import parse_log_progress

        pair = _root_pair_for(r.path)
        harness, results_root, exp, seed = launch_parts(
            r, *(pair or (None, None))
        )
        log = harness.parent / "logs" / results_root / f"{exp}_seed{seed}.log"
        p = parse_log_progress(log)
        if p:
            r.live_steps = p["stage_step"]
            r.live_rate = p["rate"]
            r.live_age_s = p["age_s"]
            r.live_source = "log"
            r.steps = max(r.steps, r.live_steps)

    def safe_run_dir(raw: str) -> Path | None:
        try:
            p = Path(raw).resolve()
        except (OSError, ValueError):
            return None
        if not p.is_dir():
            return None
        return p if any(p.is_relative_to(root) for root in roots) else None

    class Handler(BaseHTTPRequestHandler):
        server_version = "MarlinDashboard/1.0"

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: object, code: int = 200) -> None:
            self._send(
                code,
                json.dumps(obj).encode(),
                "application/json; charset=utf-8",
            )

        def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            route = url.path.rstrip("/") or "/"
            try:
                if route == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif route == "/api/overview":
                    with overview_lock:
                        now = _time.monotonic()
                        if (
                            overview_cache["body"] is None
                            or now - overview_cache["t"] > OVERVIEW_TTL_S  # type: ignore[operator]
                        ):
                            runs = collect_training_runs(
                                roots, pattern, stale_after_s
                            )
                            for a in runs:
                                for st in a.stages:
                                    _enrich_live(st)
                            overview_cache["body"] = json.dumps(
                                {"runs": [_run_payload(a) for a in runs]}
                            ).encode()
                            overview_cache["t"] = now
                    self._send(
                        200,
                        overview_cache["body"],  # type: ignore[arg-type]
                        "application/json; charset=utf-8",
                    )
                elif route == "/api/run":
                    d = safe_run_dir(q.get("path", ""))
                    if d is None:
                        self._json({"error": "unknown run"}, 404)
                        return
                    from marlin.dashboard.core import load_run

                    r = load_run(d, stale_after_s)
                    if r is None:
                        self._json({"error": "not a run directory"}, 404)
                        return
                    _enrich_live(r)
                    pair = _root_pair_for(d)
                    cmd = (
                        restart_command(r, pair[0], pair[1])
                        if pair
                        else restart_command(r)
                    )
                    from marlin.dashboard.control import find_live_pids

                    self._json(
                        {
                            "stage": _stage_payload(r),
                            "series": run_series(d),
                            "env": envinfo.env_summary(d),
                            "restart": cmd,
                            "live_pids": find_live_pids(r.experiment, r.seed),
                        }
                    )
                elif route == "/api/episodes":
                    d = safe_run_dir(q.get("path", ""))
                    if d is None:
                        self._json({"error": "unknown run"}, 404)
                        return
                    try:
                        step = int(float(q.get("step", "0")))
                    except ValueError:
                        step = 0
                    self._json(ep.load_or_rollout(d, step))
                elif route == "/api/envfig":
                    d = safe_run_dir(q.get("path", ""))
                    if d is None:
                        self._json({"error": "unknown run"}, 404)
                        return
                    png, err = envinfo.env_figure_png(d)
                    if png is None:
                        self._json({"error": err}, 503)
                    else:
                        self._send(200, png, "image/png")
                else:
                    self._json({"error": "not found"}, 404)
            except BrokenPipeError:
                pass
            except Exception as exc:  # noqa: BLE001 — keep the server alive
                try:
                    self._json({"error": f"{exc.__class__.__name__}: {exc}"}, 500)
                except BrokenPipeError:
                    pass

        def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
            url = urlparse(self.path)
            route = url.path.rstrip("/")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._json({"error": "bad request body"}, 400)
                return
            try:
                if route in ("/api/kill", "/api/restart"):
                    d = safe_run_dir(str(body.get("path", "")))
                    if d is None:
                        self._json({"error": "unknown run"}, 404)
                        return
                    from marlin.dashboard.core import load_run

                    r = load_run(d, stale_after_s)
                    if r is None:
                        self._json({"error": "not a run directory"}, 404)
                        return
                    from marlin.dashboard import control

                    if route == "/api/kill":
                        self._json(control.stop_training_run(r))
                    else:
                        pair = _root_pair_for(d)
                        self._json(
                            control.restart_training_run(r, *(pair or (None, None)))
                        )
                else:
                    self._json({"error": "not found"}, 404)
            except BrokenPipeError:
                pass
            except Exception as exc:  # noqa: BLE001 — keep the server alive
                try:
                    self._json(
                        {"error": f"{exc.__class__.__name__}: {exc}"}, 500
                    )
                except BrokenPipeError:
                    pass

        def log_message(self, *_args) -> None:
            pass

    httpd = None
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), Handler)
            break
        except OSError:
            continue
    if httpd is None:
        print(f"error: no free port in {port}..{port + 19}", file=sys.stderr)
        return 2

    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"MARLIN dashboard serving at {url}")
    print(f"  overview API: {url}api/overview")
    print("  Ctrl-C to stop")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0
