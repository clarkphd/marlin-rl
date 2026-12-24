"""The ten final Range-independent policies at the nine comparison sites, each
stepped in the Range-dependent setting with the site's real GEBCO seabed and
its CMEMS temperature and salinity on 15 June 2025.

The task is the ATL3 search task moved to each site: the same 44 km box
(0.4 degrees of latitude, longitude scaled by 1/cos(latitude)), 15 Hz source,
source level, noise, detector, arrival radius, battery and action set, with
the source and platform depths reduced where the water is too shallow for
the ATL3 values (source at min(500 m, half the shallowest seabed of the box),
platform start at min(100 m, a quarter of it)). The policies are used
without change. Each site is scored on the first ten test episodes (seeds
7000-7009) with all ten policies (100 rollouts), and the first three
episodes are drawn as the rows of the supplement figures of the nine sites
(Figs S15/S16): top-down with the seabed shaded and four range-depth
sections of the propagation loss along the median-arrival seed's rollout.

Reads the ten training runs, the global GEBCO grid and the CMEMS field of
each site (downloaded on first use). Writes, under ``transfer_sites`` in the
output directory, ``<slug>.json`` and ``rows_<slug>.pkl`` (the drawn
rollouts) per site, ``transfer_sites.json`` and ``transfer_sites_rows.tex``
(the rows of the nine-site table), and per-site panels under
``transfer_sites_<slug>/`` (``topdown_<seed>``, ``section_<seed>_a..d``,
``depth_colorbar``, ``pl_colorbar``).

Heavy: every step of the 900 rollouts is one parabolic-equation solution.
``--collect`` only rebuilds the table rows from the per-site files;
``--draw-only`` redraws the panels from the cached rollouts.

    python -m experiments.paper_a run eval-transfer-sites [--sites slug ...]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from .. import paths
from ..runs import RESULTS, STAGE, seed_dirs, stored_env_config
from ..sections import SECTION_R_MAX_KM, draw_section, rollout, section_panel, top_panel
from ..sites import SITES, seabed_range, site_cfg
from ..stats import wilson
from ..style import (
    COLORS,
    EASTING_LABEL,
    NORTHING_LABEL,
    PL_LABEL,
    TEXT_WIDTH_IN,
    apply_style,
    save_panel,
)

EPISODE_SEEDS = [7000 + i for i in range(10)]
SHOWN = EPISODE_SEEDS[:3]
OUT = paths.OUTPUT / "transfer_sites"


def _draw_rows(
    slug: str,
    env,
    eps_by_seed: dict,
    sections_by_seed: dict,
    shown_by_seed: dict,
    depth_lim_km: tuple[float, float],
    z_max_km: float,
) -> None:
    """Draw the three episode rows of one site: per episode a top-down panel
    (all tracks in grey, the median-arrival seed in red) and its range-depth
    sections, then the two colour bars."""
    dom = (env.ocean.x_size / 1000.0, env.ocean.y_size / 1000.0)
    capture_km = float(env.cfg.termination.min_range_m) / 1000.0
    x_km, y_km = env.ocean.x_vals / 1000.0, env.ocean.y_vals / 1000.0
    metres = z_max_km < 1.0  # shallow sites: seabed depth in metres
    f = 1000.0 if metres else 1.0
    bathy = np.asarray(env.ocean._bathy_2d) / 1000.0 * f
    group = f"transfer_sites_{slug}"
    im_depth = im_pl = None
    for seed in SHOWN:
        eps, shown = eps_by_seed[seed], shown_by_seed[seed]
        n_reached = sum(e["captured"] for e in eps.values())
        fig, ax = top_panel()
        im_depth = ax.pcolormesh(
            x_km,
            y_km,
            bathy.T,
            cmap="Blues",
            vmin=depth_lim_km[0] * f,
            vmax=depth_lim_km[1] * f,
            shading="auto",
            rasterized=True,
            zorder=0,
        )
        for name, e in eps.items():
            if name != shown:
                a = e["xy_km"]
                ax.plot(a[:, 0], a[:, 1], color="0.3", lw=0.5, alpha=0.7, zorder=2)
        a = eps[shown]["xy_km"]
        ax.plot(a[:, 0], a[:, 1], color="#d62728", lw=1.2, zorder=4)
        ax.scatter(
            *a[0],
            s=40,
            marker="^",
            color=COLORS["platform"],
            edgecolors="white",
            linewidths=0.5,
            zorder=5,
        )
        ax.scatter(
            *eps[shown]["source_km"],
            s=80,
            marker="*",
            color=COLORS["source"],
            edgecolors="white",
            linewidths=0.5,
            zorder=6,
        )
        ax.add_patch(
            Circle(
                tuple(eps[shown]["source_km"]),
                capture_km,
                fill=False,
                edgecolor=COLORS["source"],
                linestyle="--",
                linewidth=0.8,
                zorder=5,
            )
        )
        ax.set_title(f"{n_reached} of {len(eps)} reach", fontsize=7, pad=2)
        ax.set_xlim(0, dom[0])
        ax.set_ylim(0, dom[1])
        ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40])
        ax.set_yticks([0, 20, 40])
        ax.set_xlabel(EASTING_LABEL, fontsize=8, labelpad=1)
        ax.set_ylabel(NORTHING_LABEL, fontsize=8, labelpad=1)
        ax.tick_params(labelsize=7)
        save_panel(fig, group, f"topdown_{seed}")
        plt.close(fig)
        secs = sections_by_seed[seed]
        for col, k in enumerate(sorted(secs)):
            fig, axs = section_panel(col)
            im_pl = draw_section(
                axs, secs[k], k, SECTION_R_MAX_KM, z_max_km, show_ylabel=(col == 0)
            )
            save_panel(fig, group, f"section_{seed}_{'abcd'[col]}")
            plt.close(fig)
    for im, name, label in (
        (im_depth, "depth_colorbar", "Seabed depth (m)" if metres else "Seabed depth (km)"),
        (im_pl, "pl_colorbar", PL_LABEL),
    ):
        fig = plt.figure(figsize=(0.45 * TEXT_WIDTH_IN, 0.55))
        cax = fig.add_axes([0.05, 0.72, 0.9, 0.22])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=8, labelpad=2)
        cb.ax.tick_params(labelsize=7)
        save_panel(fig, group, name)
        plt.close(fig)


def _median_arrival_sections(policies: dict, env, seed: int, eps: dict) -> tuple[dict, str]:
    """The seed whose arrival time is the median of the policies on this
    episode, and four range-depth sections along its rollout."""
    cap = max(e["steps"] for e in eps.values()) + 1
    order = sorted(eps, key=lambda k: (eps[k]["steps"] if eps[k]["captured"] else cap, k))
    shown = order[(len(order) - 1) // 2]
    n = eps[shown]["steps"]
    keep = sorted({1, max(1, n // 3), max(1, (2 * n) // 3), n})
    _, secs = rollout(policies[shown], env, seed, keep_steps=set(keep))
    return secs, shown


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run eval-transfer-sites",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--sites", nargs="*", default=None, help="subset of site slugs")
    parser.add_argument(
        "--collect",
        action="store_true",
        help="only rebuild the table rows from the per-site files",
    )
    parser.add_argument(
        "--draw-only",
        action="store_true",
        help="redraw the row figures from the cached rollouts (rolling out only the shown episodes if no cache)",
    )
    args = parser.parse_args(argv)
    if args.collect:
        _collect()
        return
    apply_style()
    from stable_baselines3 import PPO

    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    eff = stored_env_config(dirs[0], STAGE)
    policies = {d.name: PPO.load(str(d / STAGE / "model.zip"), device="cpu") for d in dirs}
    print(f"  {len(policies)} policies", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    for name, slug, lat, lon, cls in SITES:
        if args.sites and slug not in args.sites:
            continue
        d_min, d_med, d_max = seabed_range(lat, lon)
        z_src = min(500.0, math.floor(0.5 * d_min))
        z_start = min(100.0, math.floor(0.25 * d_min))
        env = MarlinEnv(load_config(site_cfg(eff, lat, lon, z_src, z_start, d_max)))
        print(
            f"  {name}: seabed {d_min:.0f}-{d_max:.0f} m (median {d_med:.0f}); source {z_src:.0f} m, start {z_start:.0f} m; "
            f"domain {env.ocean.x_size / 1000:.1f}x{env.ocean.y_size / 1000:.1f} km",
            flush=True,
        )
        rows_cache = OUT / f"rows_{slug}.pkl"
        if args.draw_only:
            if rows_cache.exists():
                eps_by_seed, sections_by_seed, shown_by_seed = pickle.loads(
                    rows_cache.read_bytes()
                )
            else:
                eps_by_seed, sections_by_seed, shown_by_seed = {}, {}, {}
                for seed in SHOWN:
                    eps = {pname: rollout(pol, env, seed)[0] for pname, pol in policies.items()}
                    secs, shown = _median_arrival_sections(policies, env, seed, eps)
                    eps_by_seed[seed], sections_by_seed[seed], shown_by_seed[seed] = (
                        eps,
                        secs,
                        shown,
                    )
                    print(
                        f"    episode {seed}: {sum(e['captured'] for e in eps.values())}/{len(eps)} reached (redraw)",
                        flush=True,
                    )
                rows_cache.write_bytes(
                    pickle.dumps((eps_by_seed, sections_by_seed, shown_by_seed))
                )
            _draw_rows(
                slug,
                env,
                eps_by_seed,
                sections_by_seed,
                shown_by_seed,
                (d_min / 1000.0, d_max / 1000.0),
                1.1 * d_max / 1000.0,
            )
            env.close()
            continue
        records, eps_by_seed, sections_by_seed, shown_by_seed = [], {}, {}, {}
        for seed in EPISODE_SEEDS:
            eps = {pname: rollout(pol, env, seed)[0] for pname, pol in policies.items()}
            for pname, e in eps.items():
                records.append(
                    {
                        "episode": seed,
                        "policy": pname,
                        "success": bool(e["captured"]),
                        "steps": int(e["steps"]),
                        "reason": e["reason"],
                    }
                )
            if seed in SHOWN:
                secs, shown = _median_arrival_sections(policies, env, seed, eps)
                eps_by_seed[seed], sections_by_seed[seed], shown_by_seed[seed] = eps, secs, shown
            n_reached = sum(e["captured"] for e in eps.values())
            print(
                f"    episode {seed}: {n_reached}/{len(eps)} reached; reasons {dict(Counter(e['reason'] for e in eps.values()))}",
                flush=True,
            )
        k = sum(r["success"] for r in records)
        arrivals = [r["steps"] for r in records if r["success"]]
        # Failures count as the longest episode run at the site.
        cap_steps = int(max(r["steps"] for r in records))
        summary = {
            "name": name,
            "class": cls,
            "lat": lat,
            "lon": lon,
            "seabed_min_m": d_min,
            "seabed_median_m": d_med,
            "seabed_max_m": d_max,
            "source_depth_m": z_src,
            "start_depth_m": z_start,
            "n_rollouts": len(records),
            "n_success": k,
            "success": k / len(records),
            "wilson95": list(wilson(k, len(records))),
            "median_steps_to_arrival": float(np.median(arrivals)) if arrivals else None,
            "mean_steps_censored": float(
                np.mean([r["steps"] if r["success"] else cap_steps for r in records])
            ),
            "reasons": dict(Counter(r["reason"] for r in records)),
            "records": records,
            "shown": {str(s): shown_by_seed[s] for s in SHOWN},
        }
        print(
            f"  {name}: success {k}/{len(records)} = {k / len(records):.2f}, reasons {summary['reasons']}",
            flush=True,
        )
        rows_cache.write_bytes(pickle.dumps((eps_by_seed, sections_by_seed, shown_by_seed)))
        _draw_rows(
            slug,
            env,
            eps_by_seed,
            sections_by_seed,
            shown_by_seed,
            (d_min / 1000.0, d_max / 1000.0),
            1.1 * d_max / 1000.0,
        )
        env.close()
        (OUT / f"{slug}.json").write_text(json.dumps(summary, indent=2))
    _collect()


def _collect() -> None:
    """Merge the per-site files into transfer_sites.json and the table rows."""
    summary, rows = {}, []
    for _, slug, _, _, _ in SITES:
        f = OUT / f"{slug}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        summary[slug] = s
        lo, hi = s["wilson95"]
        med = (
            f"{s['median_steps_to_arrival']:.0f} ({s['n_success']})"
            if s["median_steps_to_arrival"] is not None
            else "-- (0)"
        )
        rows.append(
            f"    {s['name']} & {s['class']} & {s['seabed_min_m']:.0f}--{s['seabed_max_m']:.0f} & "
            f"{s['source_depth_m']:.0f} / {s['start_depth_m']:.0f} & {s['success']:.2f} ({lo:.2f}--{hi:.2f}) & {med} & "
            f"{s['mean_steps_censored']:.0f} \\\\"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transfer_sites.json").write_text(json.dumps(summary, indent=2))
    paths.write_table_rows(OUT, "transfer_sites_rows.tex", "\n".join(rows) + "\n    \\hline\n")
    print(
        f"  wrote transfer_sites.json ({len(summary)} sites) and transfer_sites_rows.tex",
        flush=True,
    )


if __name__ == "__main__":
    main()
