"""The median Range-independent policy in the full simulation of each
comparison site (the transfer table of the paper and the supplement's panels of each site).

The median policy is the final policy of the seed whose success on the 100
ATL3 test episodes is the median of the ten (ties broken by the median steps
to arrival). It is stepped, without change, in the Range-dependent setting of
each of the nine sites of the transfer evaluation (real GEBCO seabed, the
site's CMEMS field of 15 June 2025, one parabolic-equation solution per step)
on the ten test episodes 7000-7009. For each site the step also solves the
site's Range-independent field once (flat seabed at the median depth,
box-median profile) to report the detection footprint; the footprint is
taken at the depth of the solver grid nearest 100 m, the platform start depth
at the deep sites.

Reads ``atl3_strategies/strategies.json`` (the ``eval-strategies`` step, to
pick the seed), that seed's training run, the global GEBCO grid and the CMEMS
field of each site. Writes ``transfer_sites/median_<slug>.json`` and ``.pkl``
per site. ``--figures`` reads those files and the per-site files of the
``eval-transfer-sites`` step, draws one top-down panel per site
(``transfer_sites_median/site_<slug>.pdf``) and three depth colour bars (one
per depth class), and writes ``transfer_sites/transfer_median_rows.tex``.

Heavy without ``--figures``: every step of the rollouts is one
parabolic-equation solution. ``--figures`` takes seconds.

    python -m experiments.paper_a run eval-median-policy-sites [--sites slug ...] [--figures]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from .. import paths
from ..runs import RESULTS, STAGE, stored_env_config
from ..sections import rollout
from ..sites import SITES, seabed_range, site_cfg
from ..stats import wilson
from ..style import COLORS, EASTING_LABEL, NORTHING_LABEL, TEXT_WIDTH_IN, apply_style, save_panel
from .strategies import OUT_DIR as STRATEGIES_OUT
from .strategies import field_statistics
from .transfer_sites import OUT

GROUP = "transfer_sites_median"
EPISODE_SEEDS = [7000 + i for i in range(10)]
SECTION_SEEDS = EPISODE_SEEDS[:3]
_PLOT = 1.72  # inches of axes per site panel (three across the text width)
DEPTH_LIM_KM = {"shallow": (0.02, 0.08), "shelf": (0.03, 0.14), "deep": (3.4, 5.5)}


def median_policy_seed() -> tuple[str, float]:
    """Seed with the median success on the ATL3 test episodes (ties: median steps closest to the ten-seed median)."""
    path = paths.require(
        STRATEGIES_OUT / "strategies.json",
        "Run: python -m experiments.paper_a run eval-strategies",
    )
    d = json.loads(path.read_text())
    trained = next(s for s in d["summaries"] if s["label"].startswith("Trained policy ("))
    per_seed = trained["per_seed_success"]
    recs = d["episodes"][trained["label"]]
    n_ep = d["n_episodes"]
    names = list(per_seed)
    med_steps = {}
    for j, name in enumerate(names):
        chunk = recs[j * n_ep : (j + 1) * n_ep]
        arr = [r["steps"] for r in chunk if r["success"]]
        med_steps[name] = float(np.median(arr)) if arr else float("inf")
    rates = sorted(per_seed.values())
    target = rates[(len(rates) - 1) // 2]
    cands = [n for n in names if per_seed[n] == target]
    all_med = float(np.median([med_steps[n] for n in names]))
    seed = min(cands, key=lambda n: (abs(med_steps[n] - all_med), n))
    return seed, per_seed[seed]


def _site_field(
    eff: dict, lat: float, lon: float, z_src: float, z_start: float, d_max: float, seeds: list[int]
) -> dict:
    """Detection footprint of the site's Range-independent field (scalars and ranges only)."""
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    cfg = site_cfg(eff, lat, lon, z_src, z_start, d_max)
    cfg["propagation"]["mode"] = "median"
    env = MarlinEnv(load_config(cfg))
    sources = []
    for s in seeds:
        env.reset(seed=s)
        sources.append(env.source.position[:2].copy())
    stats = field_statistics(env, sources, seeds)
    env.close()
    return {
        k: v for k, v in stats.items() if not isinstance(v, (list, dict)) or k.endswith("_range")
    }


def _run(args) -> None:
    """Roll the median policy out at each site and store the rollouts."""
    import logging

    logging.disable(logging.WARNING)
    from stable_baselines3 import PPO

    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    seed, rate = median_policy_seed()
    seed_dir = RESULTS / seed
    eff = stored_env_config(seed_dir, STAGE)
    policy = PPO.load(str(seed_dir / STAGE / "model.zip"), device="cpu")
    print(f"  median policy: {seed} (ATL3 test success {rate:.2f})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, slug, lat, lon, cls in SITES:
        if args.sites and slug not in args.sites:
            continue
        d_min, d_med, d_max = seabed_range(lat, lon)
        z_src = min(500.0, math.floor(0.5 * d_min))
        z_start = min(100.0, math.floor(0.25 * d_min))
        field = _site_field(eff, lat, lon, z_src, z_start, d_max, EPISODE_SEEDS)
        env = MarlinEnv(load_config(site_cfg(eff, lat, lon, z_src, z_start, d_max)))
        eps, secs = {}, {}
        for s in EPISODE_SEEDS:
            ep, sc = rollout(policy, env, s)
            if s in SECTION_SEEDS:
                n = ep["steps"]
                keep = sorted({1, max(1, n // 3), max(1, (2 * n) // 3), n})
                ep, sc = rollout(policy, env, s, keep_steps=set(keep))
                secs[s] = sc
            eps[s] = ep
            print(
                f"    {name} episode {s}: {'reached' if ep['captured'] else ep['reason']} in {ep['steps']} steps",
                flush=True,
            )
        k = sum(e["captured"] for e in eps.values())
        arr = [e["steps"] for e in eps.values() if e["captured"]]
        out = {
            "seed": seed,
            "name": name,
            "class": cls,
            "lat": lat,
            "lon": lon,
            "seabed_min_m": d_min,
            "seabed_median_m": d_med,
            "seabed_max_m": d_max,
            "source_depth_m": z_src,
            "start_depth_m": z_start,
            "n": len(eps),
            "k": k,
            "success": k / len(eps),
            "wilson95": list(wilson(k, len(eps))),
            "median_steps": float(np.median(arr)) if arr else None,
            "steps": {str(s): e["steps"] for s, e in eps.items()},
            "reasons": {str(s): e["reason"] for s, e in eps.items()},
            "field": field,
            "x_km": (env.ocean.x_vals / 1000.0).tolist(),
            "y_km": (env.ocean.y_vals / 1000.0).tolist(),
            "capture_km": float(env.cfg.termination.min_range_m) / 1000.0,
        }
        (OUT / f"median_{slug}.json").write_text(json.dumps(out, indent=2))
        (OUT / f"median_{slug}.pkl").write_bytes(
            pickle.dumps(
                {
                    "eps": eps,
                    "sections": secs,
                    "bathy_km": np.asarray(env.ocean._bathy_2d) / 1000.0,
                }
            )
        )
        print(
            f"  {name}: {k}/{len(eps)} reached; field at {z_start:.0f} m: r_max {field.get('r_max_100m_km', float('nan')):.1f} km, "
            f"domain fraction in contact {field.get('domain_fraction_in_contact_median', float('nan')):.3f}",
            flush=True,
        )
        env.close()


def _site_panel():
    """Figure and axes of one site panel."""
    left, bottom = 0.42, 0.36
    fw, fh = left + _PLOT + 0.05, bottom + _PLOT + 0.18
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, bottom / fh, _PLOT / fw, _PLOT / fh])
    return fig, ax


def _figures() -> None:
    """Draw the site panels and write the table rows from the stored rollouts."""
    apply_style()
    rows, ims = [], {}
    for name, slug, _, _, cls in SITES:
        jf, pf = OUT / f"median_{slug}.json", OUT / f"median_{slug}.pkl"
        if not jf.exists():
            print(f"  missing {slug}")
            continue
        s = json.loads(jf.read_text())
        d = pickle.loads(pf.read_bytes())
        x_km, y_km = np.asarray(s["x_km"]), np.asarray(s["y_km"])
        lim = DEPTH_LIM_KM[cls]
        f = 1000.0 if cls != "deep" else 1.0
        fig, ax = _site_panel()
        im = ax.pcolormesh(
            x_km,
            y_km,
            d["bathy_km"].T * f,
            cmap="Blues",
            vmin=lim[0] * f,
            vmax=lim[1] * f,
            shading="auto",
            rasterized=True,
            zorder=0,
        )
        ims[cls] = im
        for e in d["eps"].values():
            a = e["xy_km"]
            col = "#d62728" if e["captured"] else "0.35"
            ax.plot(
                a[:, 0],
                a[:, 1],
                color=col,
                lw=0.7,
                alpha=0.9 if e["captured"] else 0.7,
                zorder=3 if e["captured"] else 2,
            )
            ax.scatter(
                *a[0],
                s=14,
                marker="^",
                color=COLORS["platform"],
                edgecolors="white",
                linewidths=0.3,
                zorder=5,
            )
            ax.scatter(
                *e["source_km"],
                s=30,
                marker="*",
                color=COLORS["source"],
                edgecolors="white",
                linewidths=0.3,
                zorder=6,
            )
            ax.add_patch(
                Circle(
                    tuple(e["source_km"]),
                    s["capture_km"],
                    fill=False,
                    edgecolor=COLORS["source"],
                    linestyle="--",
                    linewidth=0.5,
                    zorder=4,
                )
            )
        ax.set_title(f"{name}: {s['k']} of {s['n']} reach", fontsize=8, pad=2)
        ax.set_xlim(0, x_km[-1])
        ax.set_ylim(0, y_km[-1])
        ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40])
        ax.set_yticks([0, 20, 40])
        ax.set_xlabel(EASTING_LABEL, fontsize=8, labelpad=1)
        ax.set_ylabel(NORTHING_LABEL, fontsize=8, labelpad=1)
        ax.tick_params(labelsize=7)
        save_panel(fig, GROUP, f"site_{slug}")
        plt.close(fig)
        rows.append((slug, s, s["field"]))
    for cls, im in ims.items():
        fig = plt.figure(figsize=(0.3 * TEXT_WIDTH_IN, 0.55))
        cax = fig.add_axes([0.08, 0.72, 0.84, 0.22])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(
            "Seabed depth (km)" if cls == "deep" else "Seabed depth (m)", fontsize=8, labelpad=2
        )
        cb.ax.tick_params(labelsize=7)
        save_panel(fig, GROUP, f"depth_colorbar_{cls}")
        plt.close(fig)
    # Table rows: site, class, seabed range, source/start depth, contact range at the
    # start depth, median policy k of n and its median steps, all ten policies' success.
    all_ten = {}
    for _, slug, _, _, _ in SITES:
        f = OUT / f"{slug}.json"
        if f.exists():
            t = json.loads(f.read_text())
            all_ten[slug] = (t["n_success"], t["n_rollouts"])
    # As printed in the paper: time in hours and as a share of the endurance,
    # success in percent, and ">=" where the source is still detectable at the
    # farthest range the field was computed to.
    step_h, endurance_h = 500.0 / 3600.0, 120.0  # the ATL3 task's step and battery
    lines = []
    for slug, s, fld in rows:
        if s["median_steps"] is not None:
            hours = s["median_steps"] * step_h
            med = f"{hours:.1f} ({100 * hours / endurance_h:.0f}\\%)"
        else:
            med = "--"
        k10, n10 = all_ten.get(slug, (None, None))
        ten = f"{100 * k10 / n10:.0f}\\%" if k10 is not None else "--"
        r_max = fld.get("r_max_100m_km", float("nan"))
        at_edge = abs(r_max - fld.get("field_extent_km", float("nan"))) < 1e-9
        reach = f"$\\geq${r_max:.1f}" if at_edge else f"{r_max:.1f}"
        lines.append(
            f"    {s['name']} & {s['class']} & {s['seabed_min_m']:.0f}--{s['seabed_max_m']:.0f} & {s['source_depth_m']:.0f} / {s['start_depth_m']:.0f} & "
            f"{reach} & {s['k']} of {s['n']} & {med} & {ten} \\\\"
        )
    paths.write_table_rows(OUT, "transfer_median_rows.tex", "\n".join(lines) + "\n    \\hline\n")
    print(f"  wrote {len(rows)} panels and transfer_median_rows.tex")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run eval-median-policy-sites",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--sites", nargs="*", default=None, help="subset of site slugs")
    parser.add_argument(
        "--figures",
        action="store_true",
        help="only draw the panels and write the table rows from the stored rollouts",
    )
    args = parser.parse_args(argv)
    if args.figures:
        _figures()
    else:
        _run(args)


if __name__ == "__main__":
    main()
