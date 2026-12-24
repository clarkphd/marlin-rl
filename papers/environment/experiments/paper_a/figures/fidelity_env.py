"""Supplement: the environment of the nine-site fidelity comparison and the
comparison along one slice of each site.

  env_sediment   3 x 3 maps of the sediment class the database assigns each
                 box (categorical), with the source positions of the 600
                 sampled geometries;
  env_profiles   3 x 3 sound-speed profiles: the box-median profile the
                 Range-independent setting uses with the 5-95 % band over the
                 box's water columns, and the seabed depth range;
  slice_tl       3 x 3 propagation loss against range along each site's
                 longest sampled slice at 20 Hz, read at the fixed source
                 depth: Range-dependent, Range-independent and Spherical, with
                 the 90 dB contact loss and the 145 dB window.

Reads the stored results of the fidelity-sites step (``fidelity_sites/<slug>.npz``
and ``<slug>_slices.npz``); the two environment figures also rebuild each
site's ocean model as the comparison builds it (global GEBCO grid, CMEMS
profiles, sediment database). Writes ``fidelity/app_fidelity_env_sediment``,
``app_fidelity_env_profiles`` and ``app_fidelity_slice_tl`` (.pdf and .png).

No propagation solves. ``slice_tl`` is a redraw from stored results; the two
environment figures cost the set-up of the nine ocean models.

    python -m experiments.paper_a run fig-fidelity-env [--only env_sediment env_profiles slice_tl]
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from ..fidelity import site_statistics as fs
from ..sites import SITES
from ..style import TEXT_WIDTH_IN, apply_style, save_panel

GROUP = "fidelity"
_CONTACT_DB = fs.DETECT_PL_DB
_WINDOW_DB = fs.UNRELIABLE_PL_DB
_SLICE_F = 20.0
_CLASS_COLOURS = [
    "#8c510a",
    "#d8b365",
    "#f6e8c3",
    "#c7eae5",
    "#5ab4ac",
    "#01665e",
    "#762a83",
    "#e7298a",
    "#1b9e77",
    "#7570b3",
    "#bdbdbd",
]
_NO_DATA = "No data (clay default)"


def _class_names(oc) -> tuple[np.ndarray, list[str]]:
    """Sediment class name at every node of the ocean grid, read from the
    sediment database's mosaic the way the ocean model reads it (one lookup
    per 10 x 10 block of nodes); cells outside the mosaic's extent or holding
    a no-data sentinel take the environment's clay default and are labelled
    as such."""
    from marlin.ocean.sediment import SedimentDB, properties_for_code

    db = SedimentDB()
    nx, ny = len(oc.x_vals), len(oc.y_vals)
    names = np.empty((nx, ny), dtype=object)
    for i, x in enumerate(oc.x_vals[::10]):
        for j, y in enumerate(oc.y_vals[::10]):
            lat, lon = oc.local_to_latlon(float(x), float(y))
            label = _NO_DATA
            if (
                db._grid is not None
                and db._lats[0] <= lat <= db._lats[-1]
                and db._lons[0] <= lon <= db._lons[-1]
            ):
                raw = int(
                    db._grid[
                        int(np.argmin(np.abs(db._lats - lat))),
                        int(np.argmin(np.abs(db._lons - lon))),
                    ]
                )
                props = properties_for_code(raw)
                if props is not None:
                    label = props.name
            names[i * 10 : (i + 1) * 10, j * 10 : (j + 1) * 10] = label
    order = sorted(set(names.ravel().tolist()), key=lambda n: (n == _NO_DATA, n))
    return names, order


def _oceans():
    """Name, slug and ocean model of each site, in the order of the site list."""
    for name, slug, lat, lon, _cls in SITES:
        d_max, _ = fs.box_depths(lat, lon)
        yield name, slug, fs.build_ocean(lat, lon, d_max)


def _grid(fig_h: float):
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH_IN, fig_h))
    return fig, axes


def _fig_env_sediment() -> None:
    """The sediment class of every water cell of each box and the sampled source positions."""
    apply_style()
    fig, axes = _grid(6.4)
    names_all: list[str] = []
    for ax, (name, slug, oc) in zip(axes.flat, _oceans(), strict=True):
        b = np.asarray(oc._bathy_2d, dtype=float)
        names, order = _class_names(oc)
        for lab in order:
            if lab not in names_all:
                names_all.append(lab)
        water = b > 0
        counts = {lab: int(np.sum((names == lab) & water)) for lab in order}
        n_w = max(int(water.sum()), 1)
        idx = np.vectorize(names_all.index)(names).astype(float)
        idx[~water] = np.nan
        cmap = ListedColormap(
            [
                _CLASS_COLOURS[i] if n != _NO_DATA else _CLASS_COLOURS[-1]
                for i, n in enumerate(names_all)
            ]
        )
        norm = BoundaryNorm(np.arange(-0.5, len(names_all) + 0.5), cmap.N)
        x, y = oc.x_vals / 1000.0, oc.y_vals / 1000.0
        ax.pcolormesh(x, y, idx.T, cmap=cmap, norm=norm, shading="auto", rasterized=True)
        ax.contour(
            x, y, np.where(water, b, np.nan).T, levels=6, colors="k", linewidths=0.25, alpha=0.6
        )
        g = np.load(fs.OUT / f"{slug}.npz")
        ax.scatter(
            g["sx"] / 1000.0,
            g["sy"] / 1000.0,
            s=1.5,
            color="k",
            alpha=0.35,
            linewidths=0,
            zorder=3,
        )
        top = max(counts, key=counts.get)
        ax.set_title(f"{name}\n{top}: {100 * counts[top] / n_w:.0f}% of water cells", fontsize=8)
        print(
            f"  {name}: "
            + ", ".join(
                f"{lab} {100 * c / n_w:.0f}%"
                for lab, c in sorted(counts.items(), key=lambda kv: -kv[1])
            ),
            flush=True,
        )
        ax.set_aspect("equal")
        ax.set_xlim(0, min(oc.x_size, fs.BOX_MAX_M) / 1000.0)
        ax.set_ylim(0, min(oc.y_size, fs.BOX_MAX_M) / 1000.0)
        ax.set_xlabel("Easting (km)", fontsize=8)
        ax.set_ylabel("Northing (km)", fontsize=8)
        ax.tick_params(labelsize=7)
    handles = [
        Patch(
            facecolor=_CLASS_COLOURS[i] if n != _NO_DATA else _CLASS_COLOURS[-1],
            edgecolor="none",
            label=n,
        )
        for i, n in enumerate(names_all)
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            color="k",
            markersize=2,
            linestyle="none",
            label="source of a sampled geometry",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 4),
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_panel(fig, GROUP, "app_fidelity_env_sediment")
    plt.close(fig)


def _fig_env_profiles() -> None:
    """The box-median sound-speed profile of each site against the spread over its water columns."""
    apply_style()
    fig, axes = _grid(6.2)
    for ax, (name, slug, oc) in zip(axes.flat, _oceans(), strict=True):
        b = np.asarray(oc._bathy_2d, dtype=float)
        water = b > 0
        f = np.asarray(oc.sound_speeds, dtype=float)  # (Nx, Ny, Nz)
        z = np.asarray(oc.z_vals, dtype=float)
        cols = f[water]  # (n, Nz)
        d = np.load(fs.OUT / f"{slug}_slices.npz")
        med = np.asarray(d["profile"])
        zmax_plot = float(b.max()) * 1.05
        depth_ok = z <= zmax_plot
        # a level is valid only where it lies above the local seabed
        valid = z[None, :] <= b[water][:, None]
        lo = np.array(
            [
                np.percentile(cols[valid[:, k], k], 5) if valid[:, k].sum() > 10 else np.nan
                for k in range(z.size)
            ]
        )
        hi = np.array(
            [
                np.percentile(cols[valid[:, k], k], 95) if valid[:, k].sum() > 10 else np.nan
                for k in range(z.size)
            ]
        )
        ax.fill_betweenx(
            z[depth_ok],
            lo[depth_ok],
            hi[depth_ok],
            color="#9ecae1",
            alpha=0.6,
            lw=0,
            label="5–95% of the box's water columns",
        )
        ax.plot(
            med[depth_ok]
            if med.size == z.size
            else np.interp(z[depth_ok], np.asarray(d["z_vals"]), med),
            z[depth_ok],
            color="#08519c",
            lw=1.0,
            label="box-median profile (Range-independent)",
        )
        ax.axhline(
            float(np.median(b[water])),
            color="0.3",
            lw=0.6,
            ls="--",
            label="median seabed (flat seabed of the setting)",
        )
        ax.axhspan(
            float(b[water].min()),
            float(b.max()),
            color="0.85",
            alpha=0.6,
            lw=0,
            label="seabed depth range of the box",
        )
        ax.set_ylim(zmax_plot, 0)
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("Sound speed (m/s)", fontsize=8)
        ax.set_ylabel("Depth (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.4)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_panel(fig, GROUP, "app_fidelity_env_profiles")
    plt.close(fig)


def _fig_slice_tl() -> None:
    """Propagation loss along the longest sampled slice of each site, in the three settings."""
    apply_style()
    fig, axes = _grid(6.6)
    ftag = f"f{_SLICE_F:.0f}"
    for ax, (name, slug, *_) in zip(axes.flat, SITES, strict=True):
        d = np.load(fs.OUT / f"{slug}_slices.npz")
        z_share = float(d["z_share"])
        # slice 0 is the longest
        r = np.asarray(d[f"s0_{ftag}_r_m"]) / 1000.0
        zg = np.asarray(d[f"s0_{ftag}_z_m"])
        pl = np.asarray(d[f"s0_{ftag}_pl"])
        j = int(np.argmin(np.abs(zg - z_share)))
        rd = pl[:, j]
        ri_r = np.asarray(d[f"ri_{ftag}_r_m"]) / 1000.0
        ri_z = np.asarray(d[f"ri_{ftag}_z_m"])
        ri = np.asarray(d[f"ri_{ftag}_pl"])[:, int(np.argmin(np.abs(ri_z - z_share)))]
        sph = 20.0 * np.log10(np.maximum(r * 1000.0, 1.0))
        ax.plot(r, rd, color="#d62728", lw=0.9, label="Range-dependent, along the slice")
        ax.plot(
            ri_r,
            ri,
            color="#1f77b4",
            lw=0.9,
            ls="--",
            label="Range-independent, flat median seabed",
        )
        ax.plot(r, sph, color="0.4", lw=0.7, ls=":", label="Spherical")
        ax.axhline(_CONTACT_DB, color="0.6", lw=0.5, ls="-.")
        ax.axhline(_WINDOW_DB, color="0.6", lw=0.5, ls="-.")
        ax.set_xlim(0, r[-1])
        ax.set_ylim(180, 40)
        ax.set_title(f"{name}\n{r[-1]:.0f} km, {_SLICE_F:.0f} Hz, {z_share:.0f} m", fontsize=8)
        ax.set_xlabel("Range (km)", fontsize=8)
        ax.set_ylabel("Propagation loss (dB re 1 m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.4)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.6", lw=0.5, ls="-."))
    labels.append(f"{_CONTACT_DB:.0f} dB contact loss and {_WINDOW_DB:.0f} dB window")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_panel(fig, GROUP, "app_fidelity_slice_tl")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-fidelity-env",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        choices=["env_sediment", "env_profiles", "slice_tl"],
        help="figures to draw (default: all three)",
    )
    args = ap.parse_args(argv)
    want = set(args.only or ["env_sediment", "env_profiles", "slice_tl"])
    if "slice_tl" in want:
        _fig_slice_tl()
    if "env_sediment" in want:
        _fig_env_sediment()
    if "env_profiles" in want:
        _fig_env_profiles()


if __name__ == "__main__":
    main()
