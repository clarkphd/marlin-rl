"""PyRAM against exact reference solutions that are not parabolic equations.

The port of RAM was checked against Collins's Fortran RAM (same method). This
step checks the method and MARLIN's use of it against solutions of a
different kind:

  wavenumber integration   the depth-separated Helmholtz equation is solved
                           by finite differences for every horizontal
                           wavenumber on a contour below the real axis and
                           transformed back with a Bessel quadrature (Jensen
                           et al. 2011, Ch. 4); exact for a range-independent
                           medium, including a leaky waveguide over a slow
                           sediment, where no mode is trapped;
  normal modes             the Pekeris waveguide over a fast sediment, from
                           the characteristic equation (Ch. 5); exact beyond
                           a few water depths where the continuous spectrum
                           has decayed;
  image solution           Lloyd's mirror, the exact field of a point source
                           under a pressure-release surface in an unbounded
                           fluid.

Cases: (A) Lloyd's mirror at 15 Hz; (B) Pekeris waveguide, 100 m over medium
sand at 15 and 50 Hz; (C) 33 m over the HFEVA deep-ocean clay of the North
Sea box at 15 Hz (no trapped mode); (D) the Range-independent slice of every
comparison site of the fidelity-sites step (box-median profile, most common
sediment class) at 15 Hz. PyRAM is run at the environment's default numerics
(lambda/8, 20 wavelengths of absorbing layer) and at the converged numerics
of the comparison (lambda/32, 80 wavelengths).

Feeds the supplement's two figures of the parabolic-equation solver against
reference solutions (the canonical cases and the nine sites) and the
agreement quoted in the paper's verification paragraph.

Cases A to C need no input; case D reads the global GEBCO grid and the CMEMS
profiles. Writes, in the output group ``verification``,
``pe_reference.json`` (every curve and its error measures) and the figures
``pe_reference_canonical.pdf/.png`` and ``pe_reference_sites.pdf/.png``.

Light: cases A to C take about ten seconds, and case D, which builds the nine
ocean models and integrates over wavenumber out to 100 km at the deep sites,
five to ten seconds per site. ``--figures-only`` redraws from the stored
results in a second.

    python -m experiments.paper_a run verify-pe-reference [--only lloyd pekeris clay sites]
                                                          [--sites slug ...] [--figures-only]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import hankel1, jv

from .. import paths
from ..sites import SITES
from ..style import TEXT_WIDTH_IN, apply_style, save_panel

GROUP = "verification"
# Source level minus noise level minus detection threshold of the search task.
CONTACT_PL_DB = 90.0
WINDOW_DB = 145.0  # losses above this are not relied upon
R_MIN_WAVELENGTHS = 5.0  # the comparison starts a few wavelengths out
ATTN_TO_IM = 1.0 / (40.0 * math.pi * math.log10(math.e))  # dB/wavelength -> Im(k)/Re(k)


# ── exact references ─────────────────────────────────────────────────────


def lloyds_mirror(f: float, c: float, zs: float, zr: float, r: np.ndarray) -> np.ndarray:
    """Loss (dB re 1 m) of a point source under a pressure-release surface."""
    k = 2.0 * math.pi * f / c
    r1 = np.hypot(r, zr - zs)
    r2 = np.hypot(r, zr + zs)
    p = np.exp(1j * k * r1) / r1 - np.exp(1j * k * r2) / r2
    return -20.0 * np.log10(np.abs(p))


def pekeris_modes(
    f: float, c1: float, h: float, c2: float, rho2: float, zs: float, zr: float, r: np.ndarray
) -> tuple[np.ndarray, int]:
    """Loss of the lossless Pekeris waveguide from its trapped modes (rho1 = 1)."""
    w = 2.0 * math.pi * f
    k1, k2 = w / c1, w / c2
    if k2 >= k1:
        return np.full(r.shape, np.nan), 0

    # characteristic equation tan(kz h) = -rho2 kz / gamma on kr in (k2, k1)
    def fchar(kr):
        kz = np.sqrt(k1**2 - kr**2)
        g = np.sqrt(kr**2 - k2**2)
        return np.tan(kz * h) + rho2 * kz / g

    # scan kz in (0, k_z,max) avoiding the tangent poles
    kz_max = math.sqrt(k1**2 - k2**2)
    kz_grid = np.linspace(1e-6, kz_max - 1e-9, 200_001)
    kr_grid = np.sqrt(k1**2 - kz_grid**2)
    val = fchar(kr_grid)
    roots = []
    for i in range(len(kz_grid) - 1):
        if np.sign(val[i]) != np.sign(val[i + 1]) and abs(val[i]) < 50 and abs(val[i + 1]) < 50:
            a, b = kr_grid[i + 1], kr_grid[i]  # kr decreases with kz
            fa = fchar(a)
            for _ in range(80):
                m = 0.5 * (a + b)
                fm = fchar(m)
                if np.sign(fm) == np.sign(fa):
                    a, fa = m, fm
                else:
                    b = m
            roots.append(0.5 * (a + b))
    p = np.zeros(r.shape, dtype=complex)
    for kr in roots:
        kz = math.sqrt(k1**2 - kr**2)
        g = math.sqrt(kr**2 - k2**2)
        s = math.sin(kz * h)
        norm2 = (h / 2.0 - math.sin(2.0 * kz * h) / (4.0 * kz)) + s * s / (2.0 * g * rho2)
        psi_s = math.sin(kz * zs) / math.sqrt(norm2)
        psi_r = math.sin(kz * zr) / math.sqrt(norm2)
        p += psi_s * psi_r * hankel1(0, kr * r)
    p *= 1j / 4.0
    return -20.0 * np.log10(4.0 * math.pi * np.abs(p)), len(roots)


def wavenumber_integration(
    f: float,
    z: np.ndarray,
    c: np.ndarray,
    h_bottom: float,
    c_b: float,
    rho_b: float,
    attn_b: float,
    zs: float,
    zr: float,
    r: np.ndarray,
    dz: float,
    k_max_factor: float = 3.0,
    chunk: int = 400,
) -> np.ndarray:
    """Loss at depth zr and ranges r for a range-independent water column
    c(z) (rho = 1, lossless) over a homogeneous half-space (c_b, rho_b,
    attn_b in dB per wavelength) below z = h_bottom, pressure release at z = 0.

    The depth Green's function G'' + (k(z)^2 - kr^2) G = -delta(z - zs) is
    split as G = G_L + G_R, where G_L is the image (Lloyd's mirror) Green's
    function of a homogeneous medium at the source's sound speed under the
    pressure-release surface, whose Hankel transform is known in closed form,
    and the residual G_R, driven by the profile difference (k^2 - k_s^2) G_L
    and by the seabed, is solved by second-order finite differences with the
    half-space entered as a radiation condition at the seabed. G_R decays
    exponentially in the evanescent spectrum, which the plain integrand does
    not when the receiver is near the source depth. Every kr lies on the
    contour kr' - i*eps (poles of attenuating and trapped modes lie above the
    real axis); p(r, zr) = p_L + (1/2pi) int G_R J0(kr r) kr dkr, and the loss
    is -20 log10(4 pi |p|) so the free field is e^{ikR}/(4 pi R).
    """
    w = 2.0 * math.pi * f
    n = int(round(h_bottom / dz))
    zg = np.arange(n + 1) * dz
    cg = np.interp(zg, z, c)
    k2 = (w / cg) ** 2
    c_bc = c_b / (1.0 + 1j * attn_b * ATTN_TO_IM)  # complex speed: k_b = w/c_b (1 + i eta)
    kb = w / c_bc
    r_max = float(np.max(r))
    eps = 3.0 / r_max
    dk = eps / 4.0
    k_w = w / float(np.min(cg))
    kr_real = np.arange(0.5 * dk, k_max_factor * k_w, dk)
    js = int(round(zs / dz))
    jr = int(round(zr / dz))
    assert 0 < js < n and 0 < jr < n, "source and receiver must lie inside the water column"
    ks2 = float(k2[js])  # the image solution's medium
    ks = math.sqrt(ks2)
    zw = zg[1 : n + 1]  # depths of the unknowns
    p = np.zeros(r.shape, dtype=complex)
    inv_h2 = 1.0 / dz**2
    for i0 in range(0, len(kr_real), chunk):
        kr = kr_real[i0 : i0 + chunk] - 1j * eps  # (m,)
        m = len(kr)
        kzb = np.sqrt(kb**2 - kr**2)  # Im >= 0 on this contour
        kzs = np.sqrt(ks2 - kr**2)  # image medium, same branch
        # image Green's function at every unknown depth and its derivative at the seabed
        gl = (1j / (2.0 * kzs))[None, :] * (
            np.exp(1j * np.outer(np.abs(zw - zs), kzs)) - np.exp(1j * np.outer(zw + zs, kzs))
        )
        gl_h = gl[n - 1]
        dgl_h = (1j / (2.0 * kzs)) * (
            1j * kzs * np.exp(1j * kzs * (h_bottom - zs))
            - 1j * kzs * np.exp(1j * kzs * (h_bottom + zs))
        )
        # unknowns G_R at nodes 1..n (G_R = 0 at the surface); ghost point at n+1 from the Robin condition
        diag = np.empty((n, m), dtype=complex)
        diag[:] = (-2.0 * inv_h2 + k2[1 : n + 1])[:, None] - (kr**2)[None, :]
        diag[n - 1] += 2j * dz * inv_h2 * kzb / rho_b  # (2/h^2) * h * i kzb / rho_b, rho_w = 1
        lower = np.full(n - 1, inv_h2, dtype=complex)  # coefficient of p_{j-1}
        upper = np.full(n - 1, inv_h2, dtype=complex)  # coefficient of p_{j+1}
        lower[n - 2] = 2.0 * inv_h2  # last row: the ghost point doubles p_{n-1}
        rhs = -(k2[1 : n + 1] - ks2)[:, None] * gl  # profile difference drives the residual
        rhs[n - 1] -= (2.0 / dz) * (
            1j * kzb * gl_h / rho_b - dgl_h
        )  # seabed: G_R' - i kzb G_R / rho_b = i kzb G_L / rho_b - G_L'
        # Thomas algorithm, vectorised over kr
        cp = np.empty((n - 1, m), dtype=complex)
        dp = np.empty((n, m), dtype=complex)
        cp[0] = upper[0] / diag[0]
        dp[0] = rhs[0] / diag[0]
        for j in range(1, n):
            den = diag[j] - lower[j - 1] * cp[j - 1]
            if j < n - 1:
                cp[j] = upper[j] / den
            dp[j] = (rhs[j] - lower[j - 1] * dp[j - 1]) / den
        gj = dp[n - 1].copy()
        for j in range(n - 2, jr - 2, -1):  # back-substitute down to the receiver row
            gj = dp[j] - cp[j] * gj
        p += np.einsum("m,rm->r", gj * kr * dk, jv(0, np.outer(r, kr)))
    p /= 2.0 * math.pi
    r1 = np.hypot(r, zr - zs)
    r2 = np.hypot(r, zr + zs)
    p += (np.exp(1j * ks * r1) / r1 - np.exp(1j * ks * r2) / r2) / (4.0 * math.pi)
    return -20.0 * np.log10(4.0 * math.pi * np.abs(p))


# ── pyRAM on the same problems ───────────────────────────────────────────


def _slice(
    z: np.ndarray,
    c: np.ndarray,
    h_bottom: float,
    rho_b: float,
    ssr: float,
    attn_b: float,
    zs: float,
    zr: float,
    r_max: float,
    dr_slice: float = 100.0,
):
    from marlin.ocean.base import OceanSlice

    n = int(r_max / dr_slice) + 1
    ranges = np.linspace(0.0, r_max, n)
    rr, zz = np.meshgrid(ranges, z, indexing="ij")
    return OceanSlice(
        sound_speeds=np.tile(c, (n, 1)),
        ranges=ranges,
        depths=z,
        bathymetry=np.full(n, h_bottom),
        density=np.full(n, rho_b),
        ssr=np.full(n, ssr),
        attenuation=np.full(n, attn_b),
        source_depth=zs,
        receiver_depth=zr,
        total_range=r_max,
        rr_mesh=rr,
        zz_mesh=zz,
        sediment_gradient_s=0.0,
        sediment_gradient_layer_m=0.0,
    )


def _pyram_loss(
    sl, f: float, zs: float, zr: float, r: np.ndarray, dz_coeff: float, lyrw: int
) -> tuple[np.ndarray, float]:
    from marlin.acoustics.pyram import PyRAMModel

    res = PyRAMModel(dz_coeff=dz_coeff, lyrw=lyrw).run(sl, f, zs, zr)
    assert res.model_name == "pyram", res.model_name
    pl = np.asarray(res.pl_grid)  # (Nr, Nz)
    zg = np.asarray(res.depths)
    j = int(np.argmin(np.abs(zg - zr)))
    line = pl[:, j]
    return np.interp(r, np.asarray(res.ranges), line), float(res.runtime_s)


# ── cases ────────────────────────────────────────────────────────────────


def _metrics(ref: np.ndarray, pe: np.ndarray, r: np.ndarray, f: float, c: float = 1500.0) -> dict:
    lam = c / f
    m = (r >= R_MIN_WAVELENGTHS * lam) & np.isfinite(ref) & (ref <= WINDOW_DB)
    d = np.abs(pe - ref)[m]

    def contact(x):
        ok = np.where(x <= CONTACT_PL_DB)[0]
        return float(r[ok[-1]]) / 1000.0 if len(ok) else 0.0

    return {
        "n": int(m.sum()),
        "mean_abs_db": float(d.mean()) if m.any() else None,
        "p90_abs_db": float(np.percentile(d, 90)) if m.any() else None,
        "max_abs_db": float(d.max()) if m.any() else None,
        "contact_ref_km": contact(np.where(np.isfinite(ref), ref, 999.0)),
        "contact_pe_km": contact(pe),
    }


def _case_lloyd(f: float = 15.0) -> dict:
    c, zs, zr = 1500.0, 50.0, 50.0
    r = np.arange(200.0, 20_000.0 + 1, 50.0)
    ref = lloyds_mirror(f, c, zs, zr, r)
    z = np.arange(0.0, 3000.0 + 1, 10.0)
    cprof = np.full(z.shape, c)
    # the "sediment" is more water: same speed and density, no loss
    sl = _slice(z, cprof, 3000.0, 1.0, 1.0, 0.0, zs, zr, float(r[-1]))
    out = {
        "name": "Lloyd's mirror, 15 Hz, source and receiver at 50 m",
        "short": "Lloyd's mirror, 15 Hz",
        "f": f,
        "r_km": (r / 1000).tolist(),
        "ref": ref.tolist(),
        "pyram": {},
    }
    for label, dzc, ly in (("default", 0.125, 20), ("converged", 1 / 32, 80)):
        pe, t = _pyram_loss(sl, f, zs, zr, r, dzc, ly)
        out["pyram"][label] = {"pl": pe.tolist(), "runtime_s": t, **_metrics(ref, pe, r, f)}
    wi = wavenumber_integration(f, z, cprof, 3000.0, c, 1.0, 0.0, zs, zr, r, dz=c / f / 64)
    out["wavenumber_integration"] = {"pl": wi.tolist(), **_metrics(ref, wi, r, f)}
    return out


def _case_pekeris(f: float, sediment: str = "Medium Sand") -> dict:
    from marlin.ocean.sediment import _SEDIMENT_TABLE

    sed = next((s for s in _SEDIMENT_TABLE if sediment.lower() in s.name.lower()), None)
    assert sed is not None, [s.name for s in _SEDIMENT_TABLE]
    c, h, zs, zr = 1500.0, 100.0, 30.0, 50.0
    r = np.arange(200.0, 30_000.0 + 1, 50.0)
    z = np.arange(0.0, 200.0 + 1, 2.0)
    cprof = np.full(z.shape, c)
    c_b = sed.ssr * c
    ref = wavenumber_integration(
        f, z, cprof, h, c_b, sed.density, sed.attenuation, zs, zr, r, dz=c / f / 64
    )
    modes, n_modes = pekeris_modes(f, c, h, c_b, sed.density, zs, zr, r)  # lossless companion
    sl = _slice(z, cprof, h, sed.density, sed.ssr, sed.attenuation, zs, zr, float(r[-1]))
    out = {
        "name": f"Pekeris, 100 m over {sediment.lower()} (ssr {sed.ssr}, {sed.density} g/cc, {sed.attenuation} dB/wavelength), {f:g} Hz",
        "short": f"100 m over {sediment.lower()}, {f:g} Hz",
        "f": f,
        "r_km": (r / 1000).tolist(),
        "ref": ref.tolist(),
        "modes_lossless": modes.tolist(),
        "n_modes": n_modes,
        "pyram": {},
    }
    for label, dzc, ly in (("default", 0.125, 20), ("converged", 1 / 32, 80)):
        pe, t = _pyram_loss(sl, f, zs, zr, r, dzc, ly)
        out["pyram"][label] = {"pl": pe.tolist(), "runtime_s": t, **_metrics(ref, pe, r, f)}
    return out


def _case_clay(f: float = 15.0) -> dict:
    from marlin.ocean.sediment import DEFAULT_SEDIMENT as sed

    c, h, zs, zr = 1500.0, 33.0, 15.0, 12.0
    r = np.arange(200.0, 30_000.0 + 1, 50.0)
    z = np.arange(0.0, 100.0 + 1, 1.0)
    cprof = np.full(z.shape, c)
    ref = wavenumber_integration(
        f, z, cprof, h, sed.ssr * c, sed.density, sed.attenuation, zs, zr, r, dz=c / f / 64
    )
    sl = _slice(z, cprof, h, sed.density, sed.ssr, sed.attenuation, zs, zr, float(r[-1]))
    out = {
        "name": f"33 m over deep-ocean clay (ssr {sed.ssr}, {sed.density} g/cc, {sed.attenuation} dB/wavelength), {f:g} Hz, no trapped mode",
        "short": f"33 m over clay, {f:g} Hz, no trapped mode",
        "f": f,
        "r_km": (r / 1000).tolist(),
        "ref": ref.tolist(),
        "pyram": {},
    }
    for label, dzc, ly in (
        ("default", 0.125, 20),
        ("converged", 1 / 32, 80),
        ("converged, 320 wavelengths", 1 / 32, 320),
    ):
        pe, t = _pyram_loss(sl, f, zs, zr, r, dzc, ly)
        out["pyram"][label] = {"pl": pe.tolist(), "runtime_s": t, **_metrics(ref, pe, r, f)}
    return out


def _case_sites(f: float = 15.0, sites: list[str] | None = None) -> list[dict]:
    from marlin.acoustics.pyram import PyRAMModel

    from ..fidelity import site_statistics as fs

    out = []
    for name, slug, lat, lon, cls in SITES:
        if sites and slug not in sites:
            continue
        t0 = time.time()
        d_max, _ = fs.box_depths(lat, lon)
        fs.set_site(fs.build_ocean(lat, lon, d_max), PyRAMModel(lyrw=fs.LYRW, dz_coeff=fs.DZ_STAT))
        zs = fs.fixed_source_depth()  # the fixed source of the comparison, inside the flat column
        zr = zs
        deep = d_max >= fs.DEEP_SITE_M
        r_max = 100_000.0 if deep else 30_000.0
        sl = fs.ri_slice(r_max, zs, zr)
        z = np.asarray(sl.depths)
        cprof = np.asarray(sl.sound_speeds[0])
        h = float(sl.bathymetry[0])
        rho_b, ssr, attn = float(sl.density[0]), float(sl.ssr[0]), float(sl.attenuation[0])
        c_h = float(np.interp(h, z, cprof))
        r = np.arange(200.0, r_max + 1, 100.0 if deep else 50.0)
        ref = wavenumber_integration(
            f,
            z,
            cprof,
            h,
            ssr * c_h,
            rho_b,
            attn,
            zs,
            zr,
            r,
            dz=(1500.0 / f) / (32 if deep else 64),
        )
        rec = {
            "name": name,
            "slug": slug,
            "class": cls,
            "f": f,
            "water_m": h,
            "source_m": zs,
            "receiver_m": zr,
            "sediment": {"ssr": ssr, "density": rho_b, "attenuation": attn, "c_b": ssr * c_h},
            "r_km": (r / 1000).tolist(),
            "ref": ref.tolist(),
            "pyram": {},
        }
        for label, dzc, ly in (("default", 0.125, 20), ("converged", 1 / 32, 80)):
            pe, t = _pyram_loss(sl, f, zs, zr, r, dzc, ly)
            rec["pyram"][label] = {"pl": pe.tolist(), "runtime_s": t, **_metrics(ref, pe, r, f)}
        m = rec["pyram"]["converged"]
        print(
            f"  {name}: water {h:.0f} m, source {zs:.0f} m, ssr {ssr:.2f}; converged pyRAM vs wavenumber integration "
            f"mean {m['mean_abs_db']:.2f} dB, p90 {m['p90_abs_db']:.2f}, max {m['max_abs_db']:.2f} over {m['n']} ranges below {WINDOW_DB:.0f} dB; "
            f"contact {m['contact_ref_km']:.2f} vs {m['contact_pe_km']:.2f} km; {time.time() - t0:.0f} s",
            flush=True,
        )
        out.append(rec)
    return out


# ── figure ───────────────────────────────────────────────────────────────


def _figure(cases: list[dict], tag: str) -> None:
    apply_style()
    n = len(cases)
    cols = 3 if n > 4 else min(n, 2)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(TEXT_WIDTH_IN, 1.7 * rows + 0.5), squeeze=False)
    for ax, c in zip(axes.flat, cases, strict=False):
        r = np.asarray(c["r_km"])
        ax.plot(
            r,
            c["ref"],
            color="black",
            lw=0.9,
            label="image solution" if "wavenumber_integration" in c else "wavenumber integration",
        )
        ax.plot(
            r,
            c["pyram"]["default"]["pl"],
            color="#1f77b4",
            lw=0.7,
            ls="--",
            label="pyRAM, $\\lambda/8$, 20 wavelengths",
        )
        ax.plot(
            r,
            c["pyram"]["converged"]["pl"],
            color="#d62728",
            lw=0.8,
            label="pyRAM, $\\lambda/32$, 80 wavelengths",
        )
        ax.axhline(CONTACT_PL_DB, color="0.6", lw=0.5, ls=":")
        ax.set_ylim(150 if r[-1] <= 31 else 140, 40)
        ax.set_xlim(0, r[-1])
        ax.set_title(
            c.get("short", c["name"])
            if "slug" not in c
            else f"{c['name']}, {c['water_m']:.0f} m, ssr {c['sediment']['ssr']:.2f}",
            fontsize=8,
        )
        ax.set_xlabel("Range (km)", fontsize=8)
        ax.set_ylabel("Propagation loss (dB re 1 m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.4)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(
        fontsize=6.5, loc="upper right" if tag == "sites" else "lower left", frameon=False
    )
    fig.tight_layout()
    save_panel(fig, GROUP, f"pe_reference_{tag}")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run verify-pe-reference",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        choices=["lloyd", "pekeris", "clay", "sites"],
        help="cases to recompute (default: all four); the others are kept from pe_reference.json",
    )
    ap.add_argument(
        "--sites", nargs="*", default=None, help="site slugs of case D (default: all nine)"
    )
    ap.add_argument("--figures-only", action="store_true", help="redraw from pe_reference.json")
    args = ap.parse_args(argv)
    out_dir = paths.output_dir(GROUP)
    if args.figures_only:
        res = json.loads((out_dir / "pe_reference.json").read_text())
        canon = [res[k] for k in ("lloyd", "pekeris_15", "pekeris_50", "clay_15") if k in res]
        if canon:
            _figure(canon, "canonical")
        if res.get("sites"):
            _figure(res["sites"], "sites")
        return
    want = set(args.only or ["lloyd", "pekeris", "clay", "sites"])
    res = (
        json.loads((out_dir / "pe_reference.json").read_text())
        if (out_dir / "pe_reference.json").exists()
        else {}
    )
    if "lloyd" in want:
        res["lloyd"] = _case_lloyd()
        _report(res["lloyd"])
    if "pekeris" in want:
        res["pekeris_15"] = _case_pekeris(15.0)
        _report(res["pekeris_15"])
        res["pekeris_50"] = _case_pekeris(50.0)
        _report(res["pekeris_50"])
    if "clay" in want:
        res["clay_15"] = _case_clay()
        _report(res["clay_15"])
    if "sites" in want:
        res["sites"] = _case_sites(15.0, args.sites)
    (out_dir / "pe_reference.json").write_text(json.dumps(res, indent=1))
    canon = [res[k] for k in ("lloyd", "pekeris_15", "pekeris_50", "clay_15") if k in res]
    if canon:
        _figure(canon, "canonical")
    if res.get("sites"):
        _figure(res["sites"], "sites")
    print("  wrote", out_dir / "pe_reference.json")


def _report(c: dict) -> None:
    print(f"  {c['name']}")
    for label, m in c["pyram"].items():
        print(
            f"    pyRAM {label:28s}: mean {m['mean_abs_db']:.2f} dB, p90 {m['p90_abs_db']:.2f}, max {m['max_abs_db']:.2f} over {m['n']} ranges; "
            f"contact {m['contact_ref_km']:.2f} vs {m['contact_pe_km']:.2f} km; {m['runtime_s']:.1f} s",
            flush=True,
        )
    if "wavenumber_integration" in c:
        m = c["wavenumber_integration"]
        print(
            f"    wavenumber integration vs image: mean {m['mean_abs_db']:.3f} dB, max {m['max_abs_db']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
