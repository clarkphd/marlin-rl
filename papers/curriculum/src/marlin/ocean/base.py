"""Ocean base classes and the ``OceanSlice`` data structure.

An :class:`OceanSlice` is a 2-D vertical cross-section through the ocean
between two (x, y) surface points.  It is the input to every propagation model.
"""

from __future__ import annotations

import dataclasses
from abc import ABC
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator

from marlin.config.enums import SedimentType
from marlin.constants import SEDIMENT_GRADIENT_LAYER_M, SEDIMENT_PROFILE_DEPTH_TOL_M
from marlin.ocean.sediment import DEFAULT_SEDIMENT

if TYPE_CHECKING:
    from marlin.config.schema import OceanConfig


#: Sound-speed change (m/s) below which consecutive slice columns are treated
#: as the same profile when packing a slice for PyRAM. 1e-6 m/s is six
#: orders below any physical difference and above interpolation rounding.
PROFILE_COLLAPSE_TOL_MS = 1e-6
#: Two sampled sediment property values closer than this are the same class.
SEDIMENT_CLASS_TOL = 1e-9

@dataclasses.dataclass(slots=True)

class OceanSlice:
    """Two-dimensional vertical slice of the ocean along a range line.

    All arrays are indexed ``[range_index, depth_index]``.

    Attributes
    ----------
    sound_speeds : NDArray[np.float64]
        Sound speed (m/s), shape ``(Nr, Nz)``.
    ranges : NDArray[np.float64]
        Range axis (m), shape ``(Nr,)``.
    depths : NDArray[np.float64]
        Depth axis (m), shape ``(Nz,)``.
    bathymetry : NDArray[np.float64]
        Seafloor depth (m) at each range point, shape ``(Nr,)``.
    density : NDArray[np.float64]
        Seabed bulk density (g/cm³), shape ``(Nr,)``.
    ssr : NDArray[np.float64]
        Seabed sound-speed ratio, shape ``(Nr,)``.
    attenuation : NDArray[np.float64]
        Seabed attenuation (dB/wavelength), shape ``(Nr,)``.
    source_depth : float
        Depth of the acoustic source (m).
    receiver_depth : float
        Depth of the receiver / platform (m).
    total_range : float
        Total range of the slice (m).
    rr_mesh : NDArray[np.float64]
        Range mesh grid, shape ``(Nr, Nz)``.
    zz_mesh : NDArray[np.float64]
        Depth mesh grid, shape ``(Nr, Nz)``.
    sediment_gradient_s : float
        Sound-speed gradient below the seabed (1/s); 0 keeps the
        half-space at one speed.
    sediment_gradient_layer_m : float
        Thickness below the seabed over which the gradient applies (m).
    """

    sound_speeds: NDArray[np.float64]
    ranges: NDArray[np.float64]
    depths: NDArray[np.float64]
    bathymetry: NDArray[np.float64]
    density: NDArray[np.float64]
    ssr: NDArray[np.float64]
    attenuation: NDArray[np.float64]
    source_depth: float
    receiver_depth: float
    total_range: float
    rr_mesh: NDArray[np.float64]
    zz_mesh: NDArray[np.float64]
    #: Sediment sound-speed gradient below the seabed (1/s); 0 = constant.
    sediment_gradient_s: float = 0.0
    #: Thickness below the seabed over which the gradient applies (m).
    sediment_gradient_layer_m: float = float(SEDIMENT_GRADIENT_LAYER_M)

    # ── helpers ────────────────────────────────────────────────────────

    def prepare_for_pyram(self) -> dict:
        """Pack into the argument dictionary expected by :mod:`pyram`.

        Returns
        -------
        dict
            Keys: ``z_ss``, ``rp_ss``, ``cw``, ``z_sb``, ``rp_sb``, ``cb``,
            ``rhob``, ``attn``, ``rbzb``.
        """
        # Water column: cw shape = (Nz, Nr) — PyRAM wants (depths, ranges).
        # Keep only the ranges where the profile actually changes. PyRAM
        # re-runs its profile setup (pure-Python, ~1.6 ms per call on a
        # 570-point column) every time the range march crosses a profile
        # boundary, so handing it a profile at every slice point costs a
        # setup per PE step; identical consecutive profiles produce
        # identical matrices, so dropping them leaves the field unchanged
        # (a range-independent slice collapses to a single profile).
        z_ss = self.depths.copy()
        # Tolerance: trilinear interpolation of identical columns leaves
        # differences of order 1e-13 m/s that must not count as a change.
        changed = np.ones(self.sound_speeds.shape[0], dtype=bool)
        changed[1:] = np.any(
            np.abs(np.diff(self.sound_speeds, axis=0)) > PROFILE_COLLAPSE_TOL_MS, axis=1
        )
        cw = self.sound_speeds[changed].T.copy()  # (Nz, Nr_distinct)
        rp_ss = self.ranges[changed].copy()

        # Bathymetry as (range, depth) pairs — stacked columns
        rbzb = np.column_stack([self.ranges, self.bathymetry])

        # Bilinear interpolation can lift a seabed that sits exactly on the
        # deepest SSP sample a few 1e-12 m above it, which pyram rejects
        # outright ("deepest sound speed point must be at or below deepest
        # bathymetry point") and the propagation model then silently falls
        # back to spherical spreading. Snap sub-millimetre overshoots onto
        # the SSP floor; genuine coverage violations (> 1 mm) still reach
        # pyram and fail loudly.
        deepest_ss = float(z_ss[-1])
        overshoot = rbzb[:, 1] - deepest_ss
        rbzb[(overshoot > 0.0) & (overshoot <= 1e-3), 1] = deepest_ss

        # Seabed property profiles (see _seabed_profiles).
        z_sb, rp_sb, cb, rhob, attn = self._seabed_profiles(z_ss)

        return {
            "z_ss": z_ss,
            "rp_ss": rp_ss,
            "cw": cw,
            "z_sb": z_sb,
            "rp_sb": rp_sb,
            "cb": cb,
            "rhob": rhob,
            "attn": attn,
            "rbzb": rbzb,
        }


    def _seabed_profiles(
        self, z_ss: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64],
               NDArray[np.float64], NDArray[np.float64]]:
        """Seabed property profiles along the slice in PyRAM's layout.

        PyRAM takes the seabed sound speed, density and attenuation on one
        depth axis measured from the deepest water point (it adds
        ``z_ss[-1]`` itself) and switches to the next range profile when
        the march passes each ``rp_sb``. A profile is emitted at the first
        point, wherever the sampled sediment class changes and, when a
        sound-speed gradient is configured, wherever the seabed depth moves
        into a new ``SEDIMENT_PROFILE_DEPTH_TOL_M`` quantum, so a class
        boundary crossed by the slice is represented at its range.

        The half-space sound speed at the seabed is ``ssr`` times the water
        sound speed at the local seabed. With a gradient ``g`` it rises by
        ``g`` per metre of burial down to ``sediment_gradient_layer_m``
        below the seabed and is constant beneath. The last axis point is
        kept at ``depths[-1]`` so the PE grid bottom is unchanged by the
        packing; values above the seabed are never read by the solver.
        """
        n = len(self.ranges)
        z_bottom = float(z_ss[-1])
        depth = np.clip(np.asarray(self.bathymetry, dtype=float), float(z_ss[0]), z_bottom)

        # Water sound speed at the local seabed, linear within the column.
        hi = np.clip(np.searchsorted(z_ss, depth, side="right"), 1, len(z_ss) - 1)
        lo = hi - 1
        span = np.maximum(z_ss[hi] - z_ss[lo], 1e-12)
        w = np.clip((depth - z_ss[lo]) / span, 0.0, 1.0)
        rows = np.arange(n)
        c_w = self.sound_speeds[rows, lo] * (1.0 - w) + self.sound_speeds[rows, hi] * w
        ssr = np.asarray(self.ssr, dtype=float)
        density = np.asarray(self.density, dtype=float)
        attenuation = np.asarray(self.attenuation, dtype=float)
        c_b0 = c_w * ssr

        g = max(float(self.sediment_gradient_s), 0.0)
        layer = float(self.sediment_gradient_layer_m)

        emit = np.zeros(n, dtype=bool)
        emit[0] = True
        for arr in (density, ssr, attenuation):
            emit[1:] |= np.abs(np.diff(arr)) > SEDIMENT_CLASS_TOL
        if g > 0.0:
            bins = np.floor(depth / float(SEDIMENT_PROFILE_DEPTH_TOL_M))
            emit[1:] |= bins[1:] != bins[:-1]
        idx = np.flatnonzero(emit)
        rp_sb = np.asarray(self.ranges, dtype=float)[idx]

        rel_bottom = float(self.depths[-1])  # keeps PyRAM's zmax as before
        knots = [0.0, rel_bottom]
        if g > 0.0:
            knots += list(depth[idx] - z_bottom) + list(depth[idx] + layer - z_bottom)
        z_sb = np.unique(np.asarray(knots, dtype=float))
        z_sb = z_sb[(z_sb >= float(depth.min()) - z_bottom - 1e-9) & (z_sb <= rel_bottom + 1e-9)]

        burial = np.clip((z_sb[:, None] + z_bottom) - depth[idx][None, :], 0.0, layer)
        cb = c_b0[idx][None, :] + g * burial
        rhob = np.repeat(density[idx][None, :], len(z_sb), axis=0)
        attn = np.repeat(attenuation[idx][None, :], len(z_sb), axis=0)
        return z_sb, rp_sb, cb, rhob, attn


class BaseOcean(ABC):  # noqa: B024 — shared concrete behaviour; subclasses populate the data arrays
    """Abstract base for all ocean environment types.

    Subclasses only need to populate the data arrays in ``__init__``:

    - ``x_vals``, ``y_vals``, ``z_vals``  — 1-D grid axes
    - ``sound_speeds``  — 3-D (Nx, Ny, Nz) sound-speed field
    - ``_bathy_2d``  — 2-D (Nx, Ny) seafloor depth
    - ``_density``, ``_ssr``, ``_attenuation``  — 2-D (Nx, Ny) sediment grids

    Then call :meth:`_build_interpolators` to construct the look-up objects.
    All slice extraction, bathymetry queries, and SSP queries are handled here.
    """

    def __init__(self, config: OceanConfig) -> None:
        self.config = config

        # Monotonic counter identifying the current sound-speed field.
        # Consumers that cache propagation results (CachedPropagation)
        # key on this; subclasses that mutate their field mid-life
        # (e.g. SSP-mismatch resampling) must call bump_field_version().
        self._field_version = 0

        # Sediment sound-speed gradient (ocean.sediment.gradient), passed to
        # every slice so the PE packing can build the seabed profiles.
        grad = getattr(getattr(config, "sediment", None), "gradient", None)
        self._sediment_gradient_s = float(grad.gradient_s) if grad is not None else 0.0
        self._sediment_gradient_layer_m = (
            float(grad.layer_m) if grad is not None else float(SEDIMENT_GRADIENT_LAYER_M)
        )

        # Subclasses populate these
        self.x_vals: NDArray[np.float64] = np.empty(0)
        self.y_vals: NDArray[np.float64] = np.empty(0)
        self.z_vals: NDArray[np.float64] = np.empty(0)
        self.sound_speeds: NDArray[np.float64] | None = None  # (Nx, Ny, Nz)
        self._bathy_2d: NDArray[np.float64] | None = None  # (Nx, Ny)
        self._density: NDArray[np.float64] | None = None
        self._ssr: NDArray[np.float64] | None = None
        self._attenuation: NDArray[np.float64] | None = None

        # Built by _build_interpolators()
        self._ss_interp: RegularGridInterpolator | None = None
        self._bathy_interp: RegularGridInterpolator | None = None
        self._density_interp: RegularGridInterpolator | None = None
        self._ssr_interp: RegularGridInterpolator | None = None
        self._attn_interp: RegularGridInterpolator | None = None

    # ── shared infrastructure ─────────────────────────────────────────

    def _build_interpolators(self) -> None:
        """Construct RegularGridInterpolators from populated data arrays."""
        self._ss_interp = RegularGridInterpolator(
            (self.x_vals, self.y_vals, self.z_vals),
            self.sound_speeds,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        self._bathy_interp = RegularGridInterpolator(
            (self.x_vals, self.y_vals),
            self._bathy_2d,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        self._density_interp = RegularGridInterpolator(
            (self.x_vals, self.y_vals),
            self._density,
            method="nearest",
            bounds_error=False,
            fill_value=DEFAULT_SEDIMENT.density,
        )
        self._ssr_interp = RegularGridInterpolator(
            (self.x_vals, self.y_vals),
            self._ssr,
            method="nearest",
            bounds_error=False,
            fill_value=DEFAULT_SEDIMENT.ssr,
        )
        self._attn_interp = RegularGridInterpolator(
            (self.x_vals, self.y_vals),
            self._attenuation,
            method="nearest",
            bounds_error=False,
            fill_value=DEFAULT_SEDIMENT.attenuation,
        )

    def _build_sediment_uniform(self, sed_cfg) -> None:
        """Populate sediment grids from config (uniform or default).

        Called by subclass ``__init__`` after ``x_vals`` / ``y_vals`` are set.
        """
        Nx, Ny = len(self.x_vals), len(self.y_vals)
        if sed_cfg.type == SedimentType.UNIFORM:
            self._density = np.full((Nx, Ny), sed_cfg.uniform.density)
            self._ssr = np.full((Nx, Ny), sed_cfg.uniform.ssr)
            self._attenuation = np.full((Nx, Ny), sed_cfg.uniform.attenuation)
        else:
            self._density = np.full((Nx, Ny), DEFAULT_SEDIMENT.density)
            self._ssr = np.full((Nx, Ny), DEFAULT_SEDIMENT.ssr)
            self._attenuation = np.full((Nx, Ny), DEFAULT_SEDIMENT.attenuation)

    # ── public interface (concrete) ───────────────────────────────────

    def get_slice(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        resolution: float = 10.0,
        source_depth: float = 500.0,
        receiver_depth: float = 100.0,
    ) -> OceanSlice:
        """Extract a 2-D vertical slice between two surface points.

        Parameters
        ----------
        start_xy, end_xy
            (x, y) surface positions in metres.
        resolution
            Horizontal spacing along the slice (m).
        source_depth, receiver_depth
            Depths in metres.

        Returns
        -------
        OceanSlice
        """
        dx = end_xy[0] - start_xy[0]
        dy = end_xy[1] - start_xy[1]
        distance = max(float(np.hypot(dx, dy)), 1.0)
        n_pts = max(int(distance / resolution), 2)

        x_line = np.linspace(start_xy[0], end_xy[0], n_pts)
        y_line = np.linspace(start_xy[1], end_xy[1], n_pts)
        ranges = np.linspace(0.0, distance, n_pts)
        xy_pts = np.column_stack([x_line, y_line])

        # 2-D sediment / bathymetry along line
        bathy = self._bathy_interp(xy_pts)  # type: ignore[misc]
        density = self._density_interp(xy_pts)  # type: ignore[misc]
        ssr = self._ssr_interp(xy_pts)  # type: ignore[misc]
        attn = self._attn_interp(xy_pts)  # type: ignore[misc]

        # 3-D sound speed → 2-D slice (n_pts, n_depths)
        z_vals = self.z_vals
        uniform = getattr(self, "_range_independent_profile", None)
        step = getattr(self, "_ssp_range_step_m", None)
        if uniform is None and step:
            # A 3-D field sampled once per interval of at most ``step`` metres (the profile at the interval's
            # midpoint), held constant across the interval: PyRAM re-initialises its profile wherever it changes
            # (prepare_for_pyram keeps only the changes), so a profile at every slice point would cost a setup per
            # range step of the march.
            n_seg = max(int(np.ceil(distance / float(step))), 1)
            seg_len = distance / n_seg
            mids = (np.arange(n_seg) + 0.5) * seg_len
            mx = start_xy[0] + dx * mids / distance
            my = start_xy[1] + dy * mids / distance
            pts_3d = np.column_stack([np.repeat(mx, len(z_vals)), np.repeat(my, len(z_vals)), np.tile(z_vals, n_seg)])
            prof = self._ss_interp(pts_3d).reshape(n_seg, len(z_vals))  # type: ignore[misc]
            seg = np.minimum((ranges / seg_len).astype(int), n_seg - 1)
            ss = prof[seg]
        elif uniform is not None and uniform.size == z_vals.size:
            # Range-independent field: every column is the same real profile,
            # so skip the (n_pts × n_depths)-point trilinear interpolation.
            ss = np.broadcast_to(uniform, (n_pts, z_vals.size)).copy()
        else:
            x_rep = np.repeat(x_line, len(z_vals))
            y_rep = np.repeat(y_line, len(z_vals))
            z_rep = np.tile(z_vals, n_pts)
            pts_3d = np.column_stack([x_rep, y_rep, z_rep])
            ss = self._ss_interp(pts_3d).reshape(n_pts, len(z_vals))  # type: ignore[misc]

        rr_mesh, zz_mesh = np.meshgrid(ranges, z_vals, indexing="ij")

        return OceanSlice(
            sound_speeds=ss,
            ranges=ranges,
            depths=z_vals,
            bathymetry=bathy,
            density=density,
            ssr=ssr,
            attenuation=attn,
            source_depth=source_depth,
            receiver_depth=receiver_depth,
            total_range=distance,
            rr_mesh=rr_mesh,
            zz_mesh=zz_mesh,
            sediment_gradient_s=float(getattr(self, "_sediment_gradient_s", 0.0)),
            sediment_gradient_layer_m=float(
                getattr(self, "_sediment_gradient_layer_m", float(SEDIMENT_GRADIENT_LAYER_M))
            ),
        )

    def get_bathymetry_at(self, x: float, y: float) -> float:
        """Return seafloor depth (m) at position (x, y)."""
        return float(self._bathy_interp(np.array([[x, y]]))[0])  # type: ignore[misc]

    def get_ssp_at(self, x: float, y: float) -> tuple[NDArray, NDArray]:
        """Return ``(depths, sound_speeds)`` profile at surface position (x, y)."""
        pts = np.column_stack(
            [
                np.full(len(self.z_vals), x),
                np.full(len(self.z_vals), y),
                self.z_vals,
            ]
        )
        ss = self._ss_interp(pts)  # type: ignore[misc]
        return self.z_vals.copy(), ss

    # ── properties ────────────────────────────────────────────────────

    @property
    def field_version(self) -> int:
        """Counter identifying the current sound-speed field state."""
        return self._field_version

    def bump_field_version(self) -> None:
        """Mark the sound-speed field as changed (invalidates PL caches)."""
        self._field_version += 1

    @property
    def x_size(self) -> float:
        """Domain extent in x (m)."""
        return float(self.x_vals[-1] - self.x_vals[0]) if len(self.x_vals) > 1 else 0.0

    @property
    def y_size(self) -> float:
        """Domain extent in y (m)."""
        return float(self.y_vals[-1] - self.y_vals[0]) if len(self.y_vals) > 1 else 0.0

    @property
    def z_size(self) -> float:
        """Domain extent in z (m)."""
        return float(self.z_vals[-1]) if len(self.z_vals) > 0 else 0.0
