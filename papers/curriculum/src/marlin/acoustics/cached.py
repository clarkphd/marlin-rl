"""Cached propagation — the Range-independent setting (``mode: median``).

The medium is reduced to its range-independent form before the one solve:
the domain's median sound speed profile (or the ocean's own
range-independent profile when it holds one), a flat seabed at the
domain's median depth, and the domain's most common sediment class. With
nothing varying along range or bearing, the single solved bearing is exact
at every bearing, and each step interpolates the stored field at its own
range and depth. Range-dependent bathymetry and profiles belong to
``mode: full``.

Two performance properties matter here (see
``experiments/paper_a/benchmark_pyram.py``):

* **Per-step lookups** use a hand-rolled bilinear interpolation over the
  regular (range, depth) grid. The previous scipy
  ``RegularGridInterpolator`` call cost ≈0.9 ms per query — it capped
  cached-mode stepping at ≈1 k steps/s, an order of magnitude below the
  spherical fast path for a lookup that is arithmetically trivial.
* **Per-episode precomputes** are memoised across episodes, keyed on
  everything that determines the field: frequency, source position and
  depth, slice resolution, and the ocean's ``field_version`` (bumped
  whenever the ocean's sound-speed field changes, e.g. SSP-mismatch
  resampling). A stationary source over a static ocean therefore pays
  for exactly one PE solve per training run instead of one per episode;
  scenarios that genuinely change the field (moving/randomised sources,
  mismatch oceans) miss the cache by construction and recompute.
"""

from __future__ import annotations

import logging
import time as _time
from collections import OrderedDict

import numpy as np
from numpy.typing import NDArray

from marlin.acoustics.base import PropagationBase
from marlin.acoustics.result import PLResult
from marlin.ocean.base import BaseOcean, OceanSlice

logger = logging.getLogger(__name__)

#: Maximum number of distinct pre-computed fields kept per environment.
#: Bounds memory for curricula that sweep a handful of source set-ups;
#: typical fields are a few MB each.
DEFAULT_FIELD_CACHE_SIZE = 8


class _Field:
    """One pre-computed PL field with fast bilinear lookup."""

    __slots__ = ("result", "ranges", "depths", "grid", "fill")

    def __init__(self, result: PLResult) -> None:
        self.result = result
        self.ranges: NDArray[np.float64] = np.asarray(result.ranges, dtype=float)
        self.depths: NDArray[np.float64] = np.asarray(result.depths, dtype=float)
        self.grid: NDArray[np.float64] = np.asarray(result.pl_grid, dtype=float)
        # Outside the computed field, fall back to the worst PL in the
        # grid (same semantics as the previous RegularGridInterpolator
        # with bounds_error=False, fill_value=max).
        self.fill = float(np.max(self.grid))

    def lookup(self, r: float, z: float) -> float:
        """Bilinear PL lookup at (range, depth); fill outside the grid.

        PyRAM writes its grid from one depth step below the surface to the
        last step above the deepest seabed point, so a receiver can sit in
        the water column yet outside the grid rows. Above the first row the
        field amplitude falls linearly to zero at the pressure-release
        surface, as PyRAM's own receiver line assumes, so the loss there is
        the first row's plus 20 log10 of the depth ratio; within one depth
        step below the last row the last row is used, the field being
        continuous across the seabed. Only points beyond those bands, or
        outside the range axis, take the fill value.
        """
        rg, zg, g = self.ranges, self.depths, self.grid
        extra = 0.0
        if 0.0 < z < zg[0]:
            extra = 20.0 * np.log10(zg[0] / z)
            z = zg[0]
        elif len(zg) > 1 and zg[-1] < z <= zg[-1] + (zg[-1] - zg[-2]):
            z = zg[-1]
        if r < rg[0] or r > rg[-1] or z < zg[0] or z > zg[-1]:
            return self.fill
        i = int(np.searchsorted(rg, r))
        i = min(max(i, 1), len(rg) - 1)
        j = int(np.searchsorted(zg, z))
        j = min(max(j, 1), len(zg) - 1)
        r0, r1 = rg[i - 1], rg[i]
        z0, z1 = zg[j - 1], zg[j]
        tr = (r - r0) / (r1 - r0) if r1 > r0 else 0.0
        tz = (z - z0) / (z1 - z0) if z1 > z0 else 0.0
        return float(
            (1 - tr) * (1 - tz) * g[i - 1, j - 1]
            + tr * (1 - tz) * g[i, j - 1]
            + (1 - tr) * tz * g[i - 1, j]
            + tr * tz * g[i, j]
        ) + extra


class CachedPropagation(PropagationBase):
    """Pre-computed PL field with interpolation at query time.

    The PL field is computed during :meth:`precompute` from the median
    SSP of the domain centre and memoised across episodes (see module
    docstring). Subsequent calls to :meth:`run` / :meth:`run_at` only
    interpolate.

    Parameters
    ----------
    inner_model
        The full propagation model to use for the pre-computation.
    ocean
        The ocean model (needed to extract a representative slice).
    slice_resolution_m
        Horizontal resolution of the pre-computation slice (config
        ``propagation.slice_resolution_m``; previously hardcoded 10 m).
    cache_size
        Number of distinct fields memoised (FIFO eviction).
    reuse_field
        Key the memo on the reduced medium itself (profile, flat seabed,
        sediment) instead of the source position and the ocean's field
        version, and solve to the domain diagonal so one field serves
        every source position. The reduced medium is range-independent,
        so the field is the same wherever the source sits; without this
        a random source position misses the memo every episode.
    """

    name = "cached"

    def __init__(
        self,
        inner_model: PropagationBase,
        ocean: BaseOcean,
        slice_resolution_m: float = 10.0,
        cache_size: int = DEFAULT_FIELD_CACHE_SIZE,
        reuse_field: bool = False,
    ) -> None:
        self._inner = inner_model
        self._ocean = ocean
        self._resolution = float(slice_resolution_m)
        self._cache: OrderedDict[tuple, _Field] = OrderedDict()
        self._cache_size = int(cache_size)
        self._reuse_field = bool(reuse_field)
        self._active: _Field | None = None
        self.cache_hits = 0
        self.cache_misses = 0

    # ── pre-computation ───────────────────────────────────────────────

    def _cache_key(
        self, frequency: float, source_xy: tuple[float, float], source_depth: float
    ) -> tuple:
        return (
            round(float(frequency), 9),
            round(float(source_xy[0]), 6),
            round(float(source_xy[1]), 6),
            round(float(source_depth), 6),
            self._resolution,
            self._ocean.field_version,
        )

    def precompute(
        self,
        frequency: float,
        source_xy: tuple[float, float],
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        """Compute (or restore) the baseline PL field for this episode.

        The receiver depth does not influence the field itself — the
        grid spans all depths — so it is not part of the cache key; the
        returned result's ``pl_at_receiver`` is refreshed for the
        requested depth either way.

        Returns
        -------
        PLResult
            The full propagation result for the active field.
        """
        if self._reuse_field:
            return self._precompute_reused(frequency, source_depth, receiver_depth)
        key = self._cache_key(frequency, source_xy, source_depth)
        field = self._cache.get(key)
        if field is None:
            self.cache_misses += 1
            # Use a radial slice from source to the farthest domain corner
            x_max, y_max = self._ocean.x_size, self._ocean.y_size
            sx, sy = source_xy
            corners = [
                (0.0, 0.0), (x_max, 0.0), (0.0, y_max), (x_max, y_max),
            ]
            corner = max(corners, key=lambda c: (c[0] - sx) ** 2 + (c[1] - sy) ** 2)
            sl = self._ocean.get_slice(
                source_xy,
                corner,
                resolution=self._resolution,
                source_depth=source_depth,
                receiver_depth=receiver_depth,
            )
            sl = self._range_independent_slice(sl)
            result = self._inner.run(sl, frequency, source_depth, receiver_depth)
            field = _Field(result)
            self._cache[key] = field
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self.cache_hits += 1
            self._cache.move_to_end(key)

        self._active = field
        return field.result

    def _precompute_reused(
        self, frequency: float, source_depth: float, receiver_depth: float
    ) -> PLResult:
        """One field per reduced medium, solved along the domain diagonal."""
        sl = self._ocean.get_slice(
            (0.0, 0.0),
            (self._ocean.x_size, self._ocean.y_size),
            resolution=self._resolution,
            source_depth=source_depth,
            receiver_depth=receiver_depth,
        )
        sl = self._range_independent_slice(sl)
        key = (
            round(float(frequency), 9),
            round(float(source_depth), 6),
            self._resolution,
            len(sl.ranges),
            np.asarray(sl.depths, dtype=float).tobytes(),
            np.asarray(sl.sound_speeds[0], dtype=float).tobytes(),
            float(sl.bathymetry[0]),
            float(sl.density[0]),
            float(sl.ssr[0]),
            float(sl.attenuation[0]),
        )
        field = self._cache.get(key)
        if field is None:
            self.cache_misses += 1
            field = _Field(self._inner.run(sl, frequency, source_depth, receiver_depth))
            self._cache[key] = field
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self.cache_hits += 1
            self._cache.move_to_end(key)
        self._active = field
        return field.result

    def _range_independent_slice(self, sl: OceanSlice) -> OceanSlice:
        """Reduce a slice to the range-independent medium this mode solves.

        Sound speed: the ocean's range-independent profile when it holds
        one, otherwise the point-wise median profile over the domain.
        Seabed: flat at the domain's median depth, clipped to the deepest
        sound-speed level the PE grid requires. Sediment: the domain's most
        common (density, sound-speed ratio, attenuation) triple. Every
        median and mode is taken over the water cells of the domain: land
        cells of a real-data box (seabed depth 0) carry no water column and
        must not set the flat seabed, the profile or the sediment class.
        """
        ocean = self._ocean
        n = len(sl.ranges)
        nz = int(sl.depths.size)

        bathy = getattr(ocean, "_bathy_2d", None)
        water = None
        if bathy is not None:
            b = np.asarray(bathy, dtype=float)
            water = b > 0.0
            if not water.any():
                water = None

        profile = getattr(ocean, "_range_independent_profile", None)
        if profile is None or np.asarray(profile).size != nz:
            field = getattr(ocean, "sound_speeds", None)
            if field is not None and np.ndim(field) == 3 and np.shape(field)[2] == nz:
                f = np.asarray(field, dtype=float)
                if water is not None and water.shape == f.shape[:2]:
                    profile = np.median(f[water], axis=0)
                else:
                    profile = np.median(f, axis=(0, 1))
            else:
                profile = sl.sound_speeds[0]
        sl.sound_speeds = np.broadcast_to(
            np.asarray(profile, dtype=float), (n, nz)
        ).copy()

        if bathy is not None:
            b = np.asarray(bathy, dtype=float)
            depth = float(np.median(b[water] if water is not None else b))
        else:
            depth = float(np.median(sl.bathymetry))
        sl.bathymetry = np.full(n, min(depth, float(sl.depths[-1])))

        grids = [getattr(ocean, name, None) for name in ("_density", "_ssr", "_attenuation")]
        if all(g is not None for g in grids):
            cols = [np.asarray(g, dtype=float) for g in grids]
            if water is not None and all(c.shape == water.shape for c in cols):
                cols = [c[water] for c in cols]
            triples = np.column_stack([c.ravel() for c in cols])
            uniq, counts = np.unique(triples, axis=0, return_counts=True)
            dens, ssr, attn = (float(v) for v in uniq[int(np.argmax(counts))])
        else:
            dens, ssr, attn = float(sl.density[0]), float(sl.ssr[0]), float(sl.attenuation[0])
        sl.density = np.full(n, dens)
        sl.ssr = np.full(n, ssr)
        sl.attenuation = np.full(n, attn)
        return sl

    # ── queries ───────────────────────────────────────────────────────

    def _require_field(self) -> _Field:
        if self._active is None:
            raise RuntimeError(
                "CachedPropagation.precompute() must be called before queries."
            )
        return self._active

    def run(
        self,
        ocean_slice: OceanSlice,
        frequency: float,
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        """Interpolate PL from the cached field.

        This ignores the actual slice content and simply looks up the
        pre-computed PL at the receiver position based on range and depth.
        """
        return self.run_at(
            float(ocean_slice.total_range), receiver_depth, frequency, source_depth
        )

    def run_at(
        self,
        range_m: float,
        receiver_depth: float,
        frequency: float,
        source_depth: float,
    ) -> PLResult:
        """Look up PL from the cached field at a (range, depth) point.

        This is the fast path — no :class:`OceanSlice` needed.
        """
        t0 = _time.perf_counter()
        field = self._require_field()
        pl_rx = field.lookup(float(range_m), float(receiver_depth))

        pr = field.result
        return PLResult(
            pl_grid=pr.pl_grid,
            pl_at_receiver=pl_rx,
            ranges=pr.ranges,
            depths=pr.depths,
            frequency=frequency,
            source_depth=source_depth,
            receiver_depth=receiver_depth,
            runtime_s=_time.perf_counter() - t0,
            model_name="cached",
            reference_speed=pr.reference_speed,
        )

    @property
    def is_ready(self) -> bool:
        """Whether a field is active for the current episode."""
        return self._active is not None
