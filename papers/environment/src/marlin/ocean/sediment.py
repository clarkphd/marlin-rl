"""Seabed sediment database (NAVOCEANO BST2.0, 23 HFEVA classes).

Sediment properties are looked up by geographic coordinates from a
stitched ~5-arc-minute grid whose cells carry the sediment categories 1–23
of the High-Frequency Environmental Acoustics (HFEVA) model (APL-UW TR 9407,
1994; 888 no data, 999 land, and 0 along the mosaic's stitching seams) —
the categorisation used by NAVOCEANO's Bottom Sediment Type
database, whose v2.0 HFEVA-coded 5-minute product is unclassified and
publicly releasable (OAML-DBD-86, 2003). Each category maps to the
density, sound-speed ratio, and attenuation used for fluid-half-space
bottom loss.

Coverage limits of the bundled mosaic (measured from the shipped array):
extent 80S-80N, 170W-170E — the antimeridian strip, including most New
Zealand waters, is outside the bundled extent; essentially no data south
of 50S; sparse north of 70N; 50.8% of in-extent cells are the no-data
sentinel (999). Wherever data is absent — or a query falls outside the
extent — the deep-ocean-clay default is substituted and a warning is
logged once per database instance.
"""

# ruff: noqa: E501 — the sediment table keeps one handbook row per line.

from __future__ import annotations

import dataclasses
import logging
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

__all__ = [
    "SedimentProperties",
    "SedimentDB",
    "properties_for_code",
    "HFEVA_CODE_MIN",
    "HFEVA_CODE_MAX",
]


@dataclasses.dataclass(frozen=True, slots=True)
class SedimentProperties:
    """Physical properties of a single sediment layer.

    Attributes
    ----------
    density : float
        Bulk density (g/cm³).
    ssr : float
        Sound-speed ratio (sediment speed / water speed).
    attenuation : float
        Compressional attenuation (dB per wavelength).
    phi : float
        Mean grain diameter on the Wentworth φ scale.
    name : str
        Human-readable sediment name.
    """

    density: float
    ssr: float
    attenuation: float
    phi: float = 0.0
    name: str = "Unknown"


# ── Lookup table (APL-UW) ─────────────────────────────────────────────

#: The 23 HFEVA sediment types of the APL-UW handbook (TR 9407, Section IV,
#: Table 2), in the order of the HFEVA categories 1–23 of the BST2.0 product
#: (Chu et al., Proc. SPIE 10186, 2017, Table 2): category ``c`` is row
#: ``c - 1``. Categories 888 (no data) and 999 (land) and the value 0 that the
#: bundled mosaic carries along its stitching seams hold no class and take
#: :data:`DEFAULT_SEDIMENT`. Density and sound speed are ratios to sea water;
#: the compressional attenuation in dB per wavelength is 54.575 times the
#: handbook's loss parameter δ (Jensen et al., Computational Ocean Acoustics,
#: 2nd ed.), i.e. clay 0.081, sand ≈ 0.9, rock 0.75. Before 2026-09-16 the
#: table had a 24th, invented "Fine Clay" row and was indexed from 0, so every
#: category except 23 was read one row too fine and seam zeros were read as
#: rough rock.
#  Keyword args used to avoid positional-order errors.
_SEDIMENT_TABLE: list[SedimentProperties] = [
    SedimentProperties(
        phi=-9.0, density=2.5, ssr=2.5, attenuation=0.748, name="Rough Rock"
    ),  # δ = 0.0137
    SedimentProperties(
        phi=-7.0, density=2.5, ssr=2.5, attenuation=0.748, name="Rock"
    ),  # δ = 0.0137
    SedimentProperties(
        phi=-3.0, density=2.5, ssr=1.8, attenuation=0.748, name="Gravel, Cobble or Pebble"
    ),  # δ = 0.0137
    SedimentProperties(
        phi=-1.0, density=2.492, ssr=1.337, attenuation=0.931, name="Sandy Gravel"
    ),  # δ = 0.01705
    SedimentProperties(
        phi=-0.5, density=2.401, ssr=1.3067, attenuation=0.91, name="Very Coarse Sand"
    ),  # δ = 0.01667
    SedimentProperties(
        phi=0.0, density=2.314, ssr=1.2778, attenuation=0.89, name="Muddy Sandy Gravel"
    ),  # δ = 0.0163
    SedimentProperties(
        phi=0.5, density=2.231, ssr=1.2503, attenuation=0.894, name="Coarse Sand"
    ),  # δ = 0.01638
    SedimentProperties(
        phi=1.0, density=2.151, ssr=1.2241, attenuation=0.898, name="Gravelly Muddy Sand"
    ),  # δ = 0.01645
    SedimentProperties(
        phi=1.5, density=1.845, ssr=1.1782, attenuation=0.886, name="Sand or Medium Sand"
    ),  # δ = 0.01624
    SedimentProperties(
        phi=2.0, density=1.615, ssr=1.1396, attenuation=0.879, name="Muddy Gravel"
    ),  # δ = 0.0161
    SedimentProperties(
        phi=2.5, density=1.451, ssr=1.1073, attenuation=0.874, name="Silty Sand or Fine Sand"
    ),  # δ = 0.01602
    SedimentProperties(
        phi=3.0, density=1.339, ssr=1.08, attenuation=0.943, name="Muddy Sand"
    ),  # δ = 0.01728
    SedimentProperties(
        phi=3.5, density=1.268, ssr=1.0568, attenuation=1.023, name="Very Fine Sand"
    ),  # δ = 0.01875
    SedimentProperties(
        phi=4.0, density=1.224, ssr=1.0364, attenuation=1.102, name="Clayey Sand"
    ),  # δ = 0.02019
    SedimentProperties(
        phi=4.5, density=1.195, ssr=1.0179, attenuation=1.178, name="Coarse Silt"
    ),  # δ = 0.02158
    SedimentProperties(
        phi=5.0, density=1.169, ssr=0.9999, attenuation=0.688, name="Sandy Silt"
    ),  # δ = 0.01261
    SedimentProperties(
        phi=5.5, density=1.149, ssr=0.9885, attenuation=0.369, name="Medium Silt"
    ),  # δ = 0.00676
    SedimentProperties(
        phi=6.0, density=1.149, ssr=0.9873, attenuation=0.211, name="Silt"
    ),  # δ = 0.00386
    SedimentProperties(
        phi=6.5, density=1.148, ssr=0.9861, attenuation=0.167, name="Fine Silt"
    ),  # δ = 0.00306
    SedimentProperties(
        phi=7.0, density=1.147, ssr=0.9849, attenuation=0.132, name="Sandy Clay"
    ),  # δ = 0.00242
    SedimentProperties(
        phi=7.5, density=1.147, ssr=0.9837, attenuation=0.106, name="Very Fine Silt"
    ),  # δ = 0.00194
    SedimentProperties(
        phi=8.0, density=1.146, ssr=0.9824, attenuation=0.089, name="Silty Clay"
    ),  # δ = 0.00163
    SedimentProperties(
        phi=9.0, density=1.145, ssr=0.98, attenuation=0.081, name="Clay"
    ),  # δ = 0.00148
]

#: HFEVA categories that carry a class: 1 (Rough Rock) to 23 (Clay).
HFEVA_CODE_MIN, HFEVA_CODE_MAX = 1, len(_SEDIMENT_TABLE)


def properties_for_code(code: int) -> SedimentProperties | None:
    """Seabed properties of an HFEVA category, or ``None`` when it holds no class."""
    if HFEVA_CODE_MIN <= code <= HFEVA_CODE_MAX:
        return _SEDIMENT_TABLE[code - 1]
    return None


#: Default when no data is available — deep-ocean clay.
DEFAULT_SEDIMENT = SedimentProperties(
    density=1.145,
    ssr=0.98,
    attenuation=0.081,
    phi=9.0,
    name="Deep Ocean Clay (default)",
)


class SedimentDB:
    """Global sediment grid with lat/lon lookup.

    Requires a ``stitched_data.npy`` file containing a discrete category grid
    covering latitudes −80°–80° and longitudes −170°–170°.

    The class is implemented as a singleton — only one instance of the data
    is loaded.

    Parameters
    ----------
    data_path
        Directory containing ``stitched_data.npy``.  If *None*, the folder
        named by ``MARLIN_SEDIMENT_DIR``, else the package's ``data/assets``.
        Without the file a warning is logged and every location is
        deep-ocean clay.
    """

    _instance: SedimentDB | None = None

    def __new__(cls, data_path: str | Path | None = None) -> SedimentDB:
        if cls._instance is None:
            inst = super().__new__(cls)
            inst._loaded = False
            cls._instance = inst
        return cls._instance

    # Default bundled data directory (populated at install time)
    _BUNDLED_DATA = Path(__file__).resolve().parents[1] / "data" / "assets"

    def __init__(self, data_path: str | Path | None = None) -> None:
        if self._loaded:  # type: ignore[has-type]
            return
        self._grid: NDArray[np.int32] | None = None
        self._lats: NDArray | None = None
        self._lons: NDArray | None = None
        self._warned_fallback = False
        folder = data_path or os.environ.get("MARLIN_SEDIMENT_DIR") or self._BUNDLED_DATA
        resolved = Path(folder).expanduser()
        self._load(resolved)
        self._loaded = True

    def _load(self, data_dir: Path) -> None:
        npy = data_dir / "stitched_data.npy"
        if not npy.exists():
            logger.warning(
                "No sediment map: %s not found. Every seabed is modelled as deep-ocean clay, "
                "which is wrong on the shelves and differs from the published results. Put "
                "stitched_data.npy in a folder and set MARLIN_SEDIMENT_DIR to it.",
                npy,
            )
            return
        raw = np.load(npy)
        # The stitched array is stored north-up (row 0 at 80N). Flip it so
        # that the row index increases with latitude, as ``_lats`` does;
        # before 21 Sep 2026 the rows were labelled south-up and every
        # lookup returned the class at the mirror latitude.
        self._grid = raw.astype(np.int32)[::-1, :]
        nlat, nlon = self._grid.shape
        self._lats = np.linspace(-80, 80, nlat)
        self._lons = np.linspace(-170, 170, nlon)

    # ── lookup ────────────────────────────────────────────────────────

    def code_at(self, lat: float, lon: float) -> int | None:
        """Raw mosaic code at a geographic position (nearest cell), or None outside the grid."""
        if self._grid is None or self._lats is None or self._lons is None:
            return None
        if not (self._lats[0] <= lat <= self._lats[-1] and self._lons[0] <= lon <= self._lons[-1]):
            return None
        return int(
            self._grid[
                int(np.argmin(np.abs(self._lats - lat))), int(np.argmin(np.abs(self._lons - lon)))
            ]
        )

    def get_properties(self, lat: float, lon: float) -> SedimentProperties:
        """Look up sediment properties at a geographic location.

        Parameters
        ----------
        lat, lon
            Geographic coordinates in degrees.

        Returns
        -------
        SedimentProperties
        """
        if self._grid is None or self._lats is None or self._lons is None:
            return DEFAULT_SEDIMENT
        out_of_extent = not (
            self._lats[0] <= lat <= self._lats[-1] and self._lons[0] <= lon <= self._lons[-1]
        )
        ilat = int(np.argmin(np.abs(self._lats - lat)))
        ilon = int(np.argmin(np.abs(self._lons - lon)))
        raw = int(self._grid[ilat, ilon])
        props = properties_for_code(raw)
        if out_of_extent or props is None:
            if not self._warned_fallback:
                self._warned_fallback = True
                reason = "outside the bundled grid extent" if out_of_extent else "a no-data cell"
                logger.warning(
                    "Sediment lookup at (%.2f, %.2f) hit %s; substituting the "
                    "deep-ocean-clay default. The bundled BST2.0 mosaic spans "
                    "80S-80N, 170W-170E with no data south of 50S — bottom "
                    "interaction here is representative, not site-specific. "
                    "(Warned once per database instance.)",
                    lat,
                    lon,
                    reason,
                )
            return DEFAULT_SEDIMENT
        return props

    def get_grid_properties(
        self,
        lat_vals: NDArray,
        lon_vals: NDArray,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return 2-D arrays of density, SSR, and attenuation.

        Parameters
        ----------
        lat_vals, lon_vals
            1-D arrays of latitude / longitude.

        Returns
        -------
        tuple
            ``(density, ssr, attenuation)`` — each shape ``(len(lat), len(lon))``.
        """
        nlat, nlon = len(lat_vals), len(lon_vals)
        rho = np.full((nlat, nlon), DEFAULT_SEDIMENT.density)
        ssr = np.full((nlat, nlon), DEFAULT_SEDIMENT.ssr)
        att = np.full((nlat, nlon), DEFAULT_SEDIMENT.attenuation)
        if self._grid is None:
            return rho, ssr, att
        for i, la in enumerate(lat_vals):
            for j, lo in enumerate(lon_vals):
                p = self.get_properties(la, lo)
                rho[i, j] = p.density
                ssr[i, j] = p.ssr
                att[i, j] = p.attenuation
        return rho, ssr, att
