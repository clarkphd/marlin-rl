"""Real-ocean environment — CMEMS data + GEBCO bathymetry + sediment DB.

Downloads or loads temperature and salinity from Copernicus Marine,
computes sound speed via the Mackenzie equation, loads GEBCO bathymetry,
and looks up sediment properties from the APL-UW global grid.

Slice extraction, interpolation, and query methods are inherited from
:class:`BaseOcean`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from marlin.config.enums import SedimentType
from marlin.ocean.base import BaseOcean
from marlin.ocean.sediment import DEFAULT_SEDIMENT, SedimentDB
from marlin.ocean.sound_speed import mackenzie_ssp_from_potential

if TYPE_CHECKING:
    from marlin.config.schema import OceanConfig

logger = logging.getLogger(__name__)

# UTM applies a 10,000 km "false northing" to southern-hemisphere points,
# making raw northings discontinuous at the equator: a region spanning it
# (e.g. the ATL3 patch at ±0.2°) gets n_max − n_min ≈ −9,956 km and an
# empty y grid. The helpers below work in a *signed* northing frame
# (negative south of the equator, identical to raw north of it), which is
# continuous everywhere; conversions back to lat/lon restore the correct
# hemisphere from the sign. Northern-hemisphere regions are bit-for-bit
# unchanged.
_FALSE_NORTHING = 10_000_000.0


def signed_from_latlon(
    lat: float, lon: float, force_zone_number: int | None = None
) -> tuple[float, float, int, str]:
    """``utm.from_latlon`` with a hemisphere-continuous (signed) northing."""
    import utm

    e, n, zone_num, zone_letter = utm.from_latlon(
        lat, lon, force_zone_number=force_zone_number
    )
    if lat < 0:
        n -= _FALSE_NORTHING
    return e, n, zone_num, zone_letter


def signed_to_latlon(
    easting: float, northing_signed: float, zone_number: int
) -> tuple[float, float]:
    """Inverse of :func:`signed_from_latlon`."""
    import utm

    if northing_signed < 0:
        return utm.to_latlon(
            easting, northing_signed + _FALSE_NORTHING, zone_number, northern=False
        )
    return utm.to_latlon(easting, northing_signed, zone_number, northern=True)


class RealOcean(BaseOcean):
    """Ocean model backed by CMEMS hydrography, GEBCO bathymetry, and sediment DB.

    Only ``__init__`` differs from :class:`IdealisedOcean`: it populates the
    data arrays from real-world sources instead of analytic functions.  All
    slice extraction and query methods are inherited from :class:`BaseOcean`.
    """

    def __init__(self, config: OceanConfig) -> None:
        super().__init__(config)

        reg = config.region
        res = config.resolution

        # 1. Convert lat/lon to UTM for metric coordinates
        try:
            import utm
        except ImportError as e:
            raise ImportError("utm is required for real-ocean mode: pip install utm") from e

        e_min, n_min, zone_num, zone_letter = signed_from_latlon(
            reg.lat_min, reg.lon_min
        )
        e_max, n_max, _, _ = signed_from_latlon(
            reg.lat_max, reg.lon_max, force_zone_number=zone_num
        )

        self.utm_zone = (zone_num, zone_letter)
        self.easting_offset = e_min
        self.northing_offset = n_min

        x_size = e_max - e_min
        y_size = n_max - n_min

        self.x_vals = np.arange(0, x_size + 1, res.horizontal_m, dtype=np.float64)
        self.y_vals = np.arange(0, y_size + 1, res.horizontal_m, dtype=np.float64)

        # 2. Fetch hydrographic data → sound speed
        self._load_hydrography(config)

        # 3. Load bathymetry
        self._load_bathymetry(config)

        # 4. Load sediment
        self._load_sediment(config)

        # 5. Build interpolators (inherited from BaseOcean)
        self._build_interpolators()

        logger.info(
            "RealOcean ready: domain %.1fkm × %.1fkm, %d depth levels",
            x_size / 1000,
            y_size / 1000,
            len(self.z_vals),
        )

    # ── data loading (private) ────────────────────────────────────────

    @staticmethod
    def _cmems_cache_path(config: OceanConfig) -> Path:
        """Local cache file for one CMEMS subset (region + date)."""
        import hashlib

        reg, t = config.region, config.time
        key = (
            f"{reg.lat_min:.4f}_{reg.lat_max:.4f}_{reg.lon_min:.4f}_{reg.lon_max:.4f}_"
            f"{t.year:04d}-{t.month:02d}-{t.day:02d}"
        )
        root = Path(os.environ.get("MARLIN_CACHE_DIR", Path.home() / ".cache" / "marlin"))
        return root / "cmems_subsets" / (hashlib.sha1(key.encode()).hexdigest()[:12] + ".npz")

    def _fetch_cmems_ts(self, config: OceanConfig) -> tuple:
        """Temperature, salinity and axes for the configured subset.

        Served from the local cache when present (``~/.cache/marlin/cmems_subsets``,
        or ``$MARLIN_CACHE_DIR``), otherwise downloaded once and cached, so every
        later environment build works without the Copernicus service.
        """
        cache = self._cmems_cache_path(config)
        if cache.exists():
            d = np.load(cache)
            logger.info("CMEMS subset served from cache %s", cache)
            return d["temp"], d["sal"], d["depth"], d["lat"], d["lon"]
        temp, sal, depth, lat, lon = self._download_cmems_ts(config)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, temp=temp, sal=sal, depth=depth, lat=lat, lon=lon)
        logger.info("CMEMS subset cached at %s", cache)
        return temp, sal, depth, lat, lon

    @staticmethod
    def _require_opened(dataset: object) -> None:
        """``open_dataset`` returns nothing, and no error, when it has no account to use."""
        if dataset is None:
            raise RuntimeError(
                "Copernicus Marine sent no data because this computer is not signed in. Make a "
                "free account at https://data.marine.copernicus.eu/register, then run "
                "`python papers/reproduce.py login` (or `copernicusmarine login`) once."
            )

    def _download_cmems_ts(self, config: OceanConfig) -> tuple:
        reg = config.region

        try:
            import copernicusmarine as cm
        except ImportError as e:
            raise ImportError(
                "copernicusmarine and xarray are required for real-ocean mode"
            ) from e

        logger.info("Fetching temperature from CMEMS...")
        ds_temp = cm.open_dataset(
            dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i",
            variables=["thetao"],
            minimum_latitude=reg.lat_min,
            maximum_latitude=reg.lat_max,
            minimum_longitude=reg.lon_min,
            maximum_longitude=reg.lon_max,
            start_datetime=f"{config.time.year}-{config.time.month:02d}-{config.time.day:02d}",
            end_datetime=f"{config.time.year}-{config.time.month:02d}-{config.time.day:02d}",
        )
        self._require_opened(ds_temp)
        temp = ds_temp["thetao"].isel(time=0).values
        depth_levels = ds_temp["depth"].values
        lat_data = ds_temp["latitude"].values
        lon_data = ds_temp["longitude"].values
        ds_temp.close()

        logger.info("Fetching salinity from CMEMS...")
        ds_sal = cm.open_dataset(
            dataset_id="cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i",
            variables=["so"],
            minimum_latitude=reg.lat_min,
            maximum_latitude=reg.lat_max,
            minimum_longitude=reg.lon_min,
            maximum_longitude=reg.lon_max,
            start_datetime=f"{config.time.year}-{config.time.month:02d}-{config.time.day:02d}",
            end_datetime=f"{config.time.year}-{config.time.month:02d}-{config.time.day:02d}",
        )
        self._require_opened(ds_sal)
        sal = ds_sal["so"].isel(time=0).values
        ds_sal.close()
        return temp, sal, depth_levels, lat_data, lon_data

    def _load_hydrography(self, config: OceanConfig) -> None:
        """Load T, S for the subset (cache or CMEMS) and compute sound speed via Mackenzie."""
        temp, sal, depth_levels, lat_data, lon_data = self._fetch_cmems_ts(config)
        temp, sal = np.array(temp, dtype=float), np.array(sal, dtype=float)

        # Forward-fill NaN along depth axis
        for arr in (temp, sal):
            for i in range(arr.shape[1]):
                for j in range(arr.shape[2]):
                    col = arr[:, i, j]
                    mask = np.isnan(col)
                    if mask.any() and not mask.all():
                        col[mask] = np.interp(
                            np.flatnonzero(mask),
                            np.flatnonzero(~mask),
                            col[~mask],
                        )
                        arr[:, i, j] = col

        # Compute sound speed (canonical Mackenzie from ocean/sound_speed.py).
        # CMEMS thetao is POTENTIAL temperature and Mackenzie takes IN-SITU;
        # the wrapper converts via TEOS-10 first, matching the convention the
        # ATL3 sound-speed store is built with.
        D3d = np.broadcast_to(depth_levels[:, None, None], temp.shape)
        lat3d = np.broadcast_to(lat_data[None, :, None], temp.shape)
        ss_data = mackenzie_ssp_from_potential(temp, sal, D3d, lat3d)

        # Columns with no water data at any level are land (or outside the
        # product's mask). Give each the profile of the nearest water column
        # so that interpolation next to a coast stays finite; the seabed at
        # those points is land or shallower than any slice may cross.
        column_valid = ~np.all(np.isnan(ss_data), axis=0)
        if column_valid.any() and not column_valid.all():
            from scipy.ndimage import distance_transform_edt

            _, (ii, jj) = distance_transform_edt(~column_valid, return_indices=True)
            ss_data = ss_data[:, ii, jj]
            logger.info(
                "CMEMS subset: %d of %d columns hold no water data (land); "
                "each takes the nearest water column.",
                int((~column_valid).sum()), column_valid.size,
            )

        # Build z-axis and 3-D field on local grid

        z_max = float(depth_levels[-1])
        if getattr(config, "max_depth_m", None):
            # Cut the vertical grid at the configured depth (still at or below
            # the deepest seabed, which PyRAM checks at solve time).
            z_max = min(z_max, float(config.max_depth_m))
        self.z_vals = np.arange(
            0, z_max + 1, config.resolution.vertical_m, dtype=np.float64
        )
        Nx, Ny, Nz = len(self.x_vals), len(self.y_vals), len(self.z_vals)

        geo_interp = RegularGridInterpolator(
            (depth_levels, lat_data, lon_data),
            ss_data,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

        self.sound_speeds = np.empty((Nx, Ny, Nz), dtype=np.float64)
        for i, x in enumerate(self.x_vals):
            for j, y in enumerate(self.y_vals):
                lat, lon = signed_to_latlon(
                    x + self.easting_offset,
                    y + self.northing_offset,
                    self.utm_zone[0],
                )
                pts = np.column_stack([self.z_vals, np.full(Nz, lat), np.full(Nz, lon)])
                profile = geo_interp(pts)
                mask = np.isnan(profile)
                if mask.any() and not mask.all():
                    good = np.flatnonzero(~mask)
                    profile[mask] = np.interp(np.flatnonzero(mask), good, profile[good])
                self.sound_speeds[i, j, :] = profile

    def _load_bathymetry(self, config: OceanConfig) -> None:
        """Load GEBCO bathymetry or fall back to flat."""
        reg = config.region
        Nx, Ny = len(self.x_vals), len(self.y_vals)

        if config.gebco_path:
            from marlin.data.gebco import gebco_to_depth, load_gebco_bathymetry, sample_on_utm_grid

            # A small margin: the UTM rectangle of the box reaches slightly
            # beyond the geographic box at its corners.
            lats_sub, lons_sub, elev = load_gebco_bathymetry(
                config.gebco_path,
                reg.lat_min - 0.05,
                reg.lat_max + 0.05,
                reg.lon_min - 0.05,
                reg.lon_max + 0.05,
            )
            depth = gebco_to_depth(np.asarray(elev, dtype=float))

            # Read the seabed at the geographic position of every node of the
            # local UTM grid, as the hydrography and the sediment are read, so
            # that the three fields share one frame. Until 2026-09-16 the
            # seabed was placed with an equirectangular approximation from the
            # box corner, which displaced it by up to a few hundred metres
            # over a 44 km box and by kilometres over a 200 km box.
            self._bathy_2d = sample_on_utm_grid(
                lats_sub, lons_sub, depth, self.x_vals, self.y_vals,
                self.easting_offset, self.northing_offset, self.utm_zone[0],
            )
        else:
            # Flat seabed. With ``bathymetry.type = flat`` the configured
            # depth is used (clipped to the deepest sound-speed level, which
            # the PE grid must not exceed); otherwise the seabed sits at the
            # deepest level, as before 2026-09-05.
            z_max = float(self.z_vals[-1]) if len(self.z_vals) > 0 else 3900.0
            bathy = getattr(config, "bathymetry", None)
            if bathy is not None and getattr(bathy, "type", None) is not None \
                    and str(getattr(bathy.type, "value", bathy.type)) == "flat" \
                    and bathy.depth_m is not None:
                depth = min(float(bathy.depth_m), z_max)
                logger.info(
                    "Real ocean without GEBCO: flat seabed at the configured %.0f m "
                    "(deepest sound-speed level %.0f m).", depth, z_max,
                )
            else:
                depth = z_max
            self._bathy_2d = np.full((Nx, Ny), depth, dtype=np.float64)

    def _load_sediment(self, config: OceanConfig) -> None:
        """Build sediment grids from database or uniform config."""
        Nx, Ny = len(self.x_vals), len(self.y_vals)
        sed = config.sediment

        if sed.type == SedimentType.UNIFORM:
            self._build_sediment_uniform(sed)
            return

        # Database lookup (sample every 10th point for speed)
        self._density = np.full((Nx, Ny), DEFAULT_SEDIMENT.density)
        self._ssr = np.full((Nx, Ny), DEFAULT_SEDIMENT.ssr)
        self._attenuation = np.full((Nx, Ny), DEFAULT_SEDIMENT.attenuation)

        try:

            db = SedimentDB()
            for i, x in enumerate(self.x_vals[::10]):
                for j, y in enumerate(self.y_vals[::10]):
                    lat, lon = signed_to_latlon(
                        x + self.easting_offset,
                        y + self.northing_offset,
                        self.utm_zone[0],
                    )
                    props = db.get_properties(lat, lon)
                    i_s, i_e = i * 10, min((i + 1) * 10, Nx)
                    j_s, j_e = j * 10, min((j + 1) * 10, Ny)
                    self._density[i_s:i_e, j_s:j_e] = props.density
                    self._ssr[i_s:i_e, j_s:j_e] = props.ssr
                    self._attenuation[i_s:i_e, j_s:j_e] = props.attenuation
        except Exception as exc:
            logger.warning("Sediment DB lookup failed: %s. Using defaults.", exc)

    # ── UTM helpers ───────────────────────────────────────────────────

    def local_to_latlon(self, x: float, y: float) -> tuple[float, float]:
        """Convert local (x, y) to geographic (lat, lon)."""
        return signed_to_latlon(
            x + self.easting_offset,
            y + self.northing_offset,
            self.utm_zone[0],
        )

    def latlon_to_local(self, lat: float, lon: float) -> tuple[float, float]:
        """Convert geographic (lat, lon) to local (x, y)."""
        e, n, _, _ = signed_from_latlon(
            lat, lon, force_zone_number=self.utm_zone[0]
        )
        return e - self.easting_offset, n - self.northing_offset

    # prog-v2 (3 Nov 2026): the date-time observation. A real ocean holds the CMEMS snapshot of
    # ``ocean.time``, so that is the date of its water; MismatchOcean overrides this with the drawn truth's.
    def get_episode_datetime(self) -> np.datetime64 | None:
        """The time stamp of the ocean state in the water (``ocean.time``, UTC)."""
        t = self.config.time
        return np.datetime64(f"{t.year:04d}-{t.month:02d}-{t.day:02d}T{t.hour:02d}:00", "s")
