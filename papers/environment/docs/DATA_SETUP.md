# Data Setup Guide — CMEMS & GEBCO

This guide explains how to obtain the external ocean data required for
**real-ocean** and **SSP-mismatch** experiments in MARLIN3.

---

## 1. CMEMS (Copernicus Marine Service) — Temperature & Salinity

MARLIN3 uses CMEMS to download gridded temperature and salinity fields,
which are converted to sound-speed profiles (SSP) via the Mackenzie equation.

### 1.1 Create a Copernicus Marine account

1. Go to <https://data.marine.copernicus.eu/register>
2. Register for a free account
3. Verify your email

### 1.2 Configure credentials locally

The `copernicusmarine` Python library reads credentials from
`~/.copernicusmarine/.copernicusmarine-credentials` or from environment
variables.

**Option A — Interactive login (recommended first time):**

```bash
pip install copernicusmarine
copernicusmarine login
```

This stores credentials in `~/.copernicusmarine/`.

**Option B — Environment variables:**

```bash
export COPERNICUSMARINE_SERVICE_USERNAME="your_username"
export COPERNICUSMARINE_SERVICE_PASSWORD="your_password"
```

### 1.3 Test the download

```bash
# From the MARLIN3 project root:
marlin download --region atlantic -o cmems_test_data
```

This downloads a small Atlantic patch (30°–50°N, 60°–10°W).  If
successful, you'll see:

```
Downloaded 1 time steps, 50 depths, 240×600 grid
Saved SSP cache (N profiles)
```

### 1.4 CMEMS dataset IDs used

| Variable     | Dataset ID                                          |
| ------------ | --------------------------------------------------- |
| Temperature  | `cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m`     |
| Salinity     | `cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m`         |

Both from the **Global Ocean Physics Analysis & Forecast** product.

These daily means are what `marlin download` fetches. An environment with a real
ocean (`src/marlin/ocean/real.py`) fetches its own field instead, from the 6-hourly
instantaneous datasets, and uses the one at 00:00 UTC on the configured date:

| Variable     | Dataset ID                                          |
| ------------ | --------------------------------------------------- |
| Temperature  | `cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i`    |
| Salinity     | `cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i`        |

### 1.5 Custom regions

You can also specify an exact bounding box:

```bash
marlin download \
    --lat-min 30.0 --lat-max 50.0 \
    --lon-min -60.0 --lon-max -10.0 \
    -o data/my_region
```

Or programmatically:

```python
from marlin.data.cmems import download_cmems_ssp

data = download_cmems_ssp(
    lat_min=30.82, lat_max=31.18,
    lon_min=-44.21, lon_max=-43.79,
    depth_max=4500.0,
    output_dir="data/atlantic_patch",
)
print(f"Shape: {data.sound_speed.shape}")
```

---

## 2. GEBCO Bathymetry

For real-ocean experiments, MARLIN3 uses the **GEBCO 2024** global
bathymetry grid.  This is a ~7 GB NetCDF file and must be downloaded
manually.

### 2.1 Download

1. Go to <https://www.gebco.net/data_and_products/gridded_bathymetry_data/>
2. Click **"GEBCO_2024 Grid"** → **"Download"**
3. Choose the **sub-ice topo** version (recommended):
   `GEBCO_2024_sub_ice_topo.nc` (~7.3 GB)
4. Save to a known location, e.g.:
   ```
   ~/data/GEBCO_2024_sub_ice_topo.nc
   ```

### 2.2 Configure in MARLIN3

Point your config at the file:

```json
{
    "ocean": {
        "type": "real",
        "gebco_path": "/Users/you/data/GEBCO_2024_sub_ice_topo.nc",
        "region": {
            "lat_min": 30.82,
            "lat_max": 31.18,
            "lon_min": -44.21,
            "lon_max": -43.79
        }
    }
}
```

### 2.3 Alternative: extract a sub-region

To avoid loading the entire 7 GB file every time, you can extract a
subset once:

```bash
# Using CDO (Climate Data Operators):
cdo sellonlatbox,-60,-10,30,50 GEBCO_2024_sub_ice_topo.nc gebco_atlantic.nc

# Or using nco:
ncks -d lat,30.0,50.0 -d lon,-60.0,-10.0 GEBCO_2024_sub_ice_topo.nc gebco_atlantic.nc
```

---

## 3. Pre-built SSP caches

For experiments that don't need live downloads, you can pre-build an SSP
cache `.npz` file:

```python
from marlin.data.cache import SSPCache

cache = SSPCache("data/atlantic_ssp.npz")
cache.build_from_cmems(
    lat_min=30.82, lat_max=31.18,
    lon_min=-44.21, lon_max=-43.79,
)
cache.save()
print(f"Cached {cache.n_profiles} SSP profiles")
```

Then reference it in your env config:

```json
{
    "ocean": {
        "type": "mismatch",
        "ssp_mismatch": {
            "enabled": true,
            "n_profiles": 32,
            "profile_cache": "data/atlantic_ssp.npz"
        }
    }
}
```

---

## 4. Troubleshooting

### CMEMS login fails
- Check your credentials: `copernicusmarine login --check-credentials-valid`
- Ensure `copernicusmarine>=1.0` is installed
- Some datasets may require specific service access — check your
  Copernicus Marine dashboard

### GEBCO file not found
- Verify the path in `ocean.gebco_path` is absolute
- The file must be NetCDF format (`.nc`)

### Memory issues with large grids
- Use `--lat-min/--lat-max` to constrain the download region
- Pre-extract GEBCO sub-regions (see §2.3)
- Use SSP caches (§3) to avoid repeated downloads

### PyRAM not installed
- `pip install pyram`
- If PyRAM is unavailable, MARLIN3 automatically falls back to
  spherical spreading with a warning

---

## 5. Quick validation

After setting up CMEMS, run these checks:

```bash
# 1. Check CMEMS credentials
copernicusmarine login --check-credentials-valid

# 2. Test a small download
marlin download --region atlantic -o /tmp/cmems_test

# 3. Run propagation tests
cd /path/to/MARLIN3
pytest tests/test_propagation_accuracy.py -v

# 4. Generate figures from default config
marlin figures experiments/paper_a/training/configs/env_atl3.json -o /tmp/test_figs
```
