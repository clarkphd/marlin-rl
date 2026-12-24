# Getting the data

Four sources have to come from their owners. This page takes each one from nothing to a
working file. Do only the sections you need; `python papers/reproduce.py list <paper>` says
what each figure still lacks.

| Section | Source | Needed for | Cost |
|---|---|---|---|
| 1 | Copernicus Marine: temperature and salinity | real oceans, the configuration file of the MARLIN paper, sections 4 and 5 | free account |
| 2 | US Navy seabed classes (BST v2.0) | the shelf and shallow sites, the world map of sediments | free |
| 3 | GEBCO seabed depth | real oceans | free, 7.5 GB |
| 4 | The 1994 to 2021 sound speed store | redrawing the map of thesis Chapter 5 | free, but slow, and up to 175 GB of disk |

All commands run in a terminal, from the folder `marlin-rl`. Run this once first; it takes a
few minutes and makes the Python environment that the commands below use:

```bash
python papers/reproduce.py setup environment
```

## 1. Copernicus Marine

1. Make a free account at <https://data.marine.copernicus.eu/register> and confirm it with the
   e-mail that they send.
2. Sign in on this computer. The command asks for your username and password (nothing appears
   while you type the password) and keeps them in your home folder, in `.copernicusmarine`:

   ```bash
   python papers/reproduce.py login
   ```

3. Test it. This fetches one day for the equatorial Atlantic:

   ```bash
   python papers/reproduce.py store access
   ```

   It should end with `the account works`.

On a machine where nobody can type, such as a cluster, set `COPERNICUSMARINE_SERVICE_USERNAME`
and `COPERNICUSMARINE_SERVICE_PASSWORD` instead of step 2. The
[Copernicus Marine Toolbox guide](https://toolbox-docs.marine.copernicus.eu/en/stable/usage/login-usage.html)
has the details.

If you publish results made with these data, credit them: "Generated using E.U. Copernicus
Marine Service Information", with the DOI of the product.

## 2. Seabed classes of the US Navy

MARLIN reads the seabed from the Bottom Sediment Type database, version 2.0, of the US Naval
Oceanographic Office. We do not redistribute it.

1. Download it from Boston University, which received it through a freedom of information
   request: open <https://esme.bu.edu/download/index.shtml> and take *Sediment: BST v2.0*
   (`BST.zip`, 48 MB). The same database is in <https://esme.bu.edu/download/BST_2.0.msi>. Its
   own [description](https://studylib.net/doc/5910644/-u--bottom-sediment-type-database) names
   the Naval Oceanographic Office as the place to ask if those links stop working.
2. Make the map from the file you downloaded:

   ```bash
   python papers/reproduce.py sediment ~/Downloads/BST.zip
   ```

This writes the map that the papers used into `papers/data/sediment/`, where every command
below finds it. In your own scripts, name the folder before starting Python:

```bash
export MARLIN_SEDIMENT_DIR="$PWD/papers/data/sediment"
```

Without the map the simulator takes every seabed as deep-ocean clay and logs a warning.

## 3. GEBCO seabed depth

1. Open <https://download.gebco.net> or the page of the
   [GEBCO_2024 Grid](https://www.gebco.net/data-products-gridded-bathymetry-data/gebco2024-grid)
   and download the **global** grid, version **2024**, **sub-ice topography**, as **netCDF**.
2. Unzip it and put the file here, with this name:

   ```
   papers/data/gebco/GEBCO_2024_sub_ice_topo.nc
   ```

   To keep it elsewhere, set `MARLIN_GEBCO` to the file.
3. Cut out the part about the ATL3 site, which the configuration file of the paper reads:

   ```bash
   python papers/reproduce.py step environment fetch-gebco-atl3
   ```

With sections 1 to 3 done, the configuration file printed in the MARLIN paper runs as it is:

```bash
python papers/reproduce.py try
```

It fetches the water of 15 June 2025, builds the environment and runs one episode with random
actions. Copy `papers/environment/examples/configs/atl3_search_task.json`, change the region,
the date or the source, and give the name of your copy to `try`.

## 4. The sound speed store, 1994 to 2021

The daily sound speed of the equatorial Atlantic behind thesis Chapter 5, calculated from the
GLORYS12V1 reanalysis. It needs section 1.

```bash
python papers/reproduce.py store fetch     # temperature and salinity, one file a year, at most 115 GB
python papers/reproduce.py store build     # the store; the one behind the thesis takes 58 GB
python papers/reproduce.py store check     # random points against a second calculation and TEOS-10
```

Each can be stopped and started again. To try it on a small piece first:

```bash
python papers/reproduce.py store fetch --days 2000-01-01 2000-01-31 --box -1 1 -11 -9 --raw small/raw
python papers/reproduce.py store build --days 2000-01-01 2000-01-31 --raw small/raw --store small/store.zarr
python papers/reproduce.py store check --raw small/raw --store small/store.zarr
```

`--days` and `--box` (south, north, west, east) also make a store for another place. To keep the
files on another disk, set `MARLIN_PAPERS_DATA` to a folder there before every command.
[`ocean_store/ocean_store.py`](ocean_store/ocean_store.py) says how each value is calculated.
