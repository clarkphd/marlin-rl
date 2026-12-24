# Open data sources for MARLIN

This guide lists data that MARLIN can load as layers (`marlin.data.layers`, `marlin.data.io`). It is generated from `src/marlin/data/catalogue.json`; edit the catalogue, not this file. Every provider page was opened on 2026-12-11 unless the entry is marked *not verified*. A null in the catalogue means the field could not be confirmed on the provider's site.

Gridded products (NetCDF, Zarr, GeoTIFF, OPeNDAP, ERDDAP griddap) load as a `GridLayer` through xarray. Scattered observations (casts, sightings, station levels, AIS points) load as a `PointLayer` from CSV.

The catalogue holds 93 entries.

## What cannot ship with an MIT-licensed release

These sources are restricted or not fully open. MARLIN may offer a loader, but the data must be fetched by the user under the provider's terms.

- **TPXO10 / TPXO9 global tide models**: non-commercial only, registration by e-mail, OSU copyright.
- **OSU regional and local tidal solutions**: non-commercial only.
- **EN.4.2.2 profiles and objective analyses**: Non-Commercial Government Licence.
- **Global Fishing Watch APIs (vessel presence, fishing effort, radar detections)**: CC BY-NC 4.0, token.
- **Orcasound hydrophone archive**: CC BY-NC-SA 4.0.
- **AquaMaps predicted species ranges**: CC BY-NC 3.0.
- **INTERMAGNET magnetic observatory data**: CC BY-NC 4.0 by default.
- **Watkins Marine Mammal Sound Database**: personal or academic use only, no reposting.
- **US Navy Bottom Sediment Type (BST) and HFEVA databases**: no public download; released by the US Navy on request.
- **dbSEABED**: gridded data on request only.
- **Movebank animal tracking data**: per study; most need the owner's permission.
- **Ocean Biodiversity Information System (OBIS)**: full export is CC BY-NC; filter to CC0 and CC BY data sets.
- **Global Biodiversity Information Facility (GBIF)**: mixed; some data sets CC BY-NC.

Open, but with duties: Copernicus Marine products need a free account and a fixed credit line; CC BY sources need attribution; OpenStreetMap (ODbL) and GSHHG (LGPL) are share-alike or copyleft, so download them at run time instead of bundling them. Several NOAA and Scripps pages state no licence at all; these are recorded as null.

## Bathymetry

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [GEBCO_2026 Grid](https://www.gebco.net/data-products/gridded-bathymetry-data) | elevation, type identifier (source of each cell) | global; 15 arc-second | [http_download](https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2026/), [opendap](https://data.ceda.ac.uk/bodc/gebco/global/gebco_2026), [wms_wcs](https://wms.gebco.net/mapserv?request=GetCapabilities&service=WMS) | Public domain (GEBCO terms of use and disclaimer apply) | no |
| [SRTM15+ global bathymetry and topography](https://topex.ucsd.edu/WWW_html/srtm15_plus.html) | elevation, source identifier | global; 15 arc-second | [http_download](https://topex.ucsd.edu/pub/srtm15_plus/) | not stated | no |
| [ETOPO 2022 Global Relief Model](https://www.ncei.noaa.gov/products/etopo-global-relief-model) | bedrock elevation, ice surface elevation, geoid height, source identifier | global; 15, 30 and 60 arc-second | [http_download](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/), [opendap](https://www.ngdc.noaa.gov/thredds/catalog/global/ETOPO2022/catalog.html) | not stated | no |
| [EMODnet Digital Bathymetry (DTM 2024)](https://emodnet.ec.europa.eu/en/bathymetry) | depth (LAT and MSL references), source reference | European seas (36W,15N to 43E,90N) and Caribbean; 1/16 arc-minute (about 115 m) | [wms_wcs](https://ows.emodnet-bathymetry.eu/wms?service=WMS&request=GetCapabilities), [http_download](https://emodnet.ec.europa.eu/geonetwork/srv/eng/catalog.search#/search) | CC BY 4.0 for EMODnet-created products unless the record says otherwise | no |
| [NCEI multibeam bathymetry and IHO Data Centre for Digital Bathymetry](https://www.ncei.noaa.gov/products/seafloor-mapping) | multibeam soundings, single-beam tracklines, survey grids | global, ship tracks only; survey dependent (tens of metres) | [http_download](https://www.ncei.noaa.gov/maps/bathymetry/), [s3](https://registry.opendata.aws/noaa-dcdb-bathymetry-pds/) | No licence named; NOAA states the data are free to the public with no restrictions | no |
| [Continuously Updated Digital Elevation Model (CUDEM) and coastal DEMs](https://www.ncei.noaa.gov/products/coastal-elevation-models) | bathymetry and topography | US coasts, Hawaii and US territories; 1/9 and 1/3 arc-second | [opendap](https://www.ngdc.noaa.gov/thredds/demCatalog.html), [http_download](https://www.ncei.noaa.gov/maps/bathymetry/) | not stated | no |
| [Global Multi-Resolution Topography (GMRT) Synthesis](https://www.gmrt.org/) | elevation | global, high resolution along ship tracks; resolution not confirmed | [api](https://www.gmrt.org/services/index.php), [http_download](https://www.gmrt.org/GMRTMapTool) | CC BY 4.0 | no |
| [International Bathymetric Chart of the Arctic Ocean (IBCAO) V5.2](https://www.gebco.net/data-products/gridded-bathymetry-data/arctic-ocean) | depth | Arctic Ocean; 100 m, 200 m and 400 m (polar stereographic, EPSG:3996) | [http_download](https://dap.ceda.ac.uk/bodc/gebco/ibcao/ibcao_v5.2/) | not stated | no |

Notes:

- **GEBCO_2026 Grid**: Default global seabed depth for propagation and navigation. Most deep-ocean cells are predicted from satellite gravity, not measured; check the type identifier grid.
- **SRTM15+ global bathymetry and topography**: Basis of the GEBCO grid; useful as an independent copy. The page states no licence, so the licence is null; grid file formats in the download directory were not confirmed.
- **ETOPO 2022 Global Relief Model**: Global depth with a matching geoid grid. No licence is stated on the product page (US Government work). NCEI is moving to the cloud and some links fail at times.
- **EMODnet Digital Bathymetry (DTM 2024)**: Best open shelf bathymetry for European waters, about four times finer than GEBCO. Underlying survey data sets can carry their own restrictions.
- **NCEI multibeam bathymetry and IHO Data Centre for Digital Bathymetry**: Measured depth where a ship has surveyed; use it to build high-resolution local grids. Coverage is sparse and files need processing; the page gives no citation format. The AWS registry entry exists but its contents were not inspected.
- **Continuously Updated Digital Elevation Model (CUDEM) and coastal DEMs**: Very fine coastal depth for harbour and littoral scenarios in US waters. No licence is stated on the page; some NCEI portals were unavailable during the cloud migration.
- **Global Multi-Resolution Topography (GMRT) Synthesis**: Grid server that returns a cut-out at the best available resolution for a box. Resolution varies inside one request; grid spacing and output formats were not on the page read.
- **International Bathymetric Chart of the Arctic Ocean (IBCAO) V5.2**: Arctic depth for under-ice scenarios. The page names no licence, only a not-for-navigation disclaimer; the cited paper is for V5.0.

**How it enters MARLIN.** Depth grids become the seabed surface of the world. They set the water depth for every propagation model (bottom reflection, cut-off of shallow modes, shadowing by ridges), the terrain a vehicle must avoid, and the depth limit for sensors. Load a regional cut-out as a `GridLayer` in x and y; use multibeam or coastal DEMs where the global grids are only predicted from gravity.

## Sound speed and hydrography

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [Global Ocean Physics Reanalysis (GLORYS12V1)](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) | potential temperature, salinity, eastward and northward velocity, sea surface height, mixed layer depth, sea ice concentration and thickness | global; 1/12 degree, 50 levels; daily and monthly | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [HYCOM GOFS 3.1 global analysis and reanalysis](https://www.hycom.org/dataserver) | temperature, salinity, eastward and northward velocity, surface elevation, sea ice | global (80S to 90N); 0.08 degree longitude by 0.04 degree latitude, 41 layers; 3-hourly | [opendap](https://tds.hycom.org/thredds/catalog.html), [http_download](https://data.hycom.org/datasets/) | No licence named; marked DoD Distribution A, approved for public release, provided as is | no |
| [World Ocean Atlas 2023](https://www.ncei.noaa.gov/products/world-ocean-atlas) | temperature, salinity, dissolved oxygen, nutrients | global; 1 degree and 1/4 degree; monthly, seasonal and annual climatology | [http_download](https://www.ncei.noaa.gov/access/world-ocean-atlas-2023/) | No licence named; NOAA states WOD and WOA are available for public use without restriction | no |
| [EN.4.2.2 profiles and objective analyses](https://www.metoffice.gov.uk/hadobs/en4/) | temperature profiles, salinity profiles, monthly gridded analyses with uncertainty | global; monthly files (grid spacing not stated on the page) | [http_download](https://www.metoffice.gov.uk/hadobs/en4/download-en4-2-2.html) | Non-Commercial Government Licence (Crown copyright) - NOT open for commercial use | no |
| [ECCO Version 4 Release 4 ocean state estimate](https://ecco-group.org/products-ECCO-V4r4.htm) | temperature, salinity, velocity, sea surface height, sea ice, surface fluxes | global; 1 degree (LLC90 grid); monthly, daily, hourly | [http_download](https://ecco-group.org/products-ECCO-V4r4.htm), [python_client](https://pypi.org/project/earthaccess/); pip `ecco_v4_py` | not stated | yes |

Notes:

- **Global Ocean Physics Reanalysis (GLORYS12V1)**: Main source of temperature and salinity fields for sound speed, with 30 years of days to sample from. Free account needed; credit line is mandatory when redistributing.
- **HYCOM GOFS 3.1 global analysis and reanalysis**: Independent 1/12 degree model for sound speed and currents, with no login. The GOFS 3.1 analysis ended on 4 September 2024; use ESPC-D-V02 for later dates.
- **World Ocean Atlas 2023**: Standard climatological sound speed profiles; small files and no account. It is a smoothed mean, so it has no eddies or fronts.
- **EN.4.2.2 profiles and objective analyses**: Long quality-controlled profile record for sound speed statistics. Non-commercial only, so it must not be bundled with an MIT-licensed release.
- **ECCO Version 4 Release 4 ocean state estimate**: Dynamically consistent ocean state, useful for long coarse simulations. Too coarse for mesoscale sound speed structure; needs a NASA Earthdata login. No licence is stated on the page and podaac.jpl.nasa.gov did not answer today.

**How it enters MARLIN.** Temperature and salinity on depth levels are converted to sound speed (for example with the TEOS-10 or Mackenzie equations) and loaded as a `GridLayer` in x, y, depth and time. They drive refraction, ducts, convergence zones and shadow zones, and so the detection range. Reanalyses give many realistic days; climatologies give a smooth mean; the gap between a forecast and the analysis gives a realistic estimate error.

## Currents

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [Global Ocean Physics Analysis and Forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/description) | eastward, northward and upward velocity, Stokes drift, temperature, salinity, sea surface height, mixed layer depth, sea ice | global; 1/12 degree, 50 levels; hourly, daily, monthly | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [Copernicus Marine regional physics analyses and forecasts](https://data.marine.copernicus.eu/products) | velocity (some with tides), temperature, salinity, sea surface height, mixed layer depth | NW European Shelf, Iberia-Biscay-Ireland, Mediterranean, Baltic, Arctic; NW Shelf 0.013 x 0.03 degree; IBI 0.028 degree; Mediterranean 0.042 degree; Baltic about 2 km; Arctic 6.25 km; sub-hourly to monthly | [python_client](https://pypi.org/project/copernicusmarine/), [http_download](https://data.marine.copernicus.eu/product/NWSHELF_ANALYSISFORECAST_PHY_004_013/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [ESPC-D-V02 global 1/12 degree analysis](https://www.hycom.org/dataserver) | velocity, temperature, salinity, surface elevation, sea ice | global; 1/12 degree | [opendap](https://tds.hycom.org/thredds/catalog.html), [http_download](https://data.hycom.org/datasets/) | No licence named; marked DoD Distribution A, approved for public release, provided as is | no |
| [IOOS HF radar surface currents](https://hfradar.ioos.us/) | surface current velocity | US coastal waters (about 183 radars); resolution not confirmed | none confirmed | not stated | unknown |
| [OSCAR surface currents V2.0](https://podaac.jpl.nasa.gov/dataset/OSCAR_L4_OC_FINAL_V2.0) *(not verified)* | surface current velocity | global; resolution not confirmed | none confirmed; pip `earthaccess` | not stated | unknown |

Notes:

- **Global Ocean Physics Analysis and Forecast**: Hourly surface and daily full-depth currents for drift, plus a forecast to test planning against. Tides are not in the global currents.
- **Copernicus Marine regional physics analyses and forecasts**: Finer shelf-sea fields with tidal currents (NW Shelf, IBI, Baltic), better than the global model near coasts. Each region has its own grid, depth levels and archive length.
- **ESPC-D-V02 global 1/12 degree analysis**: Current US Navy global ocean analysis, successor to GOFS 3.1, open over OPeNDAP with no login. No service guarantee; details of the product page were not read.
- **IOOS HF radar surface currents**: Measured surface currents for checking model drift near US coasts. The THREDDS link given on the page (dods.ndbc.noaa.gov) returned 404 today, so no endpoint is listed; resolution and licence are not stated on the page.
- **OSCAR surface currents V2.0**: Satellite-derived surface currents, independent of ocean models. podaac.jpl.nasa.gov did not answer today, so resolution, time span, licence and citation are unconfirmed.

**How it enters MARLIN.** Current velocity layers drive platform drift, the ground track of gliders and drifting buoys, energy use when holding station, and navigation error when dead reckoning. They also move drifting sources and sonobuoys. Use hourly surface fields with tidal currents near coasts and daily full-depth fields offshore.

## Tides

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [TPXO10 / TPXO9 global tide models](https://www.tpxo.net/global) | tidal elevation harmonics, tidal transport and current harmonics | global; 1/6 degree; atlas versions 1/30 degree | [http_download](https://www.tpxo.net/tpxo-products-and-registration); pip `pyTMD` | NOT open: OSU copyright; free for academic and non-commercial use after registration by e-mail; commercial use needs a paid licence | yes |
| [FES2022 global ocean tide](https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes.html) | ocean tide elevation amplitude and phase (34 constituents), load tide | global; 1/30 degree | [http_download](https://www.aviso.altimetry.fr/en/data/data-access/registration-form.html), [python_client](https://github.com/CNES/aviso-fes); pip `pyfes` | AVISO licence agreement; heights and loading tide available for all uses | yes |
| [FES2014 global ocean tide (heights and currents)](https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes.html) | tide elevation amplitude and phase, tidal current u and v harmonics, load tide | global; 1/16 degree | [http_download](https://www.aviso.altimetry.fr/en/data/data-access/registration-form.html); pip `pyfes` | AVISO licence agreement; heights and currents available for all purposes, including commercial use | yes |
| [OSU regional and local tidal solutions](https://www.tpxo.net/regional) | tidal elevation harmonics, tidal current harmonics | Atlantic, Pacific, Indian Oceans, Arctic, Gulf of Mexico, Arabian Sea, Amazon Shelf, Iceland, Oregon coast; 1/12 degree oceans; 1/45 to 1/60 degree regions; 1 km Oregon; 5 km Arctic | [http_download](https://www.tpxo.net/regional); pip `pyTMD` | NOT open: OSU copyright (Egbert and Erofeeva 2010); free for academic and other non-commercial uses, no registration; commercial use by licence | no |

Notes:

- **TPXO10 / TPXO9 global tide models**: Widely used tidal heights and currents. Cannot be redistributed with MARLIN; only ModEM-geophysics may distribute it commercially. Use FES for an open alternative.
- **FES2022 global ocean tide**: Open tidal heights for water depth over time. No tidal currents are distributed for FES2022 (on request only); AVISO registration needed. PyFES is GPL, so call it, do not vendor it.
- **FES2014 global ocean tide (heights and currents)**: The open source of global tidal currents for platform drift. Currents are not extrapolated to the coast; AVISO registration and authenticated FTP needed.
- **OSU regional and local tidal solutions**: Finer tidal currents for the listed regions. Non-commercial only, so users must fetch it themselves.

**How it enters MARLIN.** Tidal harmonics give water level and tidal current at any time without storing a time series. Water level changes the depth in shallow-water propagation; tidal currents dominate drift on shelves. Evaluate the harmonics on the MARLIN grid and store the result as a time-varying `GridLayer`.

## Waves and sea state

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [Global Ocean Waves Analysis and Forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_WAV_001_027/description) | significant wave height, wave periods, wave direction, wind sea and swell partitions, Stokes drift | global; 1/12 degree; hourly | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_WAV_001_027/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [Global Ocean Waves Reanalysis (WAVERYS)](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_WAV_001_032/description) | significant wave height, wave periods, wave direction, wind sea and swell partitions, Stokes drift | global; 0.2 degree; 3-hourly | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_WAV_001_032/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [GFS-Wave (WAVEWATCH III) operational forecasts](https://nomads.ncep.noaa.gov/) | significant wave height, peak period, wave direction, wind sea and swell | global and regional grids; resolution not confirmed | [http_download](https://nomads.ncep.noaa.gov/); pip `herbie-data` | No licence named; NOAA data are open to the public, attribution requested | no |

Notes:

- **Global Ocean Waves Analysis and Forecast**: Sea state for surface loss, wind-wave noise and surfacing risk. Archive is short; use the reanalysis for statistics.
- **Global Ocean Waves Reanalysis (WAVERYS)**: Long wave record on the same days as GLORYS12, so sea state and sound speed stay consistent. Coarse near coasts.
- **GFS-Wave (WAVEWATCH III) operational forecasts**: Open wave forecast with no login. NOMADS lists only grib filter and https access; polar.ncep.noaa.gov did not answer today, so grid resolution and the hindcast archive are unconfirmed.

**How it enters MARLIN.** Significant wave height, period and direction drive surface scattering loss, bubble attenuation at high frequency, wind-wave ambient noise, and the risk and cost of surfacing for communication. Stokes drift adds to the surface drift of floating platforms.

## Wind and atmosphere

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [ERA5 hourly data on single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | 10 m wind, mean sea level pressure, precipitation, air temperature, ocean wave parameters | global; 0.25 degree atmosphere, 0.5 degree waves; hourly | [api](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels), [s3](https://registry.opendata.aws/ecmwf-era5/); pip `cdsapi` | CC BY 4.0 | yes |
| [Global Forecast System (GFS)](https://registry.opendata.aws/noaa-gfs-bdp-pds/) | 10 m wind, pressure, precipitation, air temperature | global; 0.25 degree (about 28 km); 6-hourly cycles, forecasts to 16 days | [s3](https://noaa-gfs-bdp-pds.s3.amazonaws.com/index.html), [http_download](https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/); pip `herbie-data` | No licence named; NOAA data are open to the public and can be used as desired, attribution requested | no |
| [ICON global and regional weather model output](https://www.dwd.de/EN/ourservices/opendata/opendata.html) | 10 m wind, pressure, precipitation | global (ICON), Europe (ICON-EU), Germany (ICON-D2); resolution not confirmed | [http_download](https://opendata.dwd.de/weather/nwp/v1/m/icon/) | CC BY 4.0 (DWD must be credited as source) | no |
| [CCMP V3.1 ocean vector wind analysis](https://www.remss.com/measurements/ccmp/) | 10 m eastward and northward wind | global ocean, 80S to 80N; 0.25 degree; 6-hourly and monthly | [http_download](https://data.remss.com/ccmp/) | CC BY 4.0 | no |
| [ASCAT scatterometer winds](https://scatterometer.knmi.nl/home/) | 10 m wind vectors along the satellite swath | global ocean (swath); 25 km, 12.5 km coastal, 6 km demonstration | [http_download](https://osi-saf.eumetsat.int/products/wind-products) | CC BY 4.0 | unknown |

Notes:

- **ERA5 hourly data on single levels**: One consistent source of wind, rain and waves for noise models over 80 years. Needs a free Climate Data Store account; the variable list was not shown on the overview page and the AWS mirror was not inspected.
- **Global Forecast System (GFS)**: Wind forecast with no login, good for forecast-against-truth experiments. Forecasts are overwritten on NOMADS; use the S3 bucket for past cycles.
- **ICON global and regional weather model output**: Open high-resolution wind over European seas. The server path changed to /weather/nwp/v1/m/; the old /weather/nwp/icon/ path returns 404. Grid spacing was not confirmed today and no archive is kept.
- **CCMP V3.1 ocean vector wind analysis**: Satellite-based ocean winds for wind noise, independent of ERA5 forecasts. Not valid over land.
- **ASCAT scatterometer winds**: Measured winds to check model wind fields. Swath data, not a regular grid; download method and account need were not shown on the pages read.

**How it enters MARLIN.** Ten-metre wind speed drives wind-generated ambient noise (Wenz or Knudsen curves), surface roughness for scattering, and wind drift of surface platforms. Precipitation adds rain noise. Pressure and air temperature matter for surface vehicles and for airborne sensors.

## Sea ice

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [OSI SAF sea ice concentration, edge, type and drift](https://osi-saf.eumetsat.int/products/sea-ice-products) | sea ice concentration, ice edge, ice type, ice drift | Arctic and Antarctic; 10 km near real time (OSI-401-d); 25 km climate record (OSI-450-a1); 62.5 km drift (OSI-405-d); daily | [http_download](https://osi-saf.eumetsat.int/products/sea-ice-products) | CC BY 4.0 | unknown |
| [NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration, Version 6](https://nsidc.org/data/g02202/versions/6) | sea ice concentration | Arctic and Antarctic; 25 km; daily and monthly | [http_download](https://noaadata.apps.nsidc.org/NOAA/G02202_V6/) | No licence named; citation is a condition of use | unknown |
| [Sea Ice Index, Version 4](https://nsidc.org/data/g02135/versions/4) | sea ice extent, sea ice concentration images | Arctic and Antarctic; 25 km; daily and monthly | [http_download](https://noaadata.apps.nsidc.org/NOAA/G02135/) | No licence named; citation is a condition of use | unknown |
| [Global Ocean Arctic and Antarctic sea ice concentration, edge, type and drift (OSI SAF)](https://data.marine.copernicus.eu/product/SEAICE_GLO_SEAICE_L4_NRT_OBSERVATIONS_011_001/description) | sea ice area fraction, ice classification, ice displacement | Arctic and Antarctic; 10 km (concentration, edge, type); 62.5 km (drift); daily | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/SEAICE_GLO_SEAICE_L4_NRT_OBSERVATIONS_011_001/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |

Notes:

- **OSI SAF sea ice concentration, edge, type and drift**: Ice cover for under-ice propagation, ice noise and surfacing limits. THREDDS paths tried at thredds.met.no returned 404 today, so no machine endpoint is listed.
- **NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration, Version 6**: Long consistent ice concentration record. Version 5 is retired and no longer downloadable; login need is not stated.
- **Sea Ice Index, Version 4**: Quick ice edge polygons and extent series. Downgraded to a basic level of service by NSIDC.
- **Global Ocean Arctic and Antarctic sea ice concentration, edge, type and drift (OSI SAF)**: Same OSI SAF ice fields through the Copernicus client, handy if the toolbox is already in use. Only about two years are kept; model ice thickness is in the physics products.

**How it enters MARLIN.** Ice concentration, type and drift set where a vehicle can surface, add under-ice scattering loss and ice noise (cracking, ridging), and remove wind-wave noise under solid cover. Ice drift moves ice-tethered sensors.

## Seabed and sediment

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [GlobSed: total sediment thickness of the world's oceans and marginal seas, version 3](https://doi.pangaea.de/10.1594/PANGAEA.982339) | sediment thickness | global oceans; 5 arc-minute | [http_download](https://doi.pangaea.de/10.1594/PANGAEA.982339) | CC BY 4.0 | no |
| [Seafloor lithology of the ocean basins (Dutkiewicz et al. 2015)](https://www.earthbyte.org/seafloor-lithology-of-the-ocean-basins/) | dominant seafloor sediment type | global deep ocean; resolution not confirmed | [http_download](https://www.earthbyte.org/webdav/ftp/papers/Dutkiewicz_etal_seafloor_lithology/) | CC BY 3.0 Unported (grid); supplementary material CC BY-NC; input samples CC BY-SA 4.0 | no |
| [Worldwide seabed sediment map](https://services.data.shom.fr/geonetwork/srv/api/records/HOM_GEOL_SEDIM_MONDIALE.xml) | seabed sediment type polygons | global, 72S to 72N; 1:500 000 scale | [http_download](https://services.data.shom.fr/INSPIRE/telechargement/prepackageGroup/SEDIM_MONDIALE_PACK_DIFF_DL/prepackage/SEDIM_MONDIALE/file/SEDIM_MONDIALE.7z), [wms_wcs](https://services.data.shom.fr/INSPIRE/wms/v?service=WMS&request=GetCapabilities&version=1.3.0) | Licence Ouverte / Open Licence 2.0 | no |
| [EMODnet Geology seabed substrate, sedimentation rates and erosion](https://emodnet.ec.europa.eu/en/geology) | seabed substrate class (Folk), sedimentation rate, seabed erosion index | European seas; map scales 1:1 000 000 to 1:100 000 or finer | [wms_wcs](https://drive.emodnet-geology.eu/geoserver/wms?service=WMS&request=GetCapabilities), [http_download](https://emodnet.ec.europa.eu/geonetwork/srv/eng/catalog.search#/search) | CC BY 4.0 for EMODnet-created products unless the record says otherwise | no |
| [Deck41 surficial seafloor sediment descriptions](https://www.ncei.noaa.gov/products/seafloor-mapping) *(not verified)* | surficial sediment description at sample points | global (36 401 samples, per data.gov); point samples | none confirmed | not stated | unknown |
| [Index to Marine and Lacustrine Geological Samples (IMLGS)](https://www.geosamples.org/) *(not verified)* | sample locations, lithology and texture descriptions | global; point samples | none confirmed | not stated | unknown |
| [dbSEABED](https://instaar.colorado.edu/~jenkinsc/dbseabed/) *(not verified)* | grain size, sediment class, carbonate, rock and mud fractions | global, densest on continental margins; point data; grids on request | [python_client](https://pypi.org/project/bmi-dbseabed/); pip `bmi-dbseabed` | NOT openly downloadable: no general licence found; detailed gridded data are available on request from INSTAAR | unknown |
| [usSEABED](https://www.usgs.gov/programs/cmhrp/science/usseabed) *(not verified)* | grain size, sediment texture, composition | US exclusive economic zone; point samples | none confirmed | not stated | unknown |
| US Navy Bottom Sediment Type (BST) and HFEVA databases *(not verified)* | sediment type category (HFEVA: 23 classes) | global; resolution not confirmed | none confirmed | NOT openly downloadable: no public download or licence page found | unknown |

Notes:

- **GlobSed: total sediment thickness of the world's oceans and marginal seas, version 3**: Thickness of the sediment layer for geoacoustic bottom models. The NCEI page was decommissioned on 12 May 2025; PANGAEA is now the source.
- **Seafloor lithology of the ocean basins (Dutkiewicz et al. 2015)**: Open global map of sediment type to assign grain size and bottom loss. Deep ocean only and interpolated from sparse samples; licences differ between the grid and the supplement. Grid resolution is not stated on the page.
- **Worldwide seabed sediment map**: Open global sediment-type map that includes the continental shelves, the closest open substitute for the US Navy sediment databases. Not on the requested list; the download link is from the catalogue record and was not fetched.
- **EMODnet Geology seabed substrate, sedimentation rates and erosion**: Sediment classes for shallow-water bottom loss around Europe. Polygons at mixed scales; rasterise before use.
- **Deck41 surficial seafloor sediment descriptions**: Point descriptions of bottom type. Both NCEI Deck41 pages returned 404 today, so access, licence and status are unconfirmed; NCEI retired several marine geology pages in May 2025.
- **Index to Marine and Lacustrine Geological Samples (IMLGS)**: Index of cores and grabs held by sample repositories. The NCEI page now redirects to a notice on geosamples.org that returned 404 today, so current access is unconfirmed.
- **dbSEABED**: The richest compilation of seabed grain-size data. The INSTAAR page failed to load today (certificate error, then 404); terms come from search results only. The MIT-licensed CSDMS client exists on PyPI but what it can fetch was not tested.
- **usSEABED**: US part of dbSEABED published by USGS, likely public domain as a US Government work. The USGS pages refused automated access today (403), so nothing was confirmed.
- **US Navy Bottom Sediment Type (BST) and HFEVA databases**: Standard US Navy input for high-frequency bottom loss. Theses describe it as unclassified, but no public download exists; it is released by the Navy on request. Do not plan to ship it; use Shom, Dutkiewicz or EMODnet maps instead.

**How it enters MARLIN.** Sediment type and grain size map to geoacoustic properties (sound speed ratio, density, attenuation) and so to bottom loss and bottom reverberation. Sediment thickness sets how deep low-frequency sound reaches before basement. Sediment type also bounds burial and bottom clutter for active sonar and magnetic search.

## Ambient noise and shipping

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [Global Fishing Watch APIs (vessel presence, fishing effort, radar detections)](https://globalfishingwatch.org/our-apis/) | AIS vessel presence, apparent fishing effort, vessel identity, radar vessel detections | global; resolution not confirmed | [api](https://globalfishingwatch.org/our-apis/documentation); pip `gfw-api-python-client` | CC BY-NC 4.0 - NOT open for commercial use | yes |
| [EMODnet Human Activities vessel density and route density](https://emodnet.ec.europa.eu/en/human-activities) | vessel density by ship type, route density (routes per square km per month) | European seas; resolution not confirmed | [wms_wcs](https://ows.emodnet-humanactivities.eu/wms?service=WMS&request=GetCapabilities), [http_download](https://emodnet.ec.europa.eu/geonetwork/srv/eng/catalog.search#/search) | No licence named on the theme page ("Data are free and free of any restrictions"); EMODnet terms give CC BY 4.0 for EMODnet products | no |
| [MarineCadastre.gov AIS vessel traffic data](https://hub.marinecadastre.gov/pages/vesseltraffic) | AIS position reports, vessel type and size, vessel tracks, transit counts | US coastal waters, Alaska, Hawaii and territories; individual AIS messages (thinned) | [http_download](https://hub.marinecadastre.gov/pages/vesseltraffic) | not stated | no |
| [Danish historical AIS data](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) | AIS position reports, vessel static data | Danish waters (Baltic approaches, Kattegat, Skagerrak, part of the North Sea); individual AIS messages | [http_download](http://aisdata.ais.dk/) | not stated | no |
| [SanctSound: Sanctuary Soundscape Monitoring Project](https://sanctsound.ioos.us/) | broadband sound pressure level, octave and one-third octave band levels, spectrograms, species and vessel detections, sound propagation models | seven US national marine sanctuaries and one marine national monument; hourly band levels; raw audio | [http_download](https://sanctsound.portal.axds.co/) | not stated | no |
| [NCEI Passive Acoustic Data Archive](https://www.ncei.noaa.gov/products/passive-acoustic-data) | raw hydrophone audio, sound level metrics, detection logs | US waters and selected global sites (SanctSound, Noise Reference Stations, ADEON and others); recorder dependent | [http_download](https://www.ncei.noaa.gov/maps/passive-acoustic-data/) | No licence named; described as free and globally accessible | no |
| [NOAA/NPS Ocean Noise Reference Station Network](https://www.pmel.noaa.gov/acoustics/noaanps-ocean-noise-reference-station-network) | calibrated ambient sound levels, 10 Hz to 2 kHz, raw audio | 13 stations in US waters (Alaska, Pacific, Atlantic, Hawaii, American Samoa, Gulf, Virgin Islands); station time series | [http_download](https://www.ncei.noaa.gov/maps/passive-acoustic-data/) | not stated | no |
| [IQOE Acoustic Data Portal](https://scor-int.org/project/iqoe/) | links to passive acoustic data holdings | global (list of portals); resolution not confirmed | [http_download](https://scor-int.org/project/iqoe/acoustic-data-portal/) | No licence; each linked source has its own terms | unknown |
| [MANTA ocean sound processing software](https://scor-int.org/project/iqoe/) *(not verified)* | hybrid millidecade spectra from raw audio | software; resolution not confirmed | none confirmed | not stated | unknown |
| [ICES Continuous Underwater Noise portal (JOMOPANS, HELCOM, OSPAR)](https://www.ices.dk/data/data-portals/Pages/Continuous-Noise.aspx) | continuous low-frequency sound levels at monitoring stations | Greater North Sea and Baltic Sea; station time series | [api](https://underwaternoise.ices.dk/continuous) | ICES Data Policy; open access data under CC BY 4.0 | no |
| [JOMOPANS North Sea soundscape maps](https://northsearegion.eu/jomopans/) *(not verified)* | modelled monthly sound level maps (2019), measurements at 19 stations | North Sea; resolution not confirmed | none confirmed | not stated | unknown |
| [IMOS Acoustic Observatories](https://imos.org.au/facility/national-mooring-network/acoustic-observatories) | raw sea noise recordings, spectrograms | Australian waters; station recordings | [http_download](https://portal.aodn.org.au/search?uuid=e850651b-d65d-495b-8182-5dde35919616) | CC BY 4.0 (IMOS data in general; not stated on the facility page) | no |
| [Pacific Ocean Sound Recordings (MARS hydrophone)](https://docs.mbari.org/pacific-sound/) | raw hydrophone audio, machine learning models | one deep site off central California; 256 kHz original; 16 kHz and 2 kHz decimated | [s3](https://registry.opendata.aws/pacific-sound/) | CC BY 4.0 | no |
| [Ocean Networks Canada hydrophone and sensor data (Oceans 3.0)](https://www.oceannetworks.ca/data/) | raw hydrophone audio, spectral data, CTD, current and other sensor series | NE Pacific, Salish Sea, Arctic and Atlantic Canada; instrument dependent | [api](https://data.oceannetworks.ca/OpenAPI), [http_download](https://data.oceannetworks.ca/); pip `onc` | CC BY 4.0 for ONC-owned data; partner data may be CC BY-NC or restricted | yes |
| [Orcasound hydrophone archive](https://registry.opendata.aws/orcasound/) | hydrophone audio, labelled killer whale calls | Salish Sea (Washington State); audio streams | [s3](https://registry.opendata.aws/orcasound/) | CC BY-NC-SA 4.0 - NOT open for commercial use; share-alike | no |
| [Ocean Observatories Initiative hydrophones and sensors](https://oceanobservatories.org/data-access/) | broadband and low-frequency hydrophone audio, CTD, current and other sensor series | NE Pacific cabled array and US coastal and global arrays; instrument dependent | [erddap](https://oceanobservatories.org/data-access/), [api](https://oceanobservatories.org/data-access/) | not stated | unknown |

Notes:

- **Global Fishing Watch APIs (vessel presence, fishing effort, radar detections)**: Global vessel activity for shipping-noise source maps and clutter. Non-commercial only, token needed, 50 000 requests a day; grid resolution and time span were not on the pages read.
- **EMODnet Human Activities vessel density and route density**: Monthly ship density rasters by ship type, the direct input to a shipping-noise layer in European waters. Resolution and years are in the catalogue records and were not confirmed.
- **MarineCadastre.gov AIS vessel traffic data**: Free ship tracks to place moving noise sources and traffic in US waters. The hub page renders by script, so years and formats come from NOAA InPort records; no licence is stated (US Government data).
- **Danish historical AIS data**: Free, full-rate AIS for one of the busiest straits in Europe. No licence is stated on the page (a separate AIS data management policy exists); the server answered over http but not https today.
- **SanctSound: Sanctuary Soundscape Monitoring Project**: Calibrated measured noise levels to validate ambient noise models at shallow US sites. Years and licence are not stated on the project page.
- **NCEI Passive Acoustic Data Archive**: Largest open archive of calibrated ocean recordings, on Google Cloud. Very large files; start from the derived band-level products.
- **NOAA/NPS Ocean Noise Reference Station Network**: Identical calibrated recorders at 13 sites: a clean benchmark for low-frequency ambient noise. Data are served through the NCEI archive.
- **IQOE Acoustic Data Portal**: A directory of acoustic data portals (ONC, IMOS, MBARI, NOAA, OOI and others), not a data set. IQOE ended as a project on 31 December 2025.
- **MANTA ocean sound processing software**: Standard processing to make sound level products comparable between recorders. The wiki link given by IQOE (bitbucket.org/CLO-BRP/manta-wiki) returned 404 today, so licence and download are unconfirmed.
- **ICES Continuous Underwater Noise portal (JOMOPANS, HELCOM, OSPAR)**: Measured North Sea and Baltic noise levels in the format built on JOMOPANS and BIAS. Good for validating a shipping-noise model.
- **JOMOPANS North Sea soundscape maps**: Modelled ship and wind noise maps, a direct benchmark for a MARLIN noise layer. The map tool (jomopansgestool.au.dk) did not answer today and no data licence was found; measured levels are in the ICES portal.
- **IMOS Acoustic Observatories**: Southern hemisphere noise records with whales, ice and shipping. The facility stopped in December 2017; the licence comes from IMOS terms found by search, not from the facility page.
- **Pacific Ocean Sound Recordings (MARS hydrophone)**: Ten years of continuous open audio with ships, whales and weather; ideal for testing detectors and noise statistics. One site only.
- **Ocean Networks Canada hydrophone and sensor data (Oceans 3.0)**: Cabled hydrophones with co-located oceanography. Some partner data are restricted and need the owner's approval; the API token requirement is assumed, not stated on the policy page.
- **Orcasound hydrophone archive**: Shallow-water audio with heavy vessel noise and labelled orca calls. Non-commercial and share-alike, so keep it out of the package. Not on the requested list.
- **Ocean Observatories Initiative hydrophones and sensors**: Cabled hydrophones off Oregon with full water-column sensors beside them. Low-frequency hydrophone data sit at IRIS under network code OO; the licence page was not read and the M2M API needs a login.

**How it enters MARLIN.** AIS tracks and vessel density give positions and classes of ships, which become moving noise sources and false targets. Measured sound levels and raw recordings validate the modelled noise field and supply realistic backgrounds for detector training. Load density as a `GridLayer`, tracks as moving sources, and station levels as a `PointLayer`.

## Biology

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [Ocean Biodiversity Information System (OBIS)](https://obis.org/data/access/) | species occurrence records, abundance where given | global; point records | [api](https://api.obis.org), [s3](https://obis-open-data.s3.amazonaws.com/index.html); pip `pyobis` | Mixed: full export CC BY-NC; source data sets CC0, CC BY or CC BY-NC (some BY-NC-ND, BY-SA) | no |
| [Global Biodiversity Information Facility (GBIF)](https://www.gbif.org/) *(not verified)* | species occurrence records | global; point records | [api](https://api.gbif.org/v1/occurrence/search?limit=0); pip `pygbif` | Mixed per data set: CC0, CC BY or CC BY-NC | yes |
| [OBIS-SEAMAP](https://seamap.env.duke.edu/) | marine mammal, seabird, sea turtle, shark and ray sightings and tracks | global; point records and survey effort | [http_download](https://ipt.env.duke.edu/), [api](https://api.obis.org); pip `pyobis` | not stated | unknown |
| [Habitat-based marine mammal density models for the US Atlantic](https://seamap.env.duke.edu/models/Duke/EC/) | predicted density (animals per 100 square km) by species and month | US East Coast; 5 km (Albers equal area) | [http_download](https://seamap.env.duke.edu/models/Duke/EC/) | CC BY 4.0 | no |
| [EMODnet Biology](https://emodnet.ec.europa.eu/en/biology) | species occurrences, gridded abundance products | European seas; point records and product grids | [wms_wcs](https://geo.vliz.be/geoserver/Emodnetbio/wms?service=WMS&request=GetCapabilities), [http_download](https://www.eurobis.org/toolbox/en/download/occurrence/explore), [erddap](https://erddap.emodnet.eu/erddap/index.html) | CC BY 4.0 for EMODnet-created products unless the record says otherwise | no |
| [Global Ocean Colour (Copernicus-GlobColour), L4 multi-year](https://data.marine.copernicus.eu/product/OCEANCOLOUR_GLO_BGC_L4_MY_009_104/description) | chlorophyll-a, phytoplankton groups, primary production, diffuse attenuation, suspended matter | global; 4 km; daily and monthly | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/OCEANCOLOUR_GLO_BGC_L4_MY_009_104/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [Global Ocean Biogeochemistry Hindcast](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_BGC_001_029/description) | chlorophyll, phytoplankton carbon, primary production, oxygen, nutrients, pH | global; 1/4 degree, 75 levels; daily and monthly | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_BGC_001_029/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [NASA Ocean Color (OB.DAAC): MODIS, VIIRS, PACE chlorophyll](https://www.earthdata.nasa.gov/centers/ob-daac) *(not verified)* | chlorophyll-a, diffuse attenuation, remote sensing reflectance | global; resolution not confirmed | [http_download](https://oceandata.sci.gsfc.nasa.gov/); pip `earthaccess` | not stated | unknown |
| [AquaMaps predicted species ranges](https://www.aquamaps.org/) | probability of occurrence per species (over 33 500 species) | global; 0.5 degree cells | [http_download](https://www.aquamaps.org/) | CC BY-NC 3.0 Unported - NOT open for commercial use | unknown |
| [Movebank animal tracking data](https://www.movebank.org/) | animal tracks (GPS, Argos, tags) | global; individual tracks | [api](https://github.com/movebank/movebank-api-doc), [http_download](https://www.movebank.org/cms/webapp?gwt_fragment=page=search_map) | Per study: CC0, CC BY, CC BY-NC, or owner permission required | yes |
| [Watkins Marine Mammal Sound Database](https://cis.whoi.edu/science/B/whalesounds/index.cfm) *(not verified)* | marine mammal call recordings | global (historic recordings); audio clips | none confirmed | NOT open: free for personal or academic use only; commercial use and reposting prohibited | no |
| [DCLDE 2015 workshop data sets](https://www.cetus.ucsd.edu/dclde/datasetDocumentation.html) | annotated recordings of baleen whale calls (low frequency), annotated odontocete clicks (high frequency) | Southern California Bight; 1 to 1.6 kHz and 100 to 160 kHz audio | [http_download](https://www.cetus.ucsd.edu/dclde/dataset.html) | not stated | no |

Notes:

- **Ocean Biodiversity Information System (OBIS)**: Sightings of marine mammals and other animals as point layers. Filter by licence (licenses.tsv in the bucket) before redistributing; sightings reflect survey effort, not density.
- **Global Biodiversity Information Facility (GBIF)**: Broad occurrence records, including coastal species missing from OBIS. gbif.org refused automated fetches today (403); licence facts come from GBIF search snippets and the API answered. Bulk downloads need a free account.
- **OBIS-SEAMAP**: Megafauna sightings with survey effort, the base of most density models. The mapping and data explorer tools were offline for security work today; data are served through OBIS and the Duke IPT, and terms are per data set (not confirmed).
- **Habitat-based marine mammal density models for the US Atlantic**: Gridded animal density, ready to load as a layer for protected-species constraints and biological clutter. US East Coast only; other Duke regions were not checked.
- **EMODnet Biology**: European species distributions, including mammal abundance grids. Licences of the source data sets vary; the ERDDAP server answered but its biology holdings were not inspected.
- **Global Ocean Colour (Copernicus-GlobColour), L4 multi-year**: Gap-free surface chlorophyll as a proxy for biological activity and scattering layers. Surface only.
- **Global Ocean Biogeochemistry Hindcast**: Chlorophyll and oxygen with depth, and pH for low-frequency absorption. Coarse model output, not observations.
- **NASA Ocean Color (OB.DAAC): MODIS, VIIRS, PACE chlorophyll**: Original satellite chlorophyll, including hyperspectral PACE. NASA pages refused automated fetches today (403), so resolution, licence and citation are unconfirmed; downloads normally need an Earthdata login.
- **AquaMaps predicted species ranges**: Only global source with a map for nearly every marine mammal and fish species. Non-commercial; modelled ranges, not sightings; bulk data need a request to the AquaMaps team.
- **Movebank animal tracking data**: Real tracks of seals, whales and turtles to drive moving biological agents. Most studies need the owner's permission; only studies marked CC0 or CC BY are open.
- **Watkins Marine Mammal Sound Database**: Reference calls for biological sound sources and classifier tests. The WHOI site was in maintenance today; terms are from WHOI search snippets. Files may not be redistributed.
- **DCLDE 2015 workshop data sets**: Labelled calls for testing detection and classification. No data licence is stated; the high-frequency set ships only on a hard drive by request. Other DCLDE years were not verified (the 2013 set is at St Andrews with a DOI).

**How it enters MARLIN.** Chlorophyll and animal density layers drive biological noise (snapping shrimp, fish choruses, whale calls), volume scattering and clutter for active sonar, and protected-species constraints on where and when a source may transmit. Sightings load as a `PointLayer`, density models and chlorophyll as a `GridLayer`, call libraries as source waveforms.

## Magnetics

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [International Geomagnetic Reference Field, 14th generation (IGRF-14)](https://www.ncei.noaa.gov/products/international-geomagnetic-reference-field) | main field spherical harmonic coefficients, secular variation | global; resolution not confirmed | [http_download](https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt); pip `ppigrf` | Public domain (as stated for the NCEI-hosted software and information) | no |
| [World Magnetic Model 2025 (WMM2025)](https://www.ncei.noaa.gov/products/world-magnetic-model) | main field coefficients, secular variation | global; spherical harmonic degree 12 (about 3330 km) | [http_download](https://www.ncei.noaa.gov/products/world-magnetic-model) | Public domain | no |
| [World Magnetic Model High Resolution 2025 (WMMHR2025)](https://www.ncei.noaa.gov/products/world-magnetic-model-high-resolution) | core field to degree 15, crustal field degrees 16 to 133 | global; spherical harmonic degree 133 (about 300 km) | [http_download](https://www.ncei.noaa.gov/products/world-magnetic-model-high-resolution) | not stated | no |
| [Enhanced Magnetic Model (EMM2017)](https://www.ncei.noaa.gov/products/enhanced-magnetic-model) | core and crustal field coefficients | global; spherical harmonic degree 790 (about 51 km wavelength) | [http_download](https://www.ngdc.noaa.gov/geomag/EMM/EMMSurveySPH_2017.shtml) | not stated | no |
| [EMAG2v3 Earth Magnetic Anomaly Grid](https://www.ncei.noaa.gov/products/earth-magnetic-model-anomaly-grid-2) | total-field magnetic anomaly | global (gaps where no data); 2 arc-minute; sea level and 4 km upward-continued versions | [http_download](https://www.ngdc.noaa.gov/geomag/data/EMAG2/EMAG2_V3_SeaLevel_DataTiff.tif) | not stated | no |
| [World Digital Magnetic Anomaly Map (WDMAM) v2.1 / v2.2](https://wdmam.org/) | total-field magnetic anomaly | global; 3 arc-minute (5 km); 5 km altitude over land, sea level over oceans | [http_download](https://wdmam.org/download.php); pip `pygmt` | not stated | no |
| [NCEI marine trackline geophysical data](https://www.ncei.noaa.gov/products/marine-trackline-geophysical-data) | total-field magnetics along ship tracks, gravity, single-beam bathymetry | global, ship tracks; along-track samples | [http_download](https://www.ncei.noaa.gov/maps/trackline-geophysics/) | not stated | no |
| [INTERMAGNET magnetic observatory data](https://intermagnet.org/) | one-minute and one-second vector field at observatories | global, land observatories; resolution not confirmed | [api](https://imag-data.bgs.ac.uk/GIN_V1/GINServices?Request=GetCapabilities), [http_download](https://imag-data.bgs.ac.uk/GIN_V1/GINForms2) | CC BY-NC 4.0 by default - NOT open for commercial use; some institutes set other terms | no |
| [Swarm satellite magnetic field data](https://earth.esa.int/eogateway/missions/swarm/data) | vector and scalar field along orbits, Level 2 field models | global (low Earth orbit); resolution not confirmed | [api](https://vires.services/hapi/), [http_download](https://swarm-diss.eo.esa.int/); pip `viresclient` | ESA Data Policy; free after accepting the terms and conditions | yes |
| [CHAOS-8 geomagnetic field model](https://www.spacecenter.dk/files/magnetic-models/CHAOS-8/) | time-dependent core field, crustal field, magnetospheric field | global; spherical harmonic model | [http_download](https://www.spacecenter.dk/files/magnetic-models/CHAOS-8/); pip `chaosmagpy` | not stated | no |

Notes:

- **International Geomagnetic Reference Field, 14th generation (IGRF-14)**: Core field that sets the background magnitude and direction for magnetic anomaly detection. Model degree and validity years are not stated on the page; ppigrf on PyPI was not checked for IGRF-14 support.
- **World Magnetic Model 2025 (WMM2025)**: The navigation-standard field model, for compass heading error. Download links pass through a voluntary survey page.
- **World Magnetic Model High Resolution 2025 (WMMHR2025)**: Adds long-wavelength crustal field to the WMM. No licence is stated on its own page (the WMM page says public domain).
- **Enhanced Magnetic Model (EMM2017)**: Crustal anomaly field down to about 51 km, evaluable at any altitude or depth. Its validity ended in 2022 and no licence or citation is stated.
- **EMAG2v3 Earth Magnetic Anomaly Grid**: Gridded crustal anomaly: the geological clutter a magnetic anomaly detector sees. No licence is stated on the page (US Government work).
- **World Digital Magnetic Anomaly Map (WDMAM) v2.1 / v2.2**: Alternative anomaly grid that fills ocean gaps with a sea-floor spreading model. The site says it distributes the grid freely but names no licence; GMT serves v2.2 as a remote data set.
- **NCEI marine trackline geophysical data**: Measured marine magnetic and gravity profiles for validating anomaly grids at sea level. No licence or citation is stated; data need diurnal and core-field correction.
- **INTERMAGNET magnetic observatory data**: Time variation of the field (diurnal cycle, storms): the temporal noise for magnetic detection. Non-commercial by default, so fetch at run time, do not bundle. Sample rates were not on the page read.
- **Swarm satellite magnetic field data**: Source of current core, crustal and external field models. Anonymous access ended in January 2025; an EO Sign In account is needed. Satellite altitude data are not directly usable at sea level; sample rates and time span were not on the page read.
- **CHAOS-8 geomagnetic field model**: Research-grade field model with external field terms, easy to evaluate in Python. No licence is stated on the page. Not on the requested list.

**How it enters MARLIN.** The core field (IGRF, WMM) gives the background magnitude and direction that a target distorts. Crustal anomaly grids (EMAG2, WDMAM, EMM) are the geological clutter along a search track. Observatory and satellite data give the time variation (diurnal cycle, storms) that limits magnetic anomaly detection. Core field models also give compass declination for navigation.

## Gravity and geoid

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [Earth Gravitational Model 2008 (EGM2008)](https://earth-info.nga.mil/) *(not verified)* | geoid undulation, gravity field coefficients | global; 1 and 2.5 arc-minute geoid grids (from secondary sources) | none confirmed; pip `pygmt` | not stated | no |
| [Sandwell and Smith global marine gravity](https://topex.ucsd.edu/marine_grav/mar_grav.html) | free-air gravity anomaly, vertical gravity gradient | global oceans; 1 arc-minute | [http_download](https://topex.ucsd.edu/pub/global_grav_1min/) | not stated | no |

Notes:

- **Earth Gravitational Model 2008 (EGM2008)**: Geoid for converting between ellipsoidal heights and depths below mean sea level. earth-info.nga.mil did not answer today, so links and release terms are unconfirmed; ETOPO 2022 ships a geoid grid and GMT serves EGM2008 remotely.
- **Sandwell and Smith global marine gravity**: Marine gravity anomaly for gravity-aided navigation studies and for judging where bathymetry is only predicted. No licence is stated on the page.

**How it enters MARLIN.** The geoid links ellipsoidal heights (GNSS) to depths below mean sea level, so bathymetry, tides and vehicle depth share one vertical datum. Marine gravity anomalies support gravity-aided navigation studies and show where bathymetry is predicted, not measured.

## Coastline and land

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [GSHHG shoreline database, version 2.3.7](https://www.soest.hawaii.edu/pwessel/gshhg/) | shoreline polygons, rivers, borders | global; five levels from full to crude | [http_download](https://www.soest.hawaii.edu/pwessel/gshhg/gshhg-shp-2.3.7.zip); pip `cartopy` | GNU LGPL | no |
| [Natural Earth](https://www.naturalearthdata.com/) | coastline, land and ocean polygons, bathymetry contours | global; 1:10m, 1:50m, 1:110m scales | [http_download](https://www.naturalearthdata.com/downloads/); pip `cartopy` | Public domain | no |
| [OpenStreetMap water polygons](https://osmdata.openstreetmap.de/data/water-polygons.html) | ocean and sea polygons from the OSM coastline | global; OSM coastline detail (metres to tens of metres) | [http_download](https://osmdata.openstreetmap.de/download/water-polygons-split-4326.zip) | ODbL 1.0 | no |

Notes:

- **GSHHG shoreline database, version 2.3.7**: Land mask for propagation cut-off and collision checks. LGPL is fine to download at run time but think before bundling inside an MIT package.
- **Natural Earth**: Public-domain land polygons that can ship inside the package for plots and coarse land masks. Too coarse for coastal work.
- **OpenStreetMap water polygons**: Most detailed open coastline for harbours and narrow straits. ODbL is share-alike for derived databases; updates stop when the OSM coastline is broken.

**How it enters MARLIN.** Land polygons give the land mask: where sound stops, where vehicles cannot go, and where shore stations and ports sit. Rasterise them onto the world grid or keep them as polygons for collision checks and plotting.

## In-situ observations

| Name | What it gives | Coverage and resolution | Access | Licence | Account |
|---|---|---|---|---|---|
| [World Ocean Database 2023](https://www.ncei.noaa.gov/products/world-ocean-database) | temperature, salinity, oxygen, nutrients profiles | global; individual casts (18.6 million) | [http_download](https://www.ncei.noaa.gov/access/world-ocean-database-select/dbsearch.html), [s3](https://registry.opendata.aws/noaa-wod/) | No licence named; available for public use without restriction | no |
| [Argo float profiles](https://argo.ucsd.edu/data/) | temperature, salinity, pressure, biogeochemical variables on some floats | global ocean, 0 to 2000 m (deeper on Deep Argo); individual float profiles | [http_download](https://data-argo.ifremer.fr/), [s3](https://registry.opendata.aws/argo-gdac-marinedata/); pip `argopy` | No licence named on the Argo page ("freely available without restriction") | no |
| [Global Temperature and Salinity Profile Programme (GTSPP)](https://www.ncei.noaa.gov/products/global-temperature-and-salinity-profile-programme) | temperature and salinity profiles | global; individual profiles | [http_download](https://www.ncei.noaa.gov/data/oceans/gtspp/bestcopy/), [opendap](https://www.ncei.noaa.gov/thredds-ocean/catalog/gtspp/bestcopy/catalog.html) | not stated | no |
| [Global Ocean in-situ near-real-time and multi-year observations](https://data.marine.copernicus.eu/product/INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030/description) | temperature, salinity, currents, sea level, waves, oxygen, chlorophyll | global; platform dependent (floats, moorings, drifters, gliders, HF radar, tide gauges) | [python_client](https://pypi.org/project/copernicusmarine/), [stac](https://stac.marine.copernicus.eu/metadata/catalog.stac.json), [http_download](https://data.marine.copernicus.eu/product/INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030/description); pip `copernicusmarine` | Copernicus Marine Service licence (free of charge, any purpose, attribution required) | yes |
| [IOOS and NOAA CoastWatch ERDDAP servers](https://erddap.ioos.us/erddap/index.html) | buoy, glider and station series, satellite and model grids | US waters and global grids; data set dependent | [erddap](https://erddap.ioos.us/erddap/index.html); pip `erddapy` | Per data set; no general licence stated | no |
| [British Oceanographic Data Centre holdings](https://www.bodc.ac.uk/data/) | CTD profiles, current meter series, tide gauge sea level, wave data, glider data | global, densest around the UK; series dependent | [http_download](https://www.bodc.ac.uk/data/bodc_database/), [erddap](https://linkedsystems.uk/erddap/index.html); pip `erddapy` | Mostly Open Government Licence for NERC open data; some series restricted (not stated on the data page) | unknown |
| [Ocean Networks Canada Oceans 3.0 sensor data](https://www.oceannetworks.ca/data/) | CTD, ADCP currents, oxygen, video, hydrophone audio | NE Pacific, Salish Sea, Arctic and Atlantic Canada; seconds to minutes at fixed nodes | [api](https://data.oceannetworks.ca/OpenAPI); pip `onc` | CC BY 4.0 for ONC-owned data; partner data may be CC BY-NC or restricted | yes |

Notes:

- **World Ocean Database 2023**: Every public temperature and salinity cast, for measured sound speed profiles and their spread. Uneven in space and time; the AWS registry entry exists but was not inspected.
- **Argo float profiles**: Recent measured sound speed profiles almost anywhere in the open ocean. Few profiles on shelves or under ice.
- **Global Temperature and Salinity Profile Programme (GTSPP)**: Near-real-time profiles including XBT lines along shipping routes. No licence is stated; overlaps with WOD and Argo.
- **Global Ocean in-situ near-real-time and multi-year observations**: One door to floats, moorings, drifters, gliders and tide gauges, as point layers. Some toolbox functions do not support in-situ products.
- **IOOS and NOAA CoastWatch ERDDAP servers**: Uniform griddap and tabledap access: one small adapter covers thousands of data sets (3090 on CoastWatch, 9 on the IOOS office server). Check each data set's licence attribute.
- **British Oceanographic Data Centre holdings**: UK shelf CTD, current meter and tide gauge records. Licence facts come from search snippets of BODC pages; an account may be needed to request data, and the ERDDAP server answered but was not inspected.
- **Ocean Networks Canada Oceans 3.0 sensor data**: Continuous oceanography beside the ONC hydrophones, so measured sound speed and noise can be paired. Token requirement assumed, not stated on the policy page.

**How it enters MARLIN.** Profiles and time series from floats, ships, moorings and gliders load as a `PointLayer`. They give measured sound speed profiles to compare with model fields, the spread used for estimate errors, and measured currents and waves to check the model layers.

