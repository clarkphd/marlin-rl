#!/usr/bin/env python3
"""Make the daily sound speed store of the ATL3 study from the Copernicus reanalysis.

    python ocean_store.py access                    fetch one day, to test the account
    python ocean_store.py fetch                     temperature and salinity, one file a year
    python ocean_store.py build                     the store: sound speed on every day
    python ocean_store.py check                     compare it with a second, independent equation

``papers/reproduce.py store <command>`` runs the same commands in the right Python
environment. Every command can be stopped and started again: a year that is finished
is not repeated.

The source is GLORYS12V1, the Copernicus Marine Global Ocean Physics Reanalysis
(doi:10.48670/moi-00021): daily mean potential temperature and salinity on a grid of
1/12 degree and 50 depths. By default the box is 5 S to 5 N, 20 W to 0, and the days
are 1 January 1994 to 1 January 2021 (9,863 days). ``--box`` and ``--days`` make a
store for another place or time.

The store holds two variables, both on (time, depth, latitude, longitude):

``sound_speed``       Mackenzie (1981), doi:10.1121/1.386920, from temperature in situ,
                      salinity and depth. The study uses this one.
``sound_speed_gsw``   the TEOS-10 equation of state, for comparison.

GLORYS gives potential temperature, so the temperature in situ is calculated first
(TEOS-10, the ``gsw`` package).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
BOX = (-5.0, 5.0, -20.0, 0.0)  # south, north, west, east
DAYS = (dt.date(1994, 1, 1), dt.date(2021, 1, 1))
#: One chunk is about a year at one depth for 16 by 16 points: figures read long series at few points.
CHUNKS = (365, 1, 16, 16)
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MARLIN_PAPERS_DATA", HERE.parent / "data")).expanduser()
RAW = Path(os.environ.get("ATL3_RAW_DIR", DATA / "ocean_store" / "glorys")).expanduser()
STORE = Path(
    os.environ.get("ATL3_ZARR_PATH", DATA / "ocean_store" / "sound_speed_1994_2021.zarr")
).expanduser()
ACCOUNT = (
    "Make a free account at https://data.marine.copernicus.eu/register and run "
    "`python papers/reproduce.py login` once; papers/DATA.md goes through it step by step."
)


# --- the equations -----------------------------------------------------------------------


def mackenzie(temperature, salinity, depth):
    """Sound speed (m/s) of Mackenzie (1981): temperature in situ in degrees C, depth in m."""
    t, s, d = temperature, salinity - 35, depth
    return (
        1448.96
        + 4.591 * t
        - 5.304e-2 * t**2
        + 2.374e-4 * t**3
        + 1.340 * s
        + 1.630e-2 * d
        + 1.675e-7 * d**2
        - 1.025e-2 * t * s
        - 7.139e-13 * t * d**3
    )


def sound_speeds(potential_temperature, salinity, depth, latitude, longitude):
    """Both sound speeds (m/s) at one depth; every argument but ``depth`` is an array of one shape."""
    import gsw

    pressure = gsw.p_from_z(-depth, latitude)
    absolute = gsw.SA_from_SP(salinity, pressure, longitude, latitude)
    conservative = gsw.CT_from_pt(absolute, potential_temperature)
    in_situ = gsw.t_from_CT(absolute, conservative, pressure)
    return mackenzie(in_situ, salinity, depth), gsw.sound_speed(absolute, conservative, pressure)


# --- fetch -------------------------------------------------------------------------------


def signed_in() -> bool:
    import copernicusmarine

    return bool(copernicusmarine.login(check_credentials_valid=True))


def download(folder: Path, name: str, first: dt.date, last: dt.date, box: tuple) -> Path:
    """Fetch temperature and salinity of some days, under a temporary name until complete."""
    import copernicusmarine

    partial = "partial_" + name
    shutil.rmtree(folder / partial, ignore_errors=True)
    south, north, west, east = box
    for attempt in range(1, 5):
        try:
            copernicusmarine.subset(
                dataset_id=DATASET,
                variables=["thetao", "so"],
                minimum_latitude=south,
                maximum_latitude=north,
                minimum_longitude=west,
                maximum_longitude=east,
                start_datetime=f"{first}T00:00:00",
                end_datetime=f"{last}T23:59:59",
                output_directory=str(folder),
                output_filename=partial,
                file_format="zarr",
                overwrite=True,
            )
            break
        except Exception as error:
            if attempt == 4:
                raise
            print(f"  {type(error).__name__}: {error}; trying again", flush=True)
            time.sleep(30 * attempt)
    (folder / partial).rename(folder / name)
    return folder / name


def years_of(days: tuple[dt.date, dt.date]) -> dict[int, tuple[dt.date, dt.date]]:
    """The first and last day wanted in every calendar year."""
    first, last = days
    return {
        year: (max(first, dt.date(year, 1, 1)), min(last, dt.date(year, 12, 31)))
        for year in range(first.year, last.year + 1)
    }


def fetch(raw: Path, days: tuple, box: tuple) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for year, (first, last) in years_of(days).items():
        name = f"glorys_{year}.zarr"
        if (raw / name).exists():
            print(f"{year}: already here", flush=True)
            continue
        print(f"{year}: fetching {first} to {last}", flush=True)
        download(raw, name, first, last, box)
    print(f"temperature and salinity are in {raw}")


def access(box: tuple) -> None:
    """Fetch one day and show what came."""
    with tempfile.TemporaryDirectory() as folder:
        day = dt.date(2000, 1, 15)
        with open_store(download(Path(folder), "test.zarr", day, day, box)) as data:
            surface = float(data.thetao.isel(time=0, depth=0).mean())
            print(
                f"the account works: {dict(data.sizes)}, mean surface temperature {surface:.1f} C"
            )


# --- build -------------------------------------------------------------------------------


def open_store(path: Path):
    import xarray as xr

    return xr.open_zarr(str(path), consolidated=False)


def raw_file(raw: Path, year: int) -> Path:
    """The file of a year, by this script's name or by that of the ATL3 repository."""
    for name in (f"glorys_{year}.zarr", f"EqA_CMEMS_data_{year}.zarr"):
        if (raw / name).exists():
            return raw / name
    raise SystemExit(f"{raw / f'glorys_{year}.zarr'} is not here: run `fetch` first")


def create(store: Path, days: tuple, sample) -> None:
    """An empty store for all days, with every value missing."""
    import zarr
    from numcodecs import Blosc

    calendar = np.arange(days[0], days[1] + dt.timedelta(days=1), dtype="datetime64[D]")
    axes = {
        "time": (calendar - np.datetime64("1994-01-01")).astype("int64"),
        "depth": sample.depth.values,
        "latitude": sample.latitude.values,
        "longitude": sample.longitude.values,
    }
    store.parent.mkdir(parents=True, exist_ok=True)
    # Python 3.10 has version 2 of the zarr package, which names two arguments differently.
    # The store on disk is the same: format 2 of the files.
    old = zarr.__version__.startswith("2.")
    group = zarr.open_group(str(store), mode="w-", **({} if old else {"zarr_format": 2}))
    create = group.create_dataset if old else group.create_array
    for name, values in axes.items():
        array = create(name, shape=values.shape, dtype=values.dtype, chunks=values.shape)
        array[:] = values
        array.attrs["_ARRAY_DIMENSIONS"] = [name]
    group["time"].attrs.update(units="days since 1994-01-01", calendar="proleptic_gregorian")
    group["depth"].attrs.update(units="m", positive="down")
    shape = tuple(len(values) for values in axes.values())
    for name, long_name in (
        ("sound_speed", "sound speed in sea water, Mackenzie (1981), temperature in situ"),
        ("sound_speed_gsw", "sound speed in sea water, TEOS-10"),
    ):
        array = create(
            name,
            shape=shape,
            dtype="float32",
            chunks=tuple(min(c, n) for c, n in zip(CHUNKS, shape)),
            fill_value=np.nan,
            **{"compressor" if old else "compressors": Blosc("lz4", 5, Blosc.SHUFFLE)},
        )
        array.attrs.update(units="m s-1", long_name=long_name, _ARRAY_DIMENSIONS=list(axes))
    group.attrs.update(
        source=f"GLORYS12V1 daily means, {DATASET}, doi:10.48670/moi-00021",
        credit="Generated using E.U. Copernicus Marine Service Information",
        years_done=[],
    )


def build(raw: Path, store: Path, days: tuple) -> None:
    import zarr

    years = years_of(days)
    if not store.exists():
        with open_store(raw_file(raw, days[0].year)) as sample:
            create(store, days, sample)
    group = zarr.open_group(str(store), mode="r+")
    if group["time"].shape[0] != (days[1] - days[0]).days + 1:
        raise SystemExit(f"{store} was started for other days: delete it or choose another --store")
    for year, (first, last) in years.items():
        if year in group.attrs["years_done"]:
            print(f"{year}: already built", flush=True)
            continue
        began = time.time()
        with open_store(raw_file(raw, year)) as data:
            data = data.sel(time=slice(str(first), str(last)))
            wanted = np.arange(first, last + dt.timedelta(days=1), dtype="datetime64[D]")
            if not np.array_equal(data.time.values.astype("datetime64[D]"), wanted):
                raise SystemExit(f"{year}: the file does not hold every day from {first} to {last}")
            for axis in ("depth", "latitude", "longitude"):
                if not np.array_equal(data[axis].values, group[axis][:]):
                    raise SystemExit(f"{year}: its {axis} differs from that of the store")
            latitude, longitude = np.meshgrid(
                data.latitude.values.astype(float),
                data.longitude.values.astype(float),
                indexing="ij",
            )
            start = (first - days[0]).days
            rows = slice(start, start + len(wanted))
            for k, depth in enumerate(data.depth.values.astype(float)):
                level = data[["thetao", "so"]].isel(depth=k).load()
                temperature = level.thetao.transpose("time", "latitude", "longitude").values
                salinity = level.so.transpose("time", "latitude", "longitude").values
                speeds = sound_speeds(
                    temperature.astype(float),
                    salinity.astype(float),
                    depth,
                    np.broadcast_to(latitude, temperature.shape),
                    np.broadcast_to(longitude, temperature.shape),
                )
                group["sound_speed"][rows, k] = speeds[0].astype(np.float32)
                group["sound_speed_gsw"][rows, k] = speeds[1].astype(np.float32)
        group.attrs["years_done"] = [*group.attrs["years_done"], year]
        print(f"{year}: {len(wanted)} days, {time.time() - began:.0f} s", flush=True)
    print(f"the store is complete: {store}")


# --- check -------------------------------------------------------------------------------


def check(raw: Path, store: Path, points: int = 200) -> bool:
    """Days, missing values, and random points calculated again from the source files.

    The points use the published coefficients typed a second time here, so that an error in
    the order of the arguments above cannot hide (that error was once made in this study).
    """
    import gsw

    good = True

    def report(name: str, passed: bool, detail: str) -> None:
        nonlocal good
        good &= passed
        print(f"{'pass' if passed else 'FAIL'}  {name}: {detail}")

    value = mackenzie(25.0, 35.0, 1000.0)
    report("published value at 25 C, 35, 1000 m", abs(value - 1550.744) < 1e-3, f"{value:.3f} m/s")
    with open_store(store) as data:
        days = data.time.values.astype("datetime64[D]")
        steps = np.unique(np.diff(days).astype(int))
        report(
            "one value a day",
            list(steps) in ([1], []),
            f"{len(days)} days, {days[0]} to {days[-1]}",
        )
        wanted = sorted({int(str(day)[:4]) for day in days})
        report("every year built", data.attrs["years_done"] == wanted, f"{len(wanted)} years")
        rng = np.random.default_rng(0)
        shape = data.sound_speed.shape
        worst = spread = 0.0
        compared = missing = 0
        for year in rng.choice(wanted, size=min(10, len(wanted)), replace=False):
            with open_store(raw_file(raw, int(year))) as source:
                rows = np.flatnonzero(days.astype("datetime64[Y]").astype(int) + 1970 == year)
                for _ in range(points // min(10, len(wanted))):
                    t = int(rng.choice(rows))
                    k, i, j = (int(rng.integers(n)) for n in shape[1:])
                    here = data.isel(time=t, depth=k, latitude=i, longitude=j)
                    there = source.sel(time=days[t]).isel(depth=k, latitude=i, longitude=j)
                    potential, salinity = float(there.thetao), float(there.so)
                    stored = float(here.sound_speed)
                    if not np.isfinite(potential * salinity):
                        missing += np.isfinite(stored)
                        continue
                    z, latitude, longitude = (
                        float(there[a]) for a in ("depth", "latitude", "longitude")
                    )
                    p = gsw.p_from_z(-z, latitude)
                    sa = gsw.SA_from_SP(salinity, p, longitude, latitude)
                    c_t = gsw.CT_from_pt(sa, potential)
                    w = gsw.t_from_CT(sa, c_t, p)
                    again = 1448.96 + 4.591 * w - 0.05304 * w**2 + 2.374e-4 * w**3
                    again += 1.34 * (salinity - 35) + 0.0163 * z + 1.675e-7 * z**2
                    again += -0.01025 * w * (salinity - 35) - 7.139e-13 * w * z**3
                    worst = max(worst, abs(stored - again))
                    spread = max(spread, abs(stored - float(gsw.sound_speed(sa, c_t, p))))
                    compared += 1
        report(
            "Mackenzie calculated again", worst < 5e-4, f"{compared} points, within {worst:.1e} m/s"
        )
        report("against TEOS-10", spread < 1.0, f"within {spread:.2f} m/s")
        report(
            "missing below the seabed only",
            missing == 0,
            f"{missing} values where the source has none",
        )
    return good


# --- command line ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["access", "fetch", "build", "check"])
    parser.add_argument("--raw", type=Path, default=RAW, help=f"yearly files ({RAW})")
    parser.add_argument("--store", type=Path, default=STORE, help=f"the store ({STORE})")
    parser.add_argument(
        "--box", type=float, nargs=4, default=BOX, metavar=("SOUTH", "NORTH", "WEST", "EAST")
    )
    parser.add_argument(
        "--days", type=dt.date.fromisoformat, nargs=2, default=DAYS, metavar=("FIRST", "LAST")
    )
    args = parser.parse_args(argv)
    days = tuple(args.days)
    if args.command in ("access", "fetch"):
        if not signed_in():
            print("Copernicus Marine does not know this computer yet. " + ACCOUNT)
            return 1
        if args.command == "access":
            access(tuple(args.box))
        else:
            fetch(args.raw, days, tuple(args.box))
    elif args.command == "build":
        build(args.raw, args.store, days)
    else:
        return 0 if check(args.raw, args.store) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
