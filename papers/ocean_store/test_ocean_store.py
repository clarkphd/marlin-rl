"""The store built from real GLORYS values must equal the store behind the thesis.

``sample/glorys_2000-01-15.npz`` holds one day at 5 by 5 points about 0 N, 10 W: the
reanalysis values and the sound speeds of the store that the study used. Generated
using E.U. Copernicus Marine Service Information, doi:10.48670/moi-00021.

    python -m pytest papers/ocean_store
"""

import datetime as dt
import sys
import types
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("gsw")
pytest.importorskip("zarr")
sys.path.insert(0, str(Path(__file__).parent))
import ocean_store  # noqa: E402

SAMPLE = np.load(Path(__file__).parent / "sample" / "glorys_2000-01-15.npz")
DAYS = (dt.date(1999, 12, 30), dt.date(2000, 1, 20))
BOX = (-0.2, 0.2, -10.2, -9.8)


def fields(first, last):
    """The sample on every day, warmer by a hundredth of a degree each day after 15 January."""
    days = np.arange(first, last + dt.timedelta(days=1), dtype="datetime64[D]")
    warmer = 0.01 * (days - np.datetime64("2000-01-15")).astype(int)
    axes = {"time": days.astype("datetime64[ns]")}
    axes |= {name: SAMPLE[name] for name in ("depth", "latitude", "longitude")}
    dims = ("time", "depth", "latitude", "longitude")
    return xr.Dataset(
        {
            "thetao": (dims, SAMPLE["thetao"] + warmer[:, None, None, None]),
            "so": (dims, np.repeat(SAMPLE["so"][None], len(days), axis=0)),
        },
        coords=axes,
    )


@pytest.fixture
def service(monkeypatch):
    """A stand-in for Copernicus Marine that serves the sample and records each request."""
    calls = []

    def subset(**request):
        calls.append(request)
        first, last = (
            dt.date.fromisoformat(request[f"{end}_datetime"][:10]) for end in ("start", "end")
        )
        path = Path(request["output_directory"]) / request["output_filename"]
        fields(first, last).to_zarr(path, zarr_format=2, consolidated=False)

    module = types.SimpleNamespace(subset=subset, login=lambda **_: True)
    monkeypatch.setitem(sys.modules, "copernicusmarine", module)
    return calls


def run(command, folder):
    box = [str(v) for v in BOX]
    days = [str(d) for d in DAYS]
    return ocean_store.main(
        [command, "--raw", str(folder / "raw"), "--store", str(folder / "s.zarr")]
        + ["--box", *box, "--days", *days]
    )


def test_fetch_build_check(service, tmp_path):
    for command in ("access", "fetch", "build", "check"):
        assert run(command, tmp_path) == 0
    with ocean_store.open_store(tmp_path / "s.zarr") as store:
        assert store.sizes["time"] == 22
        day = store.sel(time="2000-01-15")
        for name in ("sound_speed", "sound_speed_gsw"):
            made = day[name].values.squeeze()
            np.testing.assert_array_equal(np.isnan(made), np.isnan(SAMPLE[name]))
            np.testing.assert_allclose(made, SAMPLE[name], rtol=0, atol=2e-4)


def test_a_second_run_repeats_nothing(service, tmp_path):
    run("fetch", tmp_path), run("build", tmp_path)
    requests = len(service)
    run("fetch", tmp_path), run("build", tmp_path)
    assert len(service) == requests


def test_check_finds_a_wrong_store(service, tmp_path):
    import zarr

    run("fetch", tmp_path), run("build", tmp_path)
    zarr.open_group(str(tmp_path / "s.zarr"), mode="r+")["sound_speed"][:, 3] += 0.5
    assert run("check", tmp_path) == 1


def test_a_missing_day_stops_the_build(service, tmp_path):
    import shutil

    run("fetch", tmp_path)
    raw = tmp_path / "raw" / "glorys_2000.zarr"
    shutil.rmtree(raw)
    fields(dt.date(2000, 1, 2), dt.date(2000, 1, 20)).to_zarr(
        raw, zarr_format=2, consolidated=False
    )
    with pytest.raises(SystemExit, match="every day"):
        run("build", tmp_path)


def test_an_unknown_account_is_explained(service, tmp_path, capsys):
    sys.modules["copernicusmarine"].login = lambda **_: False
    assert run("fetch", tmp_path) == 1
    assert "reproduce.py login" in capsys.readouterr().out
