"""Tests of the tools: `python -m pytest papers/tools` in the environment of the environment paper."""

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import download
import sediment
import try_config
import zenodo


@pytest.fixture
def database(tmp_path):
    """A small database in the layout of hfevav2.h5: tiles of one degree."""
    h5py = pytest.importorskip("h5py")
    truth = np.random.default_rng(1).integers(1, 24, (2161, 4321), dtype=np.int16)
    path = tmp_path / "hfevav2.h5"
    with h5py.File(path, "w") as file:
        layer = file.create_group(sediment.LAYER)
        for south in range(-3, 52):
            for west in range(-14, 3):
                row, column = (south + 90) * 12, (west + 180) * 12
                layer[f"{south}_{west}"] = truth[row : row + 13, column : column + 13]
    return path, truth


def test_the_downloaded_zip_is_read(database, tmp_path):
    import zipfile

    with zipfile.ZipFile(tmp_path / "BST.zip", "w") as archive:
        archive.write(database[0], "BST/hfevav2.h5")
    assert sediment.main([str(tmp_path / "BST.zip"), "--out", str(tmp_path)]) == 0


def test_the_map_of_the_papers_keeps_every_tile_whole(database, tmp_path):
    path, truth = database
    sediment.main([str(path), "--out", str(tmp_path)])
    grid = np.load(tmp_path / "stitched_data.npy")[::-1]
    assert grid.shape == (2093, 4433)
    tile = grid[80 * 13 : 81 * 13, 160 * 13 : 161 * 13]  # south-west corner 0 N, 10 W
    np.testing.assert_array_equal(tile, truth[90 * 12 : 90 * 12 + 13, 170 * 12 : 170 * 12 + 13])
    assert grid[0, 0] == sediment.LAND


class Service(BaseHTTPRequestHandler):
    """The part of Zenodo that the script uses."""

    files: dict = {}
    requests: list = []
    damage = False
    busy = 0  # answer this many requests with 504 first

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_all(self):
        self.requests.append((self.command, self.path, self.headers["Authorization"]))
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.command != "POST" and Service.busy:
            Service.busy -= 1
            return self.send_error(504)
        if self.path.startswith("/bucket/"):
            md5 = "0" if self.damage else hashlib.md5(body).hexdigest()
            self.files[self.path.rsplit("/", 1)[1]] = md5
            return self.reply({"checksum": f"md5:{md5}"})
        host = f"http://{self.headers['Host']}"
        files = [{"filename": n, "checksum": c} for n, c in self.files.items()]
        return self.reply(
            {"id": 7, "submitted": False, "links": {"bucket": f"{host}/bucket"}, "files": files}
        )

    do_GET = do_POST = do_PUT = handle_all

    def log_message(self, *_):
        pass


@pytest.fixture
def site(monkeypatch):
    Service.files, Service.requests, Service.damage, Service.busy = {}, [], False, 0
    server = HTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ZENODO_TOKEN", "secret")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_zenodo_uploads_once_and_never_publishes(site, tmp_path, capsys):
    (tmp_path / "a.tar.gz").write_bytes(b"one" * 1000)
    (tmp_path / "b.tar.gz").write_bytes(b"two")
    assert zenodo.main([str(tmp_path), "--site", site]) == 0
    assert set(Service.files) == {"a.tar.gz", "b.tar.gz"}
    assert hashlib.sha256(b"two").hexdigest() in capsys.readouterr().out
    assert zenodo.main([str(tmp_path), "--site", site, "--draft", "7"]) == 0
    paths = [path for _, path, _ in Service.requests]
    assert sum(path.startswith("/bucket/") for path in paths) == 2
    assert not any("publish" in path for path in paths)
    assert all(key == "Bearer secret" for *_, key in Service.requests)


def test_a_damaged_upload_is_reported(site, tmp_path, capsys):
    Service.damage = True
    (tmp_path / "a.tar.gz").write_bytes(b"one")
    assert zenodo.main([str(tmp_path), "--site", site]) == 1
    assert "--draft 7" in capsys.readouterr().out


def test_an_upload_outlasts_a_busy_zenodo(site, tmp_path, monkeypatch):
    monkeypatch.setattr(zenodo, "WAIT_S", 0)
    Service.busy = 3
    (tmp_path / "a.tar.gz").write_bytes(b"one" * 1000)
    assert zenodo.main([str(tmp_path), "--site", site]) == 0
    assert [method for method, *_ in Service.requests].count("POST") == 1


class Dropping(BaseHTTPRequestHandler):
    """Sends at most 40,000 bytes, then hangs up."""

    content = bytes(range(256)) * 500
    starts: list = []

    def do_GET(self):
        if self.path == "/draft":
            return self.send_error(404)
        start = int((self.headers["Range"] or "bytes=0-")[6:-1])
        self.starts.append(start)
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(self.content) - start))
        self.end_headers()
        self.wfile.write(self.content[start : start + 40_000])

    def log_message(self, *_):
        pass


def test_a_download_goes_on_where_it_stopped(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), Dropping)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    file = tmp_path / "part.tar.gz"
    assert download.download(f"{address}/part", file, wait=0)
    assert file.read_bytes() == Dropping.content
    assert Dropping.starts == [0, 40_000, 80_000, 120_000]
    assert not download.download(f"{address}/draft", tmp_path / "draft", wait=0)
    assert "published" in capsys.readouterr().out
    server.shutdown()


def test_the_configuration_printed_in_the_paper_runs(tmp_path, monkeypatch, capsys):
    """The listing of the paper, unchanged, from the folder that the guide names.

    The ocean is a real day of the reanalysis at the same 25 points (another date, so no
    account is needed) over a made-up seabed at 4,900 m.
    """
    marlin = pytest.importorskip("marlin.ocean.real")
    import xarray as xr
    from marlin.config.loader import load_config

    papers = Path(__file__).resolve().parents[1]
    listing = papers / "environment" / "examples" / "configs" / "atl3_search_task.json"
    monkeypatch.setenv("MARLIN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    assert try_config.main([str(listing)]) == 1
    assert "fetch-gebco-atl3" in capsys.readouterr().out

    lats, lons = np.arange(-0.5, 0.5, 1 / 60), np.arange(-10.5, -9.5, 1 / 60)
    depth = -4900.0 * np.ones((lats.size, lons.size))
    seabed = tmp_path / "experiments" / "paper_a" / "cache" / "gebco_atl3_subset.nc"
    seabed.parent.mkdir(parents=True)
    axes = {"lat": lats, "lon": lons}
    xr.Dataset({"elevation": (("lat", "lon"), depth)}, coords=axes).to_netcdf(seabed)
    day = np.load(papers / "ocean_store" / "sample" / "glorys_2000-01-15.npz")
    cache = marlin.RealOcean._cmems_cache_path(load_config(listing).ocean)
    cache.parent.mkdir(parents=True)
    names = {"temp": "thetao", "sal": "so", "depth": "depth", "lat": "latitude", "lon": "longitude"}
    np.savez(cache, **{ours: day[theirs] for ours, theirs in names.items()})
    assert try_config.main([str(listing)]) == 0
    assert "RealOcean, 44" in capsys.readouterr().out


def test_every_drawing_that_the_thesis_includes_has_a_command():
    from fnmatch import fnmatch

    papers = Path(__file__).parents[1]
    figures = json.loads((papers / "papers.json").read_text())["thesis"]["figures"]
    made = [
        pattern.removeprefix("../") if pattern.startswith("../") else f"figures/{pattern}"
        for figure in figures
        for pattern in figure["files"]
    ]
    wanted = (papers / "thesis" / "figure_files.txt").read_text().split()
    # A diagram is drawn as a PDF and put beside its source, which the thesis reads.
    names = [name.removesuffix(".tex") + ".pdf" if name.endswith(".tex") else name for name in wanted]
    assert [name for name in names if not any(fnmatch(name, pattern) for pattern in made)] == []
