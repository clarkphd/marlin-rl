#!/usr/bin/env python3
"""For the maintainer: put the stored results into a private Zenodo draft.

    python papers/tools/zenodo.py FOLDER                 a new draft with every *.tar.gz of the folder
    python papers/tools/zenodo.py FOLDER --draft 123456  go on with a draft that stopped half way

The draft is private. This script never publishes: read the draft on zenodo.org and press
Publish there, because a published record cannot be deleted. Then put the address and the
checksums, which are printed at the end, into papers.json and fetch_data.py.

The token comes from ZENODO_TOKEN or the file ~/.zenodo_token. Make one at
https://zenodo.org/account/settings/applications/tokens/new/ with the single scope
``deposit:write``; it can then make drafts and cannot publish them.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

METADATA = Path(__file__).with_name("zenodo.json")
TRIES, WAIT_S = 8, 20.0


def token() -> str:
    file = Path.home() / ".zenodo_token"
    value = os.environ.get("ZENODO_TOKEN") or (file.read_text() if file.exists() else "")
    if not value.strip():
        raise SystemExit("No token: set ZENODO_TOKEN or write it to ~/.zenodo_token (see --help).")
    return value.strip()


def call(method: str, url: str, key: str, body=None, size: int | None = None) -> dict:
    headers = {"Authorization": f"Bearer {key}"}
    if size is None:
        headers["Content-Type"] = "application/json"
        body = None if body is None else json.dumps(body).encode()
    else:
        headers |= {"Content-Type": "application/octet-stream", "Content-Length": str(size)}
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    with urllib.request.urlopen(request) as reply:
        return json.loads(reply.read() or b"{}")


def patiently(method: str, url: str, key: str, body=None, file: Path | None = None) -> dict:
    """``call``, tried again when Zenodo is busy or drops the line.

    Not for making a draft: a second try could make a second one.
    """
    for left in range(TRIES - 1, -1, -1):
        try:
            if file is None:
                return call(method, url, key, body)
            with file.open("rb") as stream:
                return call(method, url, key, stream, file.stat().st_size)
        except (OSError, http.client.HTTPException) as error:  # HTTPError is an OSError
            refused = isinstance(error, urllib.error.HTTPError) and error.code < 500
            detail = (
                error.read().decode()[:500] if isinstance(error, urllib.error.HTTPError) else ""
            )
            print(f"  {method} {url}: {error} {detail}", flush=True)
            if refused and error.code != 429 or not left:
                raise SystemExit(
                    "Stopped. Go on with --draft and the number of the draft."
                ) from None
            time.sleep(WAIT_S)
    raise AssertionError


def checksums(file: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draft", type=int, help="the number of a draft to go on with")
    parser.add_argument(
        "--site", default="https://zenodo.org", help="https://sandbox.zenodo.org to practise"
    )
    args = parser.parse_args(argv)
    files = sorted(f for f in args.folder.glob("*.tar.gz") if not f.name.startswith("."))
    if not files:
        print(f"no *.tar.gz in {args.folder}")
        return 1
    size = sum(f.stat().st_size for f in files) / 1e9
    if size > 50:
        print(f"{size:.1f} GB is more than the 50 GB that Zenodo takes in one record")
        return 1
    key, api = token(), f"{args.site}/api/deposit/depositions"
    metadata = {"metadata": json.loads(METADATA.read_text(encoding="utf-8"))}
    if args.draft:
        draft = patiently("GET", f"{api}/{args.draft}", key)
    else:
        try:
            draft = call("POST", api, key, {})
        except OSError as error:
            print(
                f"No answer about the new draft ({error}). "
                f"Look at {args.site}/me/uploads before trying again."
            )
            return 1
    if draft.get("submitted"):
        print("this record is already published")
        return 1
    draft = patiently("PUT", f"{api}/{draft['id']}", key, metadata)
    print(f"private draft {draft['id']}: {len(files)} files, {size:.2f} GB", flush=True)
    there = {f["filename"]: f["checksum"].removeprefix("md5:") for f in draft.get("files", [])}
    lines = []
    for file in files:
        md5, sha = checksums(file)
        if there.get(file.name) != md5:
            print(f"  sending {file.name}, {file.stat().st_size / 1e9:.2f} GB", flush=True)
            url = f"{draft['links']['bucket']}/{file.name}"
            sent = patiently("PUT", url, key, file=file)
            if sent["checksum"].removeprefix("md5:") != md5:
                print(f"{file.name} arrived damaged: run again with --draft {draft['id']}")
                return 1
        lines.append(f"{sha}  {file.name}")
    print("\nAll files arrived whole. Read the draft and press Publish when it is right:")
    print(f"  {args.site}/uploads/{draft['id']}")
    print(f"After that the files are at {args.site}/records/{draft['id']}/files\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
