"""Download a large file, going on from where it stopped when the connection drops."""

from __future__ import annotations

import http.client
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

TRIES = 8


def download(url: str, file: Path, wait: float = 5.0) -> bool:
    """Fetch ``url`` into ``file``; False, with the reason printed, when it cannot be had."""
    partial = file.with_name(file.name + ".partial")
    failures, furthest = 0, 0
    while failures < TRIES:
        have = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=120) as reply:
                going_on = have > 0 and reply.status == 206
                have = have if going_on else 0
                length = reply.headers.get("Content-Length")
                with partial.open("ab" if going_on else "wb") as out:
                    shutil.copyfileobj(reply, out, 1 << 22)
            if length is None or partial.stat().st_size == have + int(length):
                partial.replace(file)
                return True
            reason = "the connection closed early"
        except urllib.error.HTTPError as error:
            if error.code == 416:  # nothing is left to send, or the piece is not of this file
                partial.unlink()
            elif error.code in (401, 403, 404, 410):
                print(f"{url} is not available ({error.code}). Is the record published yet?")
                return False
            reason = str(error)
        except (OSError, http.client.HTTPException) as error:
            reason = str(error) or type(error).__name__
        # Getting further than ever is progress, however often the line drops.
        now = partial.stat().st_size if partial.exists() else 0
        failures = 0 if now > furthest else failures + 1
        furthest = max(furthest, now)
        print(f"  {reason}; trying again from {now / 1e6:.0f} MB", flush=True)
        time.sleep(wait)
    print(f"{url} could not be downloaded. Run the same command again to go on.")
    return False
