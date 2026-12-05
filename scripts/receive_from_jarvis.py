#!/usr/bin/env python3
"""Pull the coach overlay JPEG from Jarvis and save it on the Pi.

The Pi can already reach Jarvis (camera POSTs work). Jarvis cannot open
port 8089 on the home router, so this script GETs the overlay instead
of listening.

Run recv_live_frames.py on Jarvis (serves GET /overlay). Then run this
on the Pi. Copy the updated file to the Pi after changing it.
"""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

# Jarvis public IP (same host rpi_sender.py already posts to).
JARVIS_IP = "151.185.34.101"
JARVIS_PORT = 8088
JARVIS_PATH = "/overlay"
JARVIS_URL = f"http://{JARVIS_IP}:{JARVIS_PORT}{JARVIS_PATH}"

SAVE_DIR = Path.home() / "from_jarvis"
LATEST_NAME = "latest.jpeg"

FPS = 5
TIMEOUT_S = 10.0
RETRY_S = 1.0


# ============================================================
# SAVE
# ============================================================

def write_jpeg_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_jpeg(url: str) -> bytes:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read()


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    if FPS <= 0:
        print("FPS must be > 0", file=sys.stderr)
        return 1

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    latest = SAVE_DIR / LATEST_NAME
    wait = 1.0 / FPS
    print(f"GET {JARVIS_URL}")
    print(f"save → {latest}")
    print("Ctrl-C to stop", flush=True)

    last = None
    n = 0
    try:
        while True:
            try:
                body = fetch_jpeg(JARVIS_URL)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    time.sleep(wait)
                    continue
                print(f"GET failed: {exc}", file=sys.stderr)
                time.sleep(RETRY_S)
                continue
            except urllib.error.URLError as exc:
                print(f"GET failed: {exc}", file=sys.stderr)
                time.sleep(RETRY_S)
                continue
            if not body or body == last:
                time.sleep(wait)
                continue
            write_jpeg_atomic(latest, body)
            last = body
            n += 1
            print(f"#{n}  bytes={len(body)}  {latest}", flush=True)
            time.sleep(wait)
    except KeyboardInterrupt:
        print("stop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
