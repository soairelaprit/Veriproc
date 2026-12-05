#!/usr/bin/env python3
"""Send the coach overlay JPEG from this GPU PC (Jarvis) to the Raspberry Pi.

Reads the clean output.jpeg from coach and POSTs it (no date/time drawn).
Edit the CONFIGURATION block; there are no CLI flags.

The home router often times out inbound 8089. If so, the Pi should GET
/overlay instead (receive_from_jarvis.py).
"""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
# from datetime import datetime
from pathlib import Path
# from zoneinfo import ZoneInfo

# import cv2
# import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# CONFIGURATION
# ============================================================

RPI_IP = "58.84.60.237"
RPI_PORT = 8089
RPI_PATH = "/frame"
RPI_RECEIVER = f"http://{RPI_IP}:{RPI_PORT}{RPI_PATH}"

SOURCE = ROOT / "data" / "processed" / "reports" / "output.jpeg"

FPS = 5
TIMEOUT_S = 5.0
RETRY_S = 0.5
JPEG_QUALITY = 95
# IST = ZoneInfo("Asia/Kolkata")


# ============================================================
# IST STAMP (disabled — do not draw date/time on JPEGs)
# ============================================================

# def now_ist() -> str:
#     return datetime.now(IST).strftime("%H:%M:%S")
#
#
# def stamp_ist(img: np.ndarray, tag: str = "") -> np.ndarray:
#     out = img.copy()
#     text = now_ist()
#     h, w = out.shape[:2]
#     scale = float(np.clip(min(w, h) / 720.0, 0.40, 0.90))
#     thick = max(1, int(round(scale * 2)))
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     (_tw, th), _ = cv2.getTextSize(text, font, scale, thick)
#     x, y = 10, 10 + th
#     cv2.putText(out, text, (x, y), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
#     cv2.putText(out, text, (x, y), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
#     return out
#
#
# def jpeg_with_ist(data: bytes, tag: str) -> bytes | None:
#     img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
#     if img is None:
#         return None
#     ok, buf = cv2.imencode(
#         ".jpg",
#         stamp_ist(img, tag),
#         [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
#     )
#     if not ok:
#         return None
#     return bytes(buf)


# ============================================================
# SEND JPEG
# ============================================================

def post_jpeg(url: str, data: bytes) -> None:
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "image/jpeg",
            "Content-Length": str(len(data)),
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        resp.read()


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    if FPS <= 0:
        print("FPS must be > 0", file=sys.stderr)
        return 1

    wait = 1.0 / FPS
    print(f"source={SOURCE}  (coach file stays clean)")
    print(f"ip={RPI_IP}  port={RPI_PORT}  path={RPI_PATH}")
    print(f"→ {RPI_RECEIVER}  max {FPS:g} fps")
    print("waiting for file…  Ctrl-C to stop", flush=True)

    last_sig = None
    sent = 0

    try:
        while True:
            try:
                st = SOURCE.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                time.sleep(wait)
                continue

            if sig == last_sig:
                time.sleep(wait)
                continue

            data = SOURCE.read_bytes()
            if not data:
                time.sleep(0.05)
                continue

            try:
                post_jpeg(RPI_RECEIVER, data)
            except urllib.error.URLError as exc:
                print(f"send failed: {exc}", file=sys.stderr)
                time.sleep(RETRY_S)
                continue

            last_sig = sig
            sent += 1
            print(f"sent={sent}  bytes={len(data)}", flush=True)
            time.sleep(wait)

    except KeyboardInterrupt:
        print("stop")

    return 0


if __name__ == "__main__":
    sys.exit(main())
