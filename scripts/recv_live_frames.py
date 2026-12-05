#!/usr/bin/env python3
"""Receive live JPEG frames from the Pi (HTTP POST) and save them here.

Each inbound still is rotated 90° right (clockwise) before writing
`latest.jpeg`, so landscape Pi frames become portrait like the phone takes.

Run this on the GPU PC first, then run send_live_frames.py on the Pi.
"""

from __future__ import annotations

import argparse
import sys
# from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
# from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

HOST = "0.0.0.0"
PORT = 8088
SAVE_DIR = ROOT / "data" / "processed" / "frames" / "from_pi"
LATEST_NAME = "latest.jpeg"
OVERLAY_JPEG = ROOT / "data" / "processed" / "reports" / "output.jpeg"
JPEG_QUALITY = 95
# IST = ZoneInfo("Asia/Kolkata")


# def now_ist() -> str:
#     return datetime.now(IST).strftime("%H:%M:%S")


# def stamp_ist(img: np.ndarray, tag: str = "") -> np.ndarray:
#     """Draw IST clock / tag on the frame. Disabled — no date or time on stills."""
#     out = img.copy()
#     text = now_ist()
#     h, w = out.shape[:2]
#     scale = float(np.clip(min(w, h) / 720.0, 0.40, 0.90))
#     thick = max(1, int(round(scale * 2)))
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
#     x, y = 10, 10 + th
#     cv2.putText(out, text, (x, y), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
#     cv2.putText(out, text, (x, y), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
#     return out


def encode_jpeg(img: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return None
    return bytes(buf)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HTTP receiver for live camera JPEGs.")
    p.add_argument("--host", default=HOST)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--out", type=Path, default=SAVE_DIR)
    return p.parse_args()


def rotate_right_jpeg(jpeg_bytes: bytes) -> tuple[bytes, tuple[int, ...]] | None:
    """Decode a JPEG, rotate 90° clockwise, re-encode."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    ok, buf = cv2.imencode(".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return None
    return bytes(buf), tuple(rotated.shape)


def write_jpeg_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.jpg")
    tmp.write_bytes(data)
    tmp.replace(path)


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / LATEST_NAME
    n = {"i": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_POST(self):
            if self.path.rstrip("/") != "/frame":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            rotated = rotate_right_jpeg(body)
            if rotated is None:
                print(f"bad jpeg  bytes={length}", flush=True)
                self.send_error(400, "bad jpeg")
                return
            data, shape = rotated
            n["i"] += 1
            write_jpeg_atomic(latest, data)
            print(
                f"#{n['i']}  bytes={length}  from={self.client_address[0]}  "
                f"shape={shape}  rot=90°CW  {latest}",
                flush=True,
            )
            self.send_response(204)
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/overlay", "/output.jpeg"):
                if not OVERLAY_JPEG.is_file():
                    self.send_error(404, "output.jpeg not ready")
                    return
                body = OVERLAY_JPEG.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(
                b"POST JPEG to /frame\nGET /overlay  (coach output.jpeg)\n"
            )

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"listening on http://{args.host}:{args.port}/frame")
    print(f"overlay GET http://{args.host}:{args.port}/overlay  ← {OVERLAY_JPEG}")
    print(f"save → {latest}  (90° right / CW)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("stop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
