#!/usr/bin/env python3
"""Send live camera frames to the GPU PC over HTTP.

Run this on the Raspberry Pi (or Windows). Capture is OpenCV device 0
unless CAMERA is an RTSP URL.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request

import cv2

# GPU PC (this Veriproc box). Change if the IP is different.
RECEIVER = "http://151.185.34.101:8088/frame"

# 0 = first USB / CSI camera. Or an RTSP URL string.
CAMERA = 0
FPS = 30
JPEG_QUALITY = 80


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Push camera JPEGs to recv_live_frames.py")
    p.add_argument("--to", default=RECEIVER, help="POST URL on the GPU PC")
    p.add_argument("--camera", default=str(CAMERA), help="OpenCV index or RTSP URL")
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--quality", type=int, default=JPEG_QUALITY)
    return p.parse_args()


def open_cam(src: str) -> cv2.VideoCapture:
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera: {src}")
    return cap


def post_jpeg(url: str, data: bytes) -> None:
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "image/jpeg", "Content-Length": str(len(data))},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        resp.read()


def main() -> int:
    args = parse_args()
    if args.fps <= 0:
        print("--fps must be > 0", file=sys.stderr)
        return 1
    interval = 1.0 / args.fps
    cap = open_cam(str(args.camera))
    print(f"camera={args.camera}  →  {args.to}  {args.fps:g} fps")
    next_t = time.monotonic()
    sent = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("frame grab failed", file=sys.stderr)
                break
            now = time.monotonic()
            if now + 1e-4 < next_t:
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
            if not ok:
                continue
            try:
                post_jpeg(args.to, bytes(buf))
            except urllib.error.URLError as exc:
                print(f"send failed: {exc}", file=sys.stderr)
                time.sleep(0.5)
                continue
            sent += 1
            print(f"shape={tuple(frame.shape)}  sent={sent}", flush=True)
            next_t += interval
            if next_t < now:
                next_t = now + interval
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
