#!/usr/bin/env python3
"""Dump JPEG frames from a live RTSP URL at a fixed rate (default 30 fps)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]

# Edit these.
RTSP_URL = "rtsp://192.168.1.9:554/stream1"
RTSP_URL = "rtsp://192.168.1.9:8554/cam"
SAVE_DIR = ROOT / "data" / "processed" / "frames" / "rtsp"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grab an RTSP stream and write frames to disk.")
    p.add_argument("url", nargs="?", default=RTSP_URL, help="RTSP URL (default: RTSP_URL in this script)")
    p.add_argument("--out", type=Path, default=SAVE_DIR, help=f"Output folder (default: {SAVE_DIR})")
    p.add_argument("--fps", type=float, default=30.0, help="Frames to write per second (default: 30)")
    p.add_argument("--seconds", type=float, default=None, help="Stop after this many seconds")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after this many saved JPEGs")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality 0-100 (default: 95)")
    p.add_argument("--udp", action="store_true", help="Use UDP instead of TCP")
    return p.parse_args()


def open_rtsp(url: str, tcp: bool) -> cv2.VideoCapture:
    transport = "tcp" if tcp else "udp"
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}|fflags;nobuffer"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open RTSP: {url}")
    return cap


def main() -> int:
    args = parse_args()
    if args.fps <= 0:
        print("--fps must be > 0", file=sys.stderr)
        return 1
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)]
    interval = 1.0 / args.fps

    print(f"RTSP {args.url}")
    print(f"save → {out_dir}")
    cap = open_rtsp(args.url, tcp=not args.udp)
    t0 = time.monotonic()
    next_t = t0
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Stream ended or frame grab failed", file=sys.stderr)
                break
            now = time.monotonic()
            if args.seconds is not None and (now - t0) >= args.seconds:
                break
            if now + 1e-4 < next_t:
                continue
            name = f"rtsp_{saved:06d}_t{now - t0:08.3f}s.jpg"
            path = out_dir / name
            cv2.imwrite(str(path), frame, params)
            print(f"shape={tuple(frame.shape)}  {path}", flush=True)
            saved += 1
            next_t += interval
            if next_t < now:
                next_t = now + interval
            if args.max_frames is not None and saved >= args.max_frames:
                break
    finally:
        cap.release()
    print(f"Saved {saved} frames in {out_dir}")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
