#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request

import cv2
from picamera2 import Picamera2


# ============================================================
# CONFIGURATION
# ============================================================

RECEIVER = "http://151.185.34.101:8088/frame"

FPS = 30
JPEG_QUALITY = 90

IMAGE_PATH = (
    "/home/laprit/Desktop/WMSV4.0.5/"
    "counting_pipeline/latest_check.jpg"
)

SAVE_INTERVAL = 10.0  # seconds


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Capture Pi camera frames and send JPEGs to GPU PC"
    )

    p.add_argument(
        "--to",
        default=RECEIVER,
        help="POST URL on the GPU PC",
    )

    p.add_argument(
        "--fps",
        type=float,
        default=FPS,
        help="Sending FPS",
    )

    p.add_argument(
        "--quality",
        type=int,
        default=JPEG_QUALITY,
        help="JPEG quality 1-100",
    )

    return p.parse_args()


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

    with urllib.request.urlopen(req, timeout=5) as resp:
        resp.read()


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    args = parse_args()

    if args.fps <= 0:
        print("--fps must be > 0", file=sys.stderr)
        return 1

    if not 1 <= args.quality <= 100:
        print("--quality must be between 1 and 100", file=sys.stderr)
        return 1

    interval = 1.0 / args.fps

    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------

    picam2 = Picamera2()

    config = picam2.create_preview_configuration(
        main={"size": (1280, 720), "format": "RGB888"},
        raw={"size": (1640, 1232)},     # full view, supports 30 fps (replaces 1920x1080)
        controls={
            "AeEnable": True,
            "AwbEnable": True,
            "AnalogueGain": 1.5,
            "Contrast": 1.1,
            "Saturation": 1.2,
            "Sharpness": 1.2,
        },
)

    picam2.configure(config)
    picam2.start()

    print(
        f"camera=Picamera2 IMX219 1280x720 "
        f"→ {args.to} {args.fps:g} fps",
        flush=True,
    )

    # Give camera time to stabilize
    time.sleep(1)

    # --------------------------------------------------------
    # TIMERS
    # --------------------------------------------------------

    next_t = time.monotonic()
    last_save = 0.0

    sent = 0

    # --------------------------------------------------------
    # MAIN LOOP
    # --------------------------------------------------------

    try:

        while True:

            # Capture frame
            frame = picam2.capture_array()

            now = time.monotonic()

            # Maintain requested FPS
            if now + 1e-4 < next_t:
                continue

            # ------------------------------------------------
            # RGB → BGR
            # ------------------------------------------------

            # frame = cv2.cvtColor(
            #     frame,
            #     cv2.COLOR_RGB2BGR,
            # )

            # ------------------------------------------------
            # JPEG ENCODE
            # ------------------------------------------------

            ok, buf = cv2.imencode(
                ".jpg",
                frame,
                [
                    int(cv2.IMWRITE_JPEG_QUALITY),
                    args.quality,
                ],
            )

            if not ok:
                print(
                    "JPEG encode failed",
                    file=sys.stderr,
                )
                continue

            # ------------------------------------------------
            # SAVE ONLY ONE LATEST IMAGE
            # ------------------------------------------------
            # This overwrites the same file every 10 seconds.
            # Camera/sending still runs at 30 FPS.

            if time.monotonic() - last_save >= SAVE_INTERVAL:

                cv2.imwrite(
                    IMAGE_PATH,
                    frame,
                )

                last_save = time.monotonic()

                print(
                    f"[IMAGE] saved latest → {IMAGE_PATH}",
                    flush=True,
                )

            # ------------------------------------------------
            # SEND TO RECEIVER
            # ------------------------------------------------

            try:

                post_jpeg(
                    args.to,
                    bytes(buf),
                )

            except urllib.error.URLError as exc:

                print(
                    f"send failed: {exc}",
                    file=sys.stderr,
                )

                time.sleep(0.5)

                next_t = (
                    time.monotonic()
                    + interval
                )

                continue

            # ------------------------------------------------
            # COUNTER
            # ------------------------------------------------

            sent += 1

            print(
                f"shape={tuple(frame.shape)} "
                f"sent={sent}",
                flush=True,
            )

            # ------------------------------------------------
            # NEXT FRAME TIME
            # ------------------------------------------------

            next_t += interval

            if next_t < now:
                next_t = now + interval

    except KeyboardInterrupt:

        print(
            "\nStopping...",
            flush=True,
        )

    finally:

        picam2.stop()
        picam2.close()

    return 0


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    sys.exit(main())