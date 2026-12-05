"""JPEG <-> base64 for the one-image JSON APIs."""

from __future__ import annotations

import base64

import cv2
import numpy as np

JPEG_QUALITY = 95


def bgr_to_jpeg_bytes(frame: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to encode frame as JPEG")
    return bytes(buf)


def bgr_to_jpeg_b64(frame: np.ndarray, quality: int = JPEG_QUALITY) -> str:
    return base64.b64encode(bgr_to_jpeg_bytes(frame, quality=quality)).decode("ascii")


def jpeg_b64_to_bgr(data: str) -> np.ndarray:
    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode JPEG image from request")
    return frame
