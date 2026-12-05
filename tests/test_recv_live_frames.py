import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import recv_live_frames as r  # noqa: E402


def test_rotate_right_jpeg_swaps_axes(tmp_path):
    img = np.zeros((40, 80, 3), np.uint8)
    img[0:8, -8:] = (0, 0, 255)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    out = r.rotate_right_jpeg(bytes(buf))
    assert out is not None
    data, shape = out
    assert shape[:2] == (80, 40)
    dest = tmp_path / "latest.jpeg"
    r.write_jpeg_atomic(dest, data)
    got = cv2.imread(str(dest))
    assert got is not None
    assert got.shape[:2] == (80, 40)
    # Original top-right block lands at bottom-right after 90° CW.
    patch = got[-8:, -8:]
    assert patch[:, :, 2].mean() > 80
    assert patch[:, :, 0].mean() < 80
