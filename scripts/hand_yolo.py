"""Small YOLO-World hand gate (not a component detector).

Implementation lives in `veriproc.clients.yolo_hand`. This module keeps the
old `from hand_yolo import YoloHandGate` import path for scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from veriproc.clients.yolo_hand import (  # noqa: E402
    HAND_YOLO_CLASSES,
    HAND_YOLO_CONF,
    HAND_YOLO_DIR,
    HAND_YOLO_NAME,
    HAND_YOLO_WEIGHTS,
    YoloHandGate,
)

__all__ = [
    "HAND_YOLO_CLASSES",
    "HAND_YOLO_CONF",
    "HAND_YOLO_DIR",
    "HAND_YOLO_NAME",
    "HAND_YOLO_WEIGHTS",
    "YoloHandGate",
]
