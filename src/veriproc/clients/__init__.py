"""One-image JSON clients for the YOLO hand gate and Qwen detector APIs."""

from veriproc.clients.qwen_detect import (
    DETECT_PROMPT,
    HAND_PROMPT,
    HttpQwenDetectClient,
    LocalQwenDetectClient,
    make_qwen_client,
)
from veriproc.clients.schemas import (
    DetectRequest,
    DetectResponse,
    HandBox,
    HandRequest,
    HandResponse,
    VlBox,
)
from veriproc.clients.yolo_hand import (
    HAND_YOLO_CLASSES,
    HAND_YOLO_CONF,
    HAND_YOLO_NAME,
    HttpYoloHandClient,
    LocalYoloHandClient,
    YoloHandGate,
    make_yolo_client,
)

__all__ = [
    "DETECT_PROMPT",
    "HAND_PROMPT",
    "HAND_YOLO_CLASSES",
    "HAND_YOLO_CONF",
    "HAND_YOLO_NAME",
    "DetectRequest",
    "DetectResponse",
    "HandBox",
    "HandRequest",
    "HandResponse",
    "HttpQwenDetectClient",
    "HttpYoloHandClient",
    "LocalQwenDetectClient",
    "LocalYoloHandClient",
    "VlBox",
    "YoloHandGate",
    "make_qwen_client",
    "make_yolo_client",
]
