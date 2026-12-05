"""YOLO-World hand gate as a one-image JSON client.

POST one JPEG, get `{hand, score, boxes}` back. Default backend loads
YOLOv8s-Worldv2 in-process. `--yolo-url` swaps that for HTTP later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from veriproc.clients.httputil import join_url, post_json
from veriproc.clients.schemas import HandBox, HandRequest, HandResponse

HAND_YOLO_DIR = Path("/home/jl_fs/hf/yolo")
HAND_YOLO_WEIGHTS = HAND_YOLO_DIR / "yolov8s-worldv2.pt"
HAND_YOLO_NAME = "yolov8s-worldv2"
HAND_YOLO_CLASSES = ["hand", "finger", "wrist", "arm", "glove", "person"]
HAND_YOLO_CONF = 0.05
HAND_HTTP_TIMEOUT = 10.0


def _ensure_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return path
    from ultralytics import YOLO

    cwd = Path.cwd()
    try:
        import os

        os.chdir(path.parent)
        YOLO(path.name)
    finally:
        os.chdir(cwd)
    if not path.is_file():
        raise FileNotFoundError(f"Failed to download {path.name} into {path.parent}")
    return path


class YoloHandGate:
    """Ultralytics wrapper. Prefer YoloHandClient for coach/filter call sites."""

    def __init__(self, weights: Path | str | None = None, conf: float = HAND_YOLO_CONF):
        from ultralytics import YOLO

        self.conf = float(conf)
        self.weights = _ensure_weights(Path(weights) if weights else HAND_YOLO_WEIGHTS)
        print(f"Loading hand gate {HAND_YOLO_NAME} ({self.weights}) conf={self.conf} …", flush=True)
        self.model = YOLO(str(self.weights))
        self.model.set_classes(list(HAND_YOLO_CLASSES))
        print("Hand gate ready", flush=True)

    def predict_boxes(self, frame: np.ndarray) -> list[HandBox]:
        floor = min(0.01, self.conf)
        result = self.model.predict(frame, conf=floor, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        out: list[HandBox] = []
        names = result.names or {}
        for i in range(len(boxes)):
            xyxy = [float(v) for v in boxes.xyxy[i].tolist()]
            conf = float(boxes.conf[i].item())
            cls_i = int(boxes.cls[i].item()) if boxes.cls is not None else -1
            label = str(names.get(cls_i) or (HAND_YOLO_CLASSES[cls_i] if 0 <= cls_i < len(HAND_YOLO_CLASSES) else "hand"))
            out.append(HandBox(xyxy=xyxy, label=label, conf=conf))
        return out

    def score(self, frame: np.ndarray) -> float:
        boxes = self.predict_boxes(frame)
        return max((b.conf for b in boxes), default=0.0)

    def present(self, frame: np.ndarray) -> bool:
        return self.score(frame) >= self.conf


class YoloHandClient(Protocol):
    def infer(self, request: HandRequest) -> HandResponse:
        ...


class LocalYoloHandClient:
    """Same JSON contract as HTTP, running YOLO in this process."""

    def __init__(self, weights: Path | str | None = None, conf: float = HAND_YOLO_CONF):
        self.conf = float(conf)
        self.gate = YoloHandGate(weights=weights, conf=self.conf)

    def infer(self, request: HandRequest) -> HandResponse:
        frame = request.decode_bgr()
        conf = float(request.conf if request.conf else self.conf)
        boxes = self.gate.predict_boxes(frame)
        score = max((b.conf for b in boxes), default=0.0)
        return HandResponse(
            hand=score >= conf,
            score=score,
            model=HAND_YOLO_NAME,
            boxes=boxes,
        )


class HttpYoloHandClient:
    """POST one JPEG to a YOLO-World hand API, receive JSON."""

    def __init__(self, base_url: str, conf: float = HAND_YOLO_CONF, timeout: float = HAND_HTTP_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.conf = float(conf)
        self.timeout = float(timeout)
        print(f"YOLO hand API {join_url(self.base_url, '/v1/hand')} conf={self.conf}", flush=True)

    def infer(self, request: HandRequest) -> HandResponse:
        payload = request.to_dict()
        payload.setdefault("conf", self.conf)
        payload.setdefault("classes", list(HAND_YOLO_CLASSES))
        data = post_json(join_url(self.base_url, "/v1/hand"), payload, timeout=self.timeout)
        return HandResponse.from_dict(data)


def make_yolo_client(
    url: str | None = None,
    conf: float = HAND_YOLO_CONF,
    weights: Path | str | None = None,
) -> YoloHandClient:
    if url:
        return HttpYoloHandClient(url, conf=conf)
    return LocalYoloHandClient(weights=weights, conf=conf)
