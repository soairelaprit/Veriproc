"""JSON contracts for the YOLO hand API and the Qwen detect API.

Each call is one JPEG in, one JSON object out. Coach scoring stays local.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from veriproc.clients.codec import bgr_to_jpeg_b64, jpeg_b64_to_bgr

HAND_SCHEMA = "veriproc.yolo.hand.v1"
DETECT_SCHEMA = "veriproc.qwen.detect.v1"


@dataclass
class HandBox:
    xyxy: list[float]
    label: str
    conf: float

    def to_dict(self) -> dict:
        return {"xyxy": [float(v) for v in self.xyxy], "label": self.label, "conf": float(self.conf)}

    @classmethod
    def from_dict(cls, data: dict) -> HandBox:
        xyxy = data.get("xyxy") or data.get("bbox") or []
        return cls(
            xyxy=[float(v) for v in xyxy],
            label=str(data.get("label") or data.get("class") or ""),
            conf=float(data.get("conf") or data.get("score") or 0.0),
        )


@dataclass
class HandRequest:
    image_jpeg_b64: str
    width: int
    height: int
    conf: float
    classes: list[str] = field(default_factory=list)
    schema: str = HAND_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "image_jpeg_b64": self.image_jpeg_b64,
            "width": int(self.width),
            "height": int(self.height),
            "conf": float(self.conf),
            "classes": list(self.classes),
        }

    def decode_bgr(self) -> np.ndarray:
        return jpeg_b64_to_bgr(self.image_jpeg_b64)

    @classmethod
    def from_bgr(cls, frame: np.ndarray, conf: float, classes: list[str] | None = None) -> HandRequest:
        h, w = frame.shape[:2]
        return cls(
            image_jpeg_b64=bgr_to_jpeg_b64(frame),
            width=int(w),
            height=int(h),
            conf=float(conf),
            classes=list(classes or []),
        )

    @classmethod
    def from_dict(cls, data: dict) -> HandRequest:
        return cls(
            image_jpeg_b64=str(data["image_jpeg_b64"]),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            conf=float(data.get("conf") or 0.05),
            classes=list(data.get("classes") or []),
            schema=str(data.get("schema") or HAND_SCHEMA),
        )


@dataclass
class HandResponse:
    hand: bool
    score: float
    model: str = ""
    boxes: list[HandBox] = field(default_factory=list)
    schema: str = HAND_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "hand": bool(self.hand),
            "score": float(self.score),
            "model": self.model,
            "boxes": [b.to_dict() for b in self.boxes],
        }

    @classmethod
    def from_dict(cls, data: dict) -> HandResponse:
        boxes = [HandBox.from_dict(b) for b in data.get("boxes") or [] if isinstance(b, dict)]
        return cls(
            hand=bool(data.get("hand")),
            score=float(data.get("score") or 0.0),
            model=str(data.get("model") or ""),
            boxes=boxes,
            schema=str(data.get("schema") or HAND_SCHEMA),
        )


@dataclass
class VlBox:
    bbox_2d: list[float]
    label: str

    def to_dict(self) -> dict:
        return {"bbox_2d": [float(v) for v in self.bbox_2d], "label": self.label}

    @classmethod
    def from_dict(cls, data: dict) -> VlBox:
        bbox = data.get("bbox_2d") or data.get("bbox") or []
        lab = str(data.get("label") or data.get("class") or "").strip()
        return cls(bbox_2d=[float(v) for v in bbox], label=lab)


@dataclass
class DetectRequest:
    image_jpeg_b64: str
    width: int
    height: int
    model: str
    prompt: str = ""
    schema: str = DETECT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "image_jpeg_b64": self.image_jpeg_b64,
            "width": int(self.width),
            "height": int(self.height),
            "model": self.model,
            "prompt": self.prompt,
        }

    def decode_bgr(self) -> np.ndarray:
        return jpeg_b64_to_bgr(self.image_jpeg_b64)

    @classmethod
    def from_bgr(cls, frame: np.ndarray, model: str, prompt: str = "") -> DetectRequest:
        h, w = frame.shape[:2]
        return cls(
            image_jpeg_b64=bgr_to_jpeg_b64(frame),
            width=int(w),
            height=int(h),
            model=model,
            prompt=prompt,
        )

    @classmethod
    def from_dict(cls, data: dict) -> DetectRequest:
        return cls(
            image_jpeg_b64=str(data["image_jpeg_b64"]),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            model=str(data.get("model") or ""),
            prompt=str(data.get("prompt") or ""),
            schema=str(data.get("schema") or DETECT_SCHEMA),
        )


@dataclass
class DetectResponse:
    detections: list[VlBox]
    model: str = ""
    schema: str = DETECT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "model": self.model,
            "detections": [d.to_dict() for d in self.detections],
        }

    @classmethod
    def from_dict(cls, data: dict) -> DetectResponse:
        raw = data.get("detections")
        if raw is None:
            raw = data.get("boxes") or []
        detections = [VlBox.from_dict(item) for item in raw if isinstance(item, dict)]
        return cls(
            detections=detections,
            model=str(data.get("model") or ""),
            schema=str(data.get("schema") or DETECT_SCHEMA),
        )
