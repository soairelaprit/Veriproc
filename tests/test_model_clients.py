from __future__ import annotations

import io
import json
from unittest.mock import patch

import numpy as np

from veriproc.clients.codec import bgr_to_jpeg_b64, jpeg_b64_to_bgr
from veriproc.clients.httputil import join_url, post_json
from veriproc.clients.qwen_detect import HttpQwenDetectClient, make_qwen_client, parse_vl_json
from veriproc.clients.schemas import (
    DetectRequest,
    DetectResponse,
    HandRequest,
    HandResponse,
    VlBox,
)
from veriproc.clients.yolo_hand import HttpYoloHandClient, make_yolo_client

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import coach_assembly as c  # noqa: E402


FRAME = np.zeros((1280, 720, 3), np.uint8)
FRAME[:] = (30, 30, 30)


class FakeQwen:
    def __init__(self, detections: list[VlBox], hand: bool = False):
        self.detections = detections
        self.hand = hand
        self.detect_calls = 0
        self.hand_calls = 0

    def infer(self, request: DetectRequest) -> DetectResponse:
        self.detect_calls += 1
        assert request.image_jpeg_b64
        assert request.width == 720 and request.height == 1280
        return DetectResponse(detections=list(self.detections), model="fake-qwen")

    def infer_hand(self, request: HandRequest) -> HandResponse:
        self.hand_calls += 1
        return HandResponse(hand=self.hand, score=0.9 if self.hand else 0.01, model="fake-qwen")


def test_jpeg_roundtrip_keeps_shape():
    b64 = bgr_to_jpeg_b64(FRAME)
    out = jpeg_b64_to_bgr(b64)
    assert out.shape == FRAME.shape


def test_hand_request_json_roundtrip():
    req = HandRequest.from_bgr(FRAME, conf=0.05, classes=["hand"])
    again = HandRequest.from_dict(req.to_dict())
    assert again.width == 720 and again.height == 1280
    assert again.conf == 0.05
    resp = HandResponse(hand=True, score=0.4, model="yolov8s-worldv2")
    assert HandResponse.from_dict(resp.to_dict()).hand is True


def test_detect_response_from_qwen_json():
    data = {
        "model": "Qwen/Qwen3-VL-32B-Instruct",
        "detections": [{"bbox_2d": [100, 200, 400, 500], "label": "usb_uart"}],
    }
    resp = DetectResponse.from_dict(data)
    assert resp.detections[0].label == "usb_uart"
    assert resp.detections[0].bbox_2d[0] == 100


def test_parse_vl_json_fenced():
    text = '```json\n[{"bbox_2d": [1, 2, 3, 4], "label": "ic_dip8"}]\n```'
    assert parse_vl_json(text)[0]["label"] == "ic_dip8"


def test_api_sidecar_points_at_frame_files():
    data = c.api_sidecar(3, 1.0, "live.jpg", "overlay.jpg", {"hand": True})
    assert data["frame"] == 3
    assert data["live"] == "live.jpg"
    assert data["response"]["hand"] is True


def test_hits_from_vl_maps_usb_uart_to_c01():
    resp = DetectResponse(
        detections=[VlBox(bbox_2d=[358, 830, 650, 924], label="usb_uart")],
        model="fake",
    )
    hits = c.hits_from_vl(resp, FRAME)
    assert [h.uid for h in hits] == ["C01_usb_uart"]


def test_detector_sends_one_image_and_uses_json():
    fake = FakeQwen([VlBox(bbox_2d=[358, 830, 650, 924], label="usb_uart")])
    det = c.Qwen3VLDetector(fake, "Qwen/Qwen3-VL-32B-Instruct")
    hits = det.detect(FRAME)
    assert fake.detect_calls == 1
    assert hits[0].uid == "C01_usb_uart"


def test_make_clients_http_when_url_set():
    assert isinstance(make_yolo_client(url="http://127.0.0.1:8101"), HttpYoloHandClient)
    assert isinstance(make_qwen_client(url="http://127.0.0.1:8102"), HttpQwenDetectClient)


def test_http_yolo_posts_json_and_parses_response():
    payload = HandResponse(hand=True, score=0.33, model="yolov8s-worldv2").to_dict()

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        assert "image_jpeg_b64" in body
        assert req.full_url.endswith("/v1/hand")
        return _Resp(json.dumps(payload).encode("utf-8"))

    client = HttpYoloHandClient("http://yolo.example", conf=0.05)
    with patch("veriproc.clients.httputil.urllib.request.urlopen", side_effect=fake_urlopen):
        resp = client.infer(HandRequest.from_bgr(FRAME, conf=0.05))
    assert resp.hand is True
    assert resp.score == 0.33


def test_join_url():
    assert join_url("http://127.0.0.1:8102/", "/v1/detect") == "http://127.0.0.1:8102/v1/detect"


def test_post_json_rejects_non_object():
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch(
        "veriproc.clients.httputil.urllib.request.urlopen",
        return_value=_Resp(b"[1,2]"),
    ):
        try:
            post_json("http://x/v1/hand", {}, timeout=1)
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "object" in str(exc)
