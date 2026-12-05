"""Qwen3-VL detector as a one-image JSON client.

POST one JPEG, get `{detections: [{bbox_2d, label}, ...]}` back. Default
backend loads Qwen3-VL-32B in-process. `--qwen-url` swaps that for HTTP later.
`--qwen-api` sends the same prompts to the shared Qwen API server instead, so the
coach can run on a machine with no GPU. Two ways to call it:
  upload  the team's Qwen API: multipart `images` + `prompt` to POST /generate (default)
  chat    OpenAI-style POST /v1/chat/completions (plain vLLM)
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Protocol

from veriproc.clients.httputil import get_json, join_url, post_json
from veriproc.clients.schemas import (
    DetectRequest,
    DetectResponse,
    HandRequest,
    HandResponse,
    VlBox,
)

HF_CACHE = Path("/home/jl_fs/hf")
DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
HAND_THR = 0.5
QWEN_HTTP_TIMEOUT = 180.0
QWEN_API_TIMEOUT = 60.0
QWEN_API_STYLES = ("upload", "chat")
QWEN_UPLOAD_PATH = "/generate"
# Where an upload-style reply may keep the answer text, checked in this order.
REPLY_KEYS = ("text", "response", "output", "answer", "generated_text", "result", "content", "prediction")

# The parts of the station's PCB, named and described from Electronic_Parts_Guide.pdf (2026-12-04):
# what the camera sees from above. The gold builder names parts with these labels; a gold's own
# hints (gold.json) are added on top when it is used.
CLASS_HINTS = {
    "hx711_module": (
        "hx711_module: the biggest board - green rectangle (about 34x21 mm) with a black 16-leg chip in the middle, a row of 6 pins at one short end and 4 at the other, two round holes"
    ),
    "logic_level_converter": (
        "logic_level_converter: the smallest board - blue, almost square (about 16x13 mm), 4 tiny black transistors, a row of 6 pin holes on each long side"
    ),
    "ads1220_module": (
        "ads1220_module: purple square board (about 22x22 mm) with a black chip in the centre and a row of 8 pin holes on each side"
    ),
    "lc_filter_module": (
        "lc_filter_module: small green rectangle (about 20x9 mm) with a grey square metal inductor marked 100 in the middle and gold pads at both ends, no pins"
    ),
    "capacitor_470uf_25v": (
        "capacitor_470uf_25v: big orange capacitor standing upright (about 10 mm wide), seen from above as an orange ring around a silver top"
    ),
    "10_uf_25v_capacitor": (
        "10_uf_25v_capacitor: the smallest part - thin black capacitor standing upright (about 5 mm wide), seen from above as a small black ring around a silver top"
    ),
}
BOARD_LABEL = "breadboard"
BOARD_HINT = (
    "breadboard: the whole cream/white solderless board rectangle including both "
    "power rails; tight to the plastic, not the table"
)


def detect_prompt(labels: list[str] | None = None, include_board: bool = True) -> str:
    """Short detect prompt. Always asks for the board box; `labels` limits parts."""
    order = list(CLASS_HINTS)
    if labels is None:
        labs = order
    else:
        labs = [lab for lab in labels if lab in CLASS_HINTS]
    lines = []
    if include_board:
        lines.append(f"- {BOARD_HINT}")
    lines.extend(f"- {CLASS_HINTS[lab]}" for lab in labs)
    example = BOARD_LABEL if include_board else (labs[0] if labs else BOARD_LABEL)
    board = "One breadboard box if the board is visible. " if include_board else ""
    return (
        "Top-down photo. Return JSON boxes for:\n"
        f"{chr(10).join(lines)}\n"
        f"{board}One box per part. "
        "No holes, table, or fingers. Empty parts → omit them. "
        f'JSON only: [{{"bbox_2d":[x1,y1,x2,y2],"label":"{example}"}},...]. '
        "bbox_2d is 0-1000 of this image."
    )


DETECT_PROMPT = detect_prompt()

HAND_PROMPT = (
    "Look carefully at the whole image, including the edges and corners. "
    "Is any part of a human body visible, such as a hand, finger, palm, wrist, arm, "
    "or skin, even if it is only partially visible, blurred, or gloved? "
    "Answer with a single word: yes or no."
)


def parse_vl_json(text: str) -> list[dict]:
    text = text.strip()
    if text in ("[]", ""):
        return []
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < 0:
        return []
    raw = text[start : end + 1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raw = re.sub(r",\s*]", "]", raw)
        data = json.loads(raw)
    return data if isinstance(data, list) else []


def boxes_from_text(text: str) -> list[VlBox]:
    """Qwen reply text → boxes with a label and four coordinates."""
    detections = []
    for item in parse_vl_json(text):
        if not isinstance(item, dict):
            continue
        box = VlBox.from_dict(item)
        if len(box.bbox_2d) != 4 or not box.label:
            continue
        detections.append(box)
    return detections


def _logsumexp(values: list[float]) -> float:
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def hand_probability(choice: dict) -> float:
    """P(yes) for HAND_PROMPT from one chat choice.

    Same idea as the local model's yes/no logits: the first answer token's top
    logprobs, yes against no. A server that returns no logprobs falls back to the
    answer text (yes → 1.0, anything else → 0.0).
    """
    content = (choice.get("logprobs") or {}).get("content") or []
    if content and isinstance(content[0], dict):
        yes, no = [], []
        for alt in content[0].get("top_logprobs") or []:
            word = str(alt.get("token", "")).strip().lower()
            if word == "yes":
                yes.append(float(alt["logprob"]))
            elif word == "no":
                no.append(float(alt["logprob"]))
        if yes and no:
            return 1.0 / (1.0 + math.exp(_logsumexp(no) - _logsumexp(yes)))
        if yes or no:
            return 1.0 if yes else 0.0
    text = str((choice.get("message") or {}).get("content") or "").strip().lower()
    return 1.0 if text.startswith("yes") else 0.0


class QwenDetectClient(Protocol):
    def infer(self, request: DetectRequest) -> DetectResponse:
        ...

    def infer_hand(self, request: HandRequest) -> HandResponse:
        ...


class LocalQwenDetectClient:
    """Same JSON contract as HTTP, running Qwen3-VL in this process."""

    def __init__(self, model_id: str = DEFAULT_MODEL):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        os.environ.setdefault("HF_HOME", str(HF_CACHE))
        print(f"Loading detector {model_id} …", flush=True)
        self.model_id = model_id
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            cache_dir=str(HF_CACHE),
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=str(HF_CACHE))
        tok = self.processor.tokenizer
        self._yes_ids = self._answer_ids(tok, ("yes",))
        self._no_ids = self._answer_ids(tok, ("no",))
        print("Detector ready", flush=True)

    @staticmethod
    def _answer_ids(tokenizer, words) -> list[int]:
        ids = set()
        for w in words:
            for variant in (w, w.capitalize(), " " + w, " " + w.capitalize()):
                toks = tokenizer.encode(variant, add_special_tokens=False)
                if len(toks) == 1:
                    ids.add(toks[0])
        return sorted(ids)

    def _pil(self, request_image_bgr):
        import cv2
        from PIL import Image

        rgb = cv2.cvtColor(request_image_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def infer(self, request: DetectRequest) -> DetectResponse:
        import torch

        frame = request.decode_bgr()
        prompt = request.prompt or DETECT_PROMPT
        pil = self._pil(frame)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[pil], padding=True, return_tensors="pt")
        inputs = inputs.to(next(self.model.parameters()).device)
        print("Awaiting a response from VLM …", flush=True)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=900)
        dt = time.perf_counter() - t0
        trimmed = out[0, inputs.input_ids.shape[1] :]
        print(f"VLM response received  ({dt:.1f}s)", flush=True)
        resp = self.processor.decode(trimmed, skip_special_tokens=True)
        return DetectResponse(detections=boxes_from_text(resp), model=self.model_id)

    def infer_hand(self, request: HandRequest) -> HandResponse:
        import torch

        frame = request.decode_bgr()
        thr = float(request.conf if request.conf else HAND_THR)
        pil = self._pil(frame)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": HAND_PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[pil], padding=True, return_tensors="pt")
        inputs = inputs.to(next(self.model.parameters()).device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[:, -1, :].float()
        yes = torch.logsumexp(logits[:, self._yes_ids], dim=-1)
        no = torch.logsumexp(logits[:, self._no_ids], dim=-1)
        p_yes = float(torch.sigmoid(yes - no).item())
        return HandResponse(hand=p_yes >= thr, score=p_yes, model=self.model_id, boxes=[])


class HttpQwenDetectClient:
    """POST one JPEG to a Qwen detect API, receive JSON."""

    def __init__(self, base_url: str, model_id: str = DEFAULT_MODEL, timeout: float = QWEN_HTTP_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout = float(timeout)
        print(f"Qwen detect API {join_url(self.base_url, '/v1/detect')} model={model_id}", flush=True)

    def infer(self, request: DetectRequest) -> DetectResponse:
        payload = request.to_dict()
        payload.setdefault("model", self.model_id)
        payload.setdefault("prompt", DETECT_PROMPT)
        data = post_json(join_url(self.base_url, "/v1/detect"), payload, timeout=self.timeout)
        resp = DetectResponse.from_dict(data)
        if not resp.model:
            resp.model = self.model_id
        return resp

    def infer_hand(self, request: HandRequest) -> HandResponse:
        data = post_json(join_url(self.base_url, "/v1/hand"), request.to_dict(), timeout=self.timeout)
        resp = HandResponse.from_dict(data)
        if not resp.model:
            resp.model = self.model_id
        return resp


class QwenApiClient:
    """Qwen3-VL behind an OpenAI-style chat API (`POST /v1/chat/completions`).

    Same prompts and same reply parsing as LocalQwenDetectClient: one JPEG plus
    DETECT_PROMPT for boxes, one JPEG plus HAND_PROMPT (one token, logprobs) for
    the hand gate. Nothing loads on this machine.
    """

    def __init__(self, base_url: str, model_id: str = DEFAULT_MODEL, timeout: float = QWEN_API_TIMEOUT):
        url = base_url.rstrip("/")
        self.url = url if url.endswith("/chat/completions") else join_url(url, "/v1/chat/completions")
        self.timeout = float(timeout)
        self.model_id = self._served_model(model_id)
        print(f"Qwen API {self.url} model={self.model_id}", flush=True)

    def _served_model(self, wanted: str) -> str:
        """`wanted` if the server lists it, else the first model it serves."""
        models_url = self.url[: -len("/chat/completions")] + "/models"
        try:
            data = get_json(models_url, timeout=min(self.timeout, 10.0))
        except RuntimeError as exc:
            print(f"Qwen API model list unavailable ({exc}); asking for {wanted}", flush=True)
            return wanted
        ids = [str(m["id"]) for m in data.get("data") or [] if isinstance(m, dict) and m.get("id")]
        if not ids or wanted in ids:
            return wanted
        print(f"Qwen API serves {ids}, not {wanted}; using {ids[0]}", flush=True)
        return ids[0]

    def _chat(self, image_jpeg_b64: str, prompt: str, **extra) -> dict:
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_jpeg_b64}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0,
            **extra,
        }
        data = post_json(self.url, payload, timeout=self.timeout)
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"POST {self.url} returned no choices")
        return choices[0]

    def infer(self, request: DetectRequest) -> DetectResponse:
        print("Awaiting a response from Qwen API …", flush=True)
        t0 = time.perf_counter()
        choice = self._chat(request.image_jpeg_b64, request.prompt or DETECT_PROMPT, max_tokens=900)
        print(f"Qwen API response received  ({time.perf_counter() - t0:.1f}s)", flush=True)
        text = str((choice.get("message") or {}).get("content") or "")
        return DetectResponse(detections=boxes_from_text(text), model=self.model_id)

    def infer_hand(self, request: HandRequest) -> HandResponse:
        thr = float(request.conf if request.conf else HAND_THR)
        choice = self._chat(request.image_jpeg_b64, HAND_PROMPT, max_tokens=1, logprobs=True, top_logprobs=20)
        p_yes = hand_probability(choice)
        return HandResponse(hand=p_yes >= thr, score=p_yes, model=self.model_id, boxes=[])


def reply_text(data: dict) -> str:
    """Answer text from an upload-style reply: first known key holding text, one level deep."""
    for key in REPLY_KEYS:
        if isinstance(data.get(key), str):
            return data[key]
    for key in REPLY_KEYS:
        if isinstance(data.get(key), dict):
            try:
                return reply_text(data[key])
            except RuntimeError:
                pass
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg.get("content"), str):
            return msg["content"]
        if isinstance(choices[0].get("text"), str):
            return choices[0]["text"]
    raise RuntimeError(f"no answer text in the Qwen API reply (keys: {sorted(data)})")


class QwenUploadClient:
    """The team's Qwen API (Qwen3-VL-8B-Instruct-FP8 wrapper), the one the bottle API uses.

    POST <base>/generate   images=<JPEG>  prompt=<text>  max_new_tokens=<n>  temperature=0
    -> JSON with the answer text. Field names are the server's own (its /openapi.json).
    Same prompts and same reply parsing as the local model. QWEN_API_KEY in the
    environment is sent as x-api-key, for when the server turns auth on.
    """

    def __init__(
        self,
        base_url: str,
        path: str = QWEN_UPLOAD_PATH,
        model_id: str = DEFAULT_MODEL,
        timeout: float = QWEN_API_TIMEOUT,
    ):
        import requests  # only this backend needs it

        self._requests = requests
        self.url = join_url(base_url, path)
        self.model_id = model_id
        self.timeout = float(timeout)
        print(f"Qwen API (upload) {self.url} model={model_id}", flush=True)

    def _ask(self, image_jpeg_b64: str, prompt: str, max_tokens: int) -> str:
        files = {"images": ("frame.jpg", base64.b64decode(image_jpeg_b64), "image/jpeg")}
        data = {"prompt": prompt, "max_new_tokens": str(int(max_tokens)), "temperature": "0"}
        key = os.environ.get("QWEN_API_KEY", "").strip()
        headers = {"x-api-key": key} if key else {}
        try:
            resp = self._requests.post(self.url, data=data, files=files, headers=headers, timeout=self.timeout)
        except self._requests.RequestException as exc:
            raise RuntimeError(f"POST {self.url} failed: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(f"POST {self.url} failed HTTP {resp.status_code}: {resp.text[:1000]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"POST {self.url} did not return JSON") from exc
        if not isinstance(body, dict):
            raise RuntimeError(f"POST {self.url} JSON root must be an object")
        return reply_text(body)

    def infer(self, request: DetectRequest) -> DetectResponse:
        print("Awaiting a response from Qwen API …", flush=True)
        t0 = time.perf_counter()
        text = self._ask(request.image_jpeg_b64, request.prompt or DETECT_PROMPT, max_tokens=900)
        print(f"Qwen API response received  ({time.perf_counter() - t0:.1f}s)", flush=True)
        return DetectResponse(detections=boxes_from_text(text), model=self.model_id)

    def infer_hand(self, request: HandRequest) -> HandResponse:
        thr = float(request.conf if request.conf else HAND_THR)
        text = self._ask(request.image_jpeg_b64, HAND_PROMPT, max_tokens=1)
        p_yes = hand_probability({"message": {"content": text}})
        return HandResponse(hand=p_yes >= thr, score=p_yes, model=self.model_id, boxes=[])


def make_qwen_client(
    url: str | None = None,
    model_id: str = DEFAULT_MODEL,
    api_url: str | None = None,
    api_style: str = "upload",
    api_path: str | None = None,
) -> QwenDetectClient:
    if api_url:
        if api_style == "chat":
            return QwenApiClient(join_url(api_url, api_path) if api_path else api_url, model_id=model_id)
        if api_style != "upload":
            raise ValueError(f"unknown Qwen API style {api_style!r}, use one of {QWEN_API_STYLES}")
        return QwenUploadClient(api_url, path=api_path or QWEN_UPLOAD_PATH, model_id=model_id)
    if url:
        return HttpQwenDetectClient(url, model_id=model_id)
    return LocalQwenDetectClient(model_id)
