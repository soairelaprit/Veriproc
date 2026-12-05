# Spec: YOLO and Qwen as separate one-image JSON APIs

Status: current as of 2026-10-01 ([ADR-0014](../adr/0014-model-json-apis.md),
[ADR-0016](../adr/0016-qwen-breadboard-bbox.md)).

![YOLO and Qwen model APIs](model_apis.png)

## Purpose

The live coach must not own the model runtimes. On every sampled frame it
sends **one JPEG** to a service and continues from **JSON**. YOLO-World
(hand gate) and Qwen3-VL-32B (component boxes) are **two APIs**, not one
combined model call.

Default backends still load the weights in-process (`Local*Client`) using
the same request/response objects. Point `--yolo-url` / `--qwen-url` at
HTTP when the services move out.

## Per-frame flow

```mermaid
flowchart TD
  frame["Live frame JPEG"] --> coach["Coach orchestrator"]
  coach -->|"POST /v1/hand<br/>{image_jpeg_b64, conf}"| yolo["YOLO-World API"]
  yolo -->|"{hand, score, boxes}"| gate{hand on last board?}
  gate -->|yes| keep["Keep frame<br/>no boxes, scores frozen"]
  gate -->|no| qwen["Qwen3-VL-32B API"]
  qwen -->|"{detections: [{bbox_2d, label}]}<br/>incl. breadboard"| map["Coach maps labels to C01–C08<br/>board pose from breadboard box<br/>freeze on POSITION OK<br/>overlay + summary"]
```

YOLO always runs first on the full still. Qwen is skipped **only** if a
hand box overlaps the last `breadboard` AABB ([ADR-0019](../adr/0019-hand-on-board-skip-qwen.md)).

## JSON contracts

### YOLO-World hand API — `POST {--yolo-url}/v1/hand`

Schema `veriproc.yolo.hand.v1`.

Request:

```json
{
  "schema": "veriproc.yolo.hand.v1",
  "image_jpeg_b64": "<jpeg>",
  "width": 720,
  "height": 1280,
  "conf": 0.05,
  "classes": ["hand", "finger", "wrist", "arm", "glove", "person"]
}
```

Response:

```json
{
  "schema": "veriproc.yolo.hand.v1",
  "hand": true,
  "score": 0.42,
  "model": "yolov8s-worldv2",
  "boxes": [{"xyxy": [10, 20, 80, 120], "label": "hand", "conf": 0.42}]
}
```

`hand` is true if `score >= conf`. Coach does not send this JPEG to Qwen.

### Qwen detect API — `POST {--qwen-url}/v1/detect`

Schema `veriproc.qwen.detect.v1`. Model: `Qwen/Qwen3-VL-32B-Instruct` only.

Request:

```json
{
  "schema": "veriproc.qwen.detect.v1",
  "image_jpeg_b64": "<jpeg>",
  "width": 720,
  "height": 1280,
  "model": "Qwen/Qwen3-VL-32B-Instruct",
  "prompt": "…"
}
```

Response:

```json
{
  "schema": "veriproc.qwen.detect.v1",
  "model": "Qwen/Qwen3-VL-32B-Instruct",
  "detections": [
    {"bbox_2d": [80, 40, 920, 980], "label": "breadboard"},
    {"bbox_2d": [120, 800, 640, 940], "label": "usb_uart"}
  ]
}
```

`bbox_2d` is normalized 0–1000. Labels are class names only (no `Cxx`, no
holes), plus **`breadboard`** for pose ([ADR-0016](../adr/0016-qwen-breadboard-bbox.md)).
The prompt asks for `breadboard` and the **current gold STEP class** only
(`max_new_tokens` 320). Empty board is `"detections": []` or only `breadboard`.
The coach maps part labels onto gold unique ids, warps PLACE HERE from board
`(u, v)`, and freezes a STEP when POSITION is OK ([ADR-0018](../adr/0018-position-gate-mask-placed.md)).
Seated parts are painted cream on the JPEG before this POST.

Optional Qwen-only hand fallback: `POST /v1/hand` on the same Qwen base
(`--hand-backend qwen`). Default hand gate is still YOLO.

## Code

| Piece | Path |
| --- | --- |
| JPEG encode / decode | `src/veriproc/clients/codec.py` |
| Request / response dataclasses | `src/veriproc/clients/schemas.py` |
| YOLO client (local + HTTP) | `src/veriproc/clients/yolo_hand.py` |
| Qwen client (local + HTTP) | `src/veriproc/clients/qwen_detect.py` |
| Coach (JSON → uids → overlay) | `scripts/coach_assembly.py` |

```bash
# in-process (today)
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 1 --one-per-step --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct

# later, models served elsewhere
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --yolo-url http://127.0.0.1:8101 --qwen-url http://127.0.0.1:8102
```

Do not use YOLO for component class / boxes. Default VL is 32B; 8B only with
`--model Qwen/Qwen3-VL-8B-Instruct`. Never 7B. Run flags:
[coach_cli.md](coach_cli.md).
