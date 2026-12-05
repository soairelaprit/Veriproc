# ADR-0014: YOLO and Qwen as one-image JSON APIs

- **Status:** Accepted
- **Date:** 2026-09-29
- **Deciders:** Veriproc team
- **Related:** [ADR-0007](0007-qwen3-vl-32b.md) (32B VL),
  [ADR-0011](0011-yolo-hand-gate.md) (YOLO hand gate),
  [ADR-0016](0016-qwen-breadboard-bbox.md) (detect also returns `breadboard`)

## Context

`coach_assembly.py` loaded YOLOv8s-Worldv2 and Qwen3-VL-32B in the same
process and called their Python objects directly. Moving Qwen (and later
YOLO) behind an HTTP service would have required rewriting the frame loop.
The coach already only needs **one image in** and **structured boxes /
hand flags out**. Scoring, gold ids, overlay, and the MP4 stay local.

## Decision

1. Treat **YOLO-World** and **Qwen3-VL-32B** as **two separate APIs**.
   Coach never calls Ultralytics or Transformers except through a client.
2. Each call is **one JPEG** (`image_jpeg_b64`) and **one JSON object**
   back. Schemas:
   - `veriproc.yolo.hand.v1` — `POST /v1/hand` → `{hand, score, boxes}`
   - `veriproc.qwen.detect.v1` — `POST /v1/detect` → `{detections:[{bbox_2d,label}]}`
3. Per frame: encode JPEG → YOLO API first. If `hand` is true, skip Qwen
   and freeze scores. If false, POST the same JPEG to the Qwen API, then
   map JSON labels onto `C01`–`C08` and score POSITION / ROTATION in the
   coach.
4. **Local\*Client** implements that contract in-process (current default).
   **Http\*Client** POSTs to `--yolo-url` / `--qwen-url`. The HTTP servers
   themselves are follow-up work; the coach is already shaped for them.
5. Qwen remains `Qwen/Qwen3-VL-32B-Instruct` only. YOLO is not a component
   detector.

## Alternatives considered

- **Keep in-process Python calls** — simpler today; blocks moving 32B off
  the coach machine.
- **One combined vision API** — couples hand skip to 32B GPU time again.
- **gRPC / protobuf** — extra stack; JSON is enough for one JPEG per call.

## Consequences

- Clients live in `src/veriproc/clients/`. Flow:
  [docs/spec/model_apis.md](../spec/model_apis.md)
  ([diagram](../spec/model_apis.png)).
- Coach CLI: `--yolo-url`, `--qwen-url`. Offline hand filter uses the same
  YOLO client (`--yolo-url`).
- Serving the actual FastAPI/Triton processes is not in this ADR.
