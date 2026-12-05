# ADR-0018: Position gate, loose holes, mask seated parts

- **Status:** Accepted
- **Date:** 2026-10-01
- **Deciders:** Veriproc team
- **Amends:** [ADR-0012](0012-ignore-already-placed-detections.md) (also
  hide seated pixels from Qwen)
- **Related:** [ADR-0010](0010-coach-bar-chrome.md) (POS/ROT pills),
  [ADR-0016](0016-qwen-breadboard-bbox.md) (current-class detect),
  [ADR-0020](0020-coach-cli-source-iou-reset.md) (`--iou` CLI)

## Context

Live Pi coaching froze a STEP on the first clean sight, including a
**wrong POSITION**, then asked for the next class. A seated DIP still
failed a tight `(u, v)` IoU because the Qwen board box and the VL DIP
box were slightly off gold. **ROTATION** used a crop HSV heuristic (UART:
right half darker), not Qwen, so a correctly facing UART blocked STEP 1.
When the prompt asked only for `ic_dip8`, Qwen boxed the **SOIC on the
UART**.

## Decision

1. **POSITION is the only advance gate.** Freeze the STEP and move the
   chip when `placed_ok` is true. Keep rescoring POSITION on later clean
   frames until then. **ROTATION is scored and shown** (dialog pill,
   summary) but **does not** hold the chip.
2. **POSITION is IoU of the gold component box and the Qwen box.** Warp
   the gold `Cxx` box onto the live still, then `iou(qwen_xyxy, gold_xyxy)
   >= --iou` (default **0.8**). That is the same rectangle as PLACE HERE.
   Not the breadboard box. No center-distance fallback.
3. **Do not detect on seated parts.** Before Qwen, paint frozen regions
   cream (last live box and/or warped gold `uv`, padded). After JSON,
   drop a new-class box that still overlaps those regions. Overlay uses
   the unmasked camera still.

Qwen still returns class + `bbox_2d`. HSV orientation is unchanged.

## Alternatives considered

- **Block on POS and ROT** — UART HSV false red stuck STEP 1.
- **Ignore UART boxes only by uid** — Qwen still labels the UART IC as
  `ic_dip8` (a different uid).
- **Tight hole IoU** — live DIP on gold holes still failed uv warp jitter.

## Consequences

- `place_step` / `advance` freeze on POSITION only.
- `mask_placed_regions` + `hits_not_on_placed` in `coach_assembly.py`.
- Live summary (`len(frozen) >= 8`) means eight POSITION-OK steps.
