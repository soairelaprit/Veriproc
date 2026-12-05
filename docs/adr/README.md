# Architecture Decision Records

An ADR captures one significant decision: the context, the choice made, and its consequences.

## When to write one

- Choosing or changing a model architecture, framework, or major dependency
- Dataset format, labeling, or storage decisions
- Deployment target, serving approach, or API contract changes
- Anything a future contributor would ask "why did we do it this way?"

## How to add one

1. Copy `template.md` to `NNNN-short-title.md` using the next number.
2. Fill it in and set status to `Proposed`, then `Accepted` once agreed.
3. Never rewrite an accepted ADR; supersede it with a new one and update both statuses.
4. Add it to the index below and to the "Key decisions" list in `AGENTS.md`.

## Index

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-qwen-hand-frame-filter.md) | Filter hand frames (procedure) | Accepted (model → ADR-0011) |
| [0003](0003-component-class-codes.md) | Breadboard component class codes | Accepted |
| [0004](0004-assembly-step-log.md) | Chronological assembly step log | Accepted |
| [0005](0005-gold-log-and-compare-reports.md) | Gold log and visual compare reports | Accepted |
| [0006](0006-live-coach-qwen3-vl.md) | Live coach video with Qwen3-VL detections | Superseded by 0007 |
| [0007](0007-qwen3-vl-32b.md) | Qwen3-VL-32B for coach VL | Accepted (hands → 0011) |
| [0008](0008-coach-overlay-chrome.md) | Coach overlay chrome (green/red, same-row labels) | Accepted |
| [0009](0009-single-current-step-bar.md) | Single current-step coach bar | Accepted (chrome → 0010) |
| [0010](0010-coach-bar-chrome.md) | Coach bar chrome (header, dialog, chip, ribbon) | Accepted |
| [0011](0011-yolo-hand-gate.md) | YOLO-World hand gate | Accepted (skip region → 0019) |
| [0012](0012-ignore-already-placed-detections.md) | Ignore already-placed detections | Accepted (mask/gate → 0018) |
| [0013](0013-assembly-summary-image.md) | End-of-run assembly summary image | Accepted |
| [0014](0014-model-json-apis.md) | YOLO and Qwen as one-image JSON APIs | Accepted |
| [0015](0015-board-normalized-coords.md) | Board-normalized gold coordinates | Accepted (pose source → 0016) |
| [0016](0016-qwen-breadboard-bbox.md) | Qwen breadboard box and detect budget | Accepted |
| [0017](0017-live-assembly-summary.md) | Live coach shows summary when STEP 8 is done | Accepted |
| [0018](0018-position-gate-mask-placed.md) | Position gate is `--iou`; mask seated parts | Accepted |
| [0019](0019-hand-on-board-skip-qwen.md) | Skip Qwen only when a hand is on the board | Accepted |
| [0020](0020-coach-cli-source-iou-reset.md) | Coach CLI: `--source`, `--iou`, reset `r`, `--model` | Accepted |
| [0021](0021-coach-speed-motion-gate-crop.md) | Faster coach: motion gate, IoU 0.5 + centre, crop around the STEP | Accepted |
| [0022](0022-board-lock-gold-labels-camera.md) | Board lock, part names from gold.json, capacitor rotation, Pi camera tuning | Accepted |
| [0023](0023-vms-uploads-gold-video-auto-end.md) | VMS uploads (gold video, REC, result photo), MAKE AGAIN, automatic end | Accepted |
