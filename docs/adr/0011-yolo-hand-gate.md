# ADR-0011: YOLO-World hand gate

- **Status:** Accepted
- **Date:** 2026-09-29
- **Deciders:** Veriproc team
- **Supersedes:** hand *model* in [ADR-0002](0002-qwen-hand-frame-filter.md) and
  the “32B for the hand filter” clause in [ADR-0007](0007-qwen3-vl-32b.md)
- **Related:** [ADR-0019](0019-hand-on-board-skip-qwen.md) (coach skips
  Qwen only if the hand overlaps the last board box)

## Context

The coach called Qwen3-VL-32B twice per frame: once for “is there a hand?”
and once for component boxes. Hand gating does not need a 32B VLM. We have
no labeled set to train a custom hand YOLO, but a pretrained open-vocab
YOLO can look for hands without that.

On IMG_2011 vs the existing Qwen hand labels, YOLOv8s-Worldv2 with classes
`hand, finger, wrist, arm, glove, person` at conf **0.05** was 43/43
(0 false positives). Pose-only YOLOv8n missed more partial hands.

## Decision

1. **Hand / no-hand** uses **YOLOv8s-Worldv2** (`yolov8s-worldv2.pt`, ~25 MB)
   via Ultralytics, classes `hand` / `finger` / `wrist` / `arm` / `glove` /
   `person`. Flag a frame if any box confidence ≥ **0.05**.
2. Weights cache: `/home/jl_fs/hf/yolo/yolov8s-worldv2.pt`. Never commit
   `.pt` files.
3. Coach still **keeps** hand frames in the MP4. Run the YOLO gate **first**.
   **Only if no hand is found** send the frame to Qwen for component
   boxes. Do **not** detect components or change frozen STEP scores on
   hand frames.
4. Offline `filter_hand_frames.py` uses the same gate. `--annotate` first
   still applies. `--backend qwen` remains as an opt-in fallback.
5. **Do not** use YOLO for component class / boxes. Those stay
   `Qwen/Qwen3-VL-32B-Instruct`.

## Alternatives considered

- **Keep 32B yes/no logits** — accurate, but a full VL forward just to skip
  the other VL forward.
- **Train a hand YOLOv8n** — needs labels we do not want to collect yet.
- **YOLOv8n-pose wrists** — smaller, more misses on edge / partial hands.
- **MediaPipe Hands** — tiny, weak on gloves and arms.

## Consequences

- Coach hand skip no longer needs 32B GPU time.
- Conf 0.05 is biased toward “hand present” (skip detect) so a faint
  finger is less likely to leak into scoring.
- `--backend qwen` / `--hand-backend qwen` can still run the old logits
  path if a take disagrees with YOLO.
- Coach skip region is board-overlap ([ADR-0019](0019-hand-on-board-skip-qwen.md)).
