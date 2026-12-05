# ADR-0002: Filter hand frames with Qwen2.5-VL

- **Status:** Accepted (procedure). Hand *model* superseded by
  [ADR-0011](0011-yolo-hand-gate.md). Historical model id was
  [ADR-0007](0007-qwen3-vl-32b.md) (`Qwen/Qwen3-VL-32B-Instruct`).
- **Date:** 2026-09-26
- **Deciders:** Veriproc team

## Context

The assembly video is a handheld phone recording. Many 1 fps frames show a
hand, finger, or skin, which we do not want in the placement log. We need a
filter that works on this machine without training a detector first.

The `qwen2_5_vl` conda env already has PyTorch, Transformers, and
`Qwen/Qwen2.5-VL-7B-Instruct` in the local Hugging Face cache. The GPU has
enough free memory for the 7B model.

## Decision

Use Qwen2.5-VL-7B-Instruct as a yes/no hand/body-part classifier.

- Prompt asks whether any hand, finger, palm, wrist, arm, or skin is visible,
  including partial, blurred, or gloved, including edges.
- Score is P(yes) from next-token logits (not free-form generation).
- Default threshold is 0.5.
- First pass is `--annotate`: write labeled copies (`HAND` / `NO HAND` + score).
  Frames with hands get a `HAND_` filename prefix. Nothing is moved or deleted
  until a later run without `--annotate`.
- Inspection output lives in `data/processed/hand_detection/`.
- Clean originals (no banner) of NO HAND frames live in `data/processed/NO_HAND/`.

## Alternatives considered

- **Train a hand detector (YOLO / MediaPipe)** — better long-term, but needs
  labeled data we do not have yet.
- **Always generate a yes/no string** — slower, harder to threshold.

## Consequences

- We can filter a short video in tens of seconds on this GPU.
- On IMG_2011 the scores were well separated (0.00 vs ≥ 0.78).
- The filter is a large VLM dependency; keep it behind the `qwen2_5_vl` env.
