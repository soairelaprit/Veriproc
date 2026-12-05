# ADR-0016: Qwen breadboard box and detect budget

- **Status:** Accepted
- **Date:** 2026-09-30
- **Deciders:** Veriproc team
- **Related:** [ADR-0014](0014-model-json-apis.md) (detect JSON),
  [ADR-0015](0015-board-normalized-coords.md) (`u,v` storage — still valid)
- **Supersedes:** cream-contour / `minAreaRect` as the *primary* board pose
  in ADR-0015

## Context

PLACE HERE and POSITION use board-normalized `(u, v)` (ADR-0015). The board
pose itself was an OpenCV cream mask plus `minAreaRect`. On live Pi stills
that mask was ragged, so the drawn board box tilted even when the plastic
was upright. Speed work also needed a shorter Qwen generate: full-image
900-token JSON for all six classes was too slow for `--live`.

## Decision

1. **Qwen localizes the breadboard.** The same `veriproc.qwen.detect.v1`
   call that boxes parts also returns a `breadboard` `bbox_2d` (0–1000 on
   the **full** still). Coach turns the largest such box into an
   axis-aligned `BoardPose`. Gold is localized the same way once at
   startup, then `gold_board_norm.json` is rewritten from that pose.
2. **OpenCV edges / HSV are fallback only** if Qwen omits `breadboard` or
   the box is tiny. Hand frames keep the last Qwen pose (or CV if none).
3. **One generate per clean frame.** Prompt is `breadboard` plus **only
   the current gold STEP class**. `max_new_tokens` is **320**. The
   processor caps vision pixels at `640×28×28`. Do not crop to a CV board
   before this call (the model must see the table to box the board).
4. **Draw** the Qwen (or fallback) board quad on gold and live in amber.
   It is not a component class and is not scored as `C01`–`C08`.

## Alternatives considered

- **Keep OpenCV as source of truth** — fast, but live Pi boxes tilted.
- **Second Qwen call for the board only** — doubles generate time.
- **Ask for all six part classes every frame** — longer decode; extra
  boxes are ignored after freeze (ADR-0012).

## Consequences

- `detect_prompt()` in `src/veriproc/clients/qwen_detect.py` always
  includes `breadboard`. Coach `pose_from_vl_board()` maps JSON → pose.
- Sidecar `*_qwen.json` may include `board_aabb` and `board_source`
  (`qwen` or `cv_fallback`).
- A clean frame scores at most the current STEP class (two crystals /
  caps still map to the wanted uid).
- 8B is still not the default; user must pass `--model` explicitly.
