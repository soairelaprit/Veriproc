# ADR-0019: Skip Qwen only when a hand is on the board

- **Status:** Accepted
- **Date:** 2026-10-01
- **Deciders:** Veriproc team
- **Amends:** [ADR-0011](0011-yolo-hand-gate.md) (whole-image skip)
- **Related:** [ADR-0016](0016-qwen-breadboard-bbox.md) (last `breadboard` box)

## Context

YOLO-World still runs on the **full** still. A hand or arm beside the
table used to skip Qwen for the whole frame, so a seated part on an
unobstructed board was not scored. The breadboard itself barely moves
frame to frame.

## Decision

1. YOLO hand classes stay full-image (`hand` / `finger` / `wrist` /
   `arm` / `glove` / `person`, conf ≥ 0.05).
2. **Skip Qwen only if a hand box overlaps the white board.** The board
   region is the **last frame’s** Qwen `breadboard` AABB (padded ~6%),
   not a new pose this frame. Keep that box while the current frame is
   a hand-on-board skip.
3. A hand **off** the board still calls Qwen on the current still.
4. Until a live board box exists, any hand skips Qwen (same as ADR-0011).
   Hand true with no boxes (logits fallback) also skips.

## Alternatives considered

- **Crop YOLO to the board** — misses an arm entering from outside until
  it already covers holes.
- **Re-run Qwen board every frame before the gate** — extra generate;
  the board is stable.
- **Keep whole-image skip** — off-board hands stall the coach.

## Consequences

- `skip_qwen_for_hand` / `boxes_hit_board` in `scripts/coach_assembly.py`.
- Sidecar YOLO JSON may include `on_board`, `skip_qwen`, `gate_board_aabb`.
- Log lines: `HAND-ON-BOARD` vs `HAND-OFF-BOARD`.
- Offline `filter_hand_frames.py` is unchanged (whole frame).
