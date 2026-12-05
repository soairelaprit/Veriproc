# ADR-0015: Board-normalized gold coordinates

- **Status:** Accepted (pose *source* → [ADR-0016](0016-qwen-breadboard-bbox.md);
  `(u, v)` file and warp stay here)
- **Date:** 2026-09-29
- **Deciders:** Veriproc team

## Context

Gold component boxes were pixel `(x1, y1, x2, y2)` in the full 720×1280 gold
frame. The coach mapped them onto a live frame with an axis-aligned board
AABB. That broke when the live breadboard was a different size, zoom, or
in-plane rotation: the dashed “place here” rectangle sat in image space, not
on the board.

Live Pi stills are a different crop and scale than IMG_2011, and the board
is often slightly rotated.

## Decision

1. **Localize the breadboard first** on both gold and live frames (cream
   plastic contour → `minAreaRect` quad). The long axis is board `v`
   (row 1 → 63); the short axis is board `u` (+L → +R).
2. **Store gold boxes in board-normalized `(u, v)`** in
   `[0, 1]×[0, 1]`, independent of image size, zoom, and board pixel size.
   File: `data/processed/annotations/gold_board_norm.json`
   (`schema: veriproc.gold_board.v1`). Pixel boxes remain on the gold still
   only for dialog crops.
3. **On each live/compare frame**, localize the board again, warp each
   gold `uv` box through that pose, and draw the expected placement as a
   (possibly rotated) dashed quad. POSITION is scored in `uv` space so
   scale does not matter.

Coach rewrites the JSON at the start of each run from the gold still +
`GOLD_STEPS` pixel boxes.

## Alternatives considered

- **Keep full-image pixels + AABB map** — simple, but zoom/rotation miss
  the holes (seen on live Pi UART).
- **Hole IDs as the only gold** — right long-term, but the 830-point map
  is still manual and not computed per live frame.

## Consequences

- Expected “place here” follows the live board pose.
- Zoom and board size no longer change POSITION.
- A 180° board flip (USB at the top of the image) can still invert `v`;
  the heuristic prefers the long axis pointing toward bottom-right.
