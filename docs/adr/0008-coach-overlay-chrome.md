# ADR-0008: Coach overlay chrome (green/red, same-row labels)

- **Status:** Accepted (which boxes are drawn: [ADR-0012](0012-ignore-already-placed-detections.md))
- **Date:** 2026-09-28
- **Deciders:** Veriproc team

## Context

Live detections used per-class box colors and stacked ids at the top-left of
the live panel with diagonal leader lines. That made it hard to see, at a
glance, whether a part was fully correct, and the labels were not on the
same row as the component they named.

ORDER, POSITION, and ORIENTATION are already scored per gold id. The live
chrome should follow that verdict, not a class palette.

## Decision

1. **Green only if everything is right.** For a gold unique id, box, id
   text, leader line, and tick are green if and only if ORDER, POSITION,
   and ORIENTATION are all `OK`. If any axis is BAD, all of that chrome is
   **red** (including a box-sized X).
2. **Same-row label.** Draw the id on the **same horizontal line** as the
   component (vertically centered on the box), preferably just left of the
   box, and join it with a **horizontal leader** into the box. If there is
   no room on the left, put the text on the right. Text stays unfilled
   (outline only).
3. Detection is still not gated on the scores: every gold-id VL hit is drawn
   every frame. Tiny false boxes (holes, leftover extra VL hits) are dropped:
   class min size, no extras that did not map to `C01`–`C08`, nested-box
   suppression.
4. This ADR only changes live-panel detection chrome. The eight-chip ribbon
   is replaced by [ADR-0009](0009-single-current-step-bar.md). Header, dialog,
   chip strips, and completion-ribbon numbers are [ADR-0010](0010-coach-bar-chrome.md).
   Live label text is the **class name**, not `Cxx`.

## Alternatives considered

- **Per-class colors** — easy to tell UART from DIP; hides right vs wrong.
- **Green/red from POSITION only** — a 180° flip in the gold holes would
  look correct.
- **Stacked left-edge labels** — readable when few parts; overlaps and
  long diagonals when the board is full.

## Consequences

- `scripts/coach_assembly.py` `overlay_live` uses `OK_BGR` / `BAD_BGR`.
- A part with POS OK but ORI BAD (e.g. UART facing) is entirely red.
- Caps that sit on the same row each get their own same-row class name + leader
  ([ADR-0010](0010-coach-bar-chrome.md)).
- Tiny hole-sized VL boxes are not drawn; leftover extras like extra
  `header_pin` / `imu_breakout` labels are discarded.
