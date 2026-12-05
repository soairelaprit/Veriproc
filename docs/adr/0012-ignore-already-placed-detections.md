# ADR-0012: Ignore already-placed detections on later frames

- **Status:** Accepted
- **Date:** 2026-09-29
- **Deciders:** Veriproc team
- **Amends overlay “draw every hit” in:** [ADR-0008](0008-coach-overlay-chrome.md)
- **Freeze still:** [ADR-0010](0010-coach-bar-chrome.md)
- **Amended by:** [ADR-0018](0018-position-gate-mask-placed.md) (paint
  seated parts out of the Qwen still; POSITION-only freeze)

## Context

Qwen returns boxes for every part on the board. After STEP 1 `C01` was
frozen, later clean frames still listed UART plus new DIP / IMU. ORDER used
the VL list order of that later dump, so already-placed UART (and IMU listed
before DIP) made STEP 2 / 3 ORDER BAD even when the new parts sat in the
gold holes. Overlay also re-checked POSITION / ROTATION on the **new** UART
box and drew a red X on a part that was already judged.

## Decision

1. **Already-placed gold ids are ignored.** After a STEP is frozen, later
   VL boxes for that unique id do not update ORDER / POSITION / ROTATION
   and are **not drawn**.
2. **Score only new expected parts.** `advance()` skips a frozen current
   STEP even if that uid is missing from this frame, then scores **at most
   one** new gold STEP. The chip stays on that STEP for the rest of the
   frame even if the next gold class is already on the board.
3. **First-seen rank is gold STEP order among not-yet-placed ids**, not the
   order Qwen listed boxes in the JSON. Same-frame DIP + IMU after UART is
   frozen count as 2 then 3, but IMU is frozen on a later clean frame.
4. **Live boxes** are drawn only for gold ids **first scored on this
   frame**. Chrome uses the frozen scores (not a new IoU / HSV pass).

## Alternatives considered

- **Keep drawing every VL hit, freeze scores only** — UART still gets a
  red X from a later box / frozen ORI while the builder is placing DIP.
- **Assign appear-order from the VL list** — two new parts in one frame
  inherit Qwen’s dump order.

## Consequences

- `scripts/coach_assembly.py`: `fresh_hits`, `note_appear_order`,
  `advance()` skip-frozen, `overlay_live` draws `just_scored` only.
- IMG_2014 `t=14s`: UART is not redrawn; chip stays **STEP 2** `IC DIP8`
  even if IMU is already seated. IMU is the current STEP on the next
  clean frame.
- Early extra parts (IMU while DIP is still expected) still take a
  first-seen rank when they first appear as not-yet-placed ids.
