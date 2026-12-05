# ADR-0009: Single current-step coach bar

- **Status:** Accepted (header / POS-ROT chrome → [ADR-0010](0010-coach-bar-chrome.md)).
- **Date:** 2026-09-28
- **Deciders:** Veriproc team

## Context

The top ribbon showed all eight gold steps at once. That crowded the bar
and made the *current* action hard to read. The builder needs one status
chip, a clear spoken-style instruction, and a picture of the part to place.

Layout of that bar (header copy, photo inside the dialog, strip placement,
ribbon numbers) is [ADR-0010](0010-coach-bar-chrome.md).

## Decision

1. **One chip only**, at the **top left**, **1.5×** the old chip (text
   included). It shows the gold STEP the builder should place **now**:
   large **STEP N** and **class name only** (no `Cxx`). POSITION /
   ROTATION live in the dialog, not on this chip
   ([ADR-0010](0010-coach-bar-chrome.md)). Stay on that chip until the
   **next** gold class appears on a later frame; then replace it.
2. **Full-width header:** logo at left, **VERIPROC ASSEMBLY ASSIST**
   centered. No aliment.co ([ADR-0010](0010-coach-bar-chrome.md)).
3. **Coach pane** is a yellow dialog from the chip to the **right edge**.
   Before a score: blinking `Place the first component` + class name
   ([ADR-0010](0010-coach-bar-chrome.md)). After POSITION
   is scored, keep `{class} placed successfully` or `{class} is wrongly
   placed` until the next gold class is seen. Do not detect or rescore
   while a hand is in view. Frozen STEP scores do not change.
4. **Gold photo** sits **inside** that dialog on the right, cropped from
   `GOLD_FRAME`. No extra yellow outline around the photo.
5. **Thin completion ribbon** under the chip / dialog / photo: eight short
   segments, one per gold step (green OK, red BAD, grey pending), with the
   step number in larger bold white centered type.
6. Live-board labels are the **class name** at a **fixed left margin**, **2×**
   type, leader to the box ([ADR-0008](0008-coach-overlay-chrome.md) chrome
   colors still apply).

## Alternatives considered

- **Eight chips across** — full progress, but small type and no room for
  an instruction or photo.
- **Keep eight chips and shrink the chat** — still unreadable; rejected.

## Consequences

- One chip at a time; do not draw eight STEP chips across the bar.
- Overlay copy, photo-in-dialog, and ribbon numbers: [ADR-0010](0010-coach-bar-chrome.md).
- On IMG_2014 the chip often stays on STEP 1 or 2 when `C02` / `C05` is missed.
