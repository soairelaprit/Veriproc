# ADR-0010: Coach bar chrome (header, dialog, chip, ribbon)

- **Status:** Accepted
- **Date:** 2026-09-28
- **Deciders:** Veriproc team
- **Supersedes overlay details in:** [ADR-0009](0009-single-current-step-bar.md)
- **Live-panel colors still:** [ADR-0008](0008-coach-overlay-chrome.md)

## Context

ADR-0009 replaced the eight-chip ribbon with one current-step chip plus a
coach pane and gold photo. Later layout passes changed the header copy, put
the photo *inside* a full-width yellow dialog, dropped `Cxx` from the UI,
held success/wrong copy until the next gold class appears, and tightened
the POSITION / ROTATION strips. Those details belong in one place.

## Decision

1. **Header.** Aliment wordmark at the **left edge** (cream/white paper
   kept, scaled to the strip). Centered yellow **VERIPROC ASSEMBLY ASSIST**.
   No **aliment.co** on the right. Tight rule under the strip. No `COACH`
   or timestamp.
2. **Chip (left).** The gold STEP the builder should place **now** (the
   class named in `Now, Place the next component`). After a POSITION **OK**
   hold, that is the **next** gold STEP, not the one just finished. Large
   **STEP N** (centered, slightly high), then the **class name** on **two
   centered lines** (pretty, e.g. `CRYSTAL` / `OSCILLATOR`). No `C01` / `C02` / `Cxx`
   anywhere on the chip, dialog, live labels, or ribbon. No POSITION /
   ROTATION on the chip.
3. **Dialog (right of chip, to the right edge).** One yellow box. Gold
   photo is **inside** it on the right; no extra outline around the photo.
   Before any POSITION score: steady white `Place the first component`
   plus the STEP 1 class name, `-->`, and photo.
   After POSITION **OK**: `{class} placed successfully` in **green**.
   Directly under that, a **very thin** pair of juxtaposed boxes from the
   **left of the dialog to the start of the gold photo**: **POSITION** |
   **ROTATION**, green if that axis is OK and red if it is wrong (scored
   for the part just placed). Under that, steady white `Now, Place the
   next component`.
   Then the next class name on its own line, a `-->` into the photo, and
   the photo **becomes the next gold part**. After POSITION **wrong**:
   `{class} is wrongly placed` in red, then the same thin POSITION |
   ROTATION pair, current photo. Keep the hold on this STEP until a later
   frame scores the next gold class (do not jump the chip if that next
   class is already visible this frame).
4. **Completion ribbon** under chip + dialog: eight segments (green iff
   POS and ORI OK, red if either is wrong, grey pending). Each segment has
   a **larger bold white centered** step number.
5. **Live labels** are the class name only, fixed left margin, 2× type,
   same-row leader ([ADR-0008](0008-coach-overlay-chrome.md) green/red).
6. **Hands:** keep the frame in the video; if YOLO-World finds a hand /
   finger / arm / glove / person box (conf ≥ 0.05), do **not** detect
   components and do **not** change scores or current STEP.
7. **Freeze:** the first clean (no-hand) score of a STEP locks ORDER /
   POSITION / ROTATION. Later VL boxes for that id are ignored
   ([ADR-0012](0012-ignore-already-placed-detections.md)).

## Alternatives considered

- **`VERIPROC Assist` with no logo** — dropped; wordmark at the left edge.
- **Italic aliment.co at the right** — dropped; header is logo + ASSIST only.
- **POSITION / ROTATION on the left chip** — moved into a thin pair under
  `{class} placed successfully`, spanning dialog left to the photo.
- **Photo outside the dialog** — split the bar; rejected.
- **Print `Cxx` next to the class** — noisy; class name is enough on the
  live coach. Unique ids stay in gold logs and compare reports.
- **Advance as soon as the current uid is seen** — success/wrong copy
  vanished before the builder could read it.

## Consequences

- `scripts/coach_assembly.py` `ribbon()` and `advance()` implement this.
  Logo file: `data/processed/reports/aliment-logo-on-paper.png` (wordmark
  cropped, cream paper kept opaque so the header black does not show through).
- `--dump-dir` stills skip the MP4 unless `--out` is set. Full renders write
  overlay stills, live JPEGs, and YOLO/Qwen JSON sidecars under
  `data/processed/reports/<stem>_coach_<YYYYMMDD_HHMMSS>/frames/`, plus
  H.264 `.../<stem>_coach.mp4` in that same folder. `--one-per-step` saves
  only the first still for each gold STEP (no MP4). Latest IMG_2014 check:
  `data/processed/reports/IMG_2014_coach_20260929_081447/`. Latest 3 fps
  folder: `data/processed/reports/IMG_2014_coach_20260929_091058/`. Sample last
  frame: `--times 36`.
- OpenCV `mp4v` plays as a green screen in some viewers; the script remuxes to
  H.264 (`yuv420p`) after writing.
- If the next gold class is missing (IMG_2014 often misses `C02` / `C05`),
  the chip stays on the current STEP and the hold message remains.
- Place-instruction lines do **not** blink (`prompt_blink_on` is always on).
