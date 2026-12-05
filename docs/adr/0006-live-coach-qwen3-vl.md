# ADR-0006: Live coach video with Qwen3-VL detections

- **Status:** Superseded by [ADR-0007](0007-qwen3-vl-32b.md)
- **Date:** 2026-09-27
- **Deciders:** Veriproc team

## Context

The gold log and compare report ([ADR-0005](0005-gold-log-and-compare-reports.md))
are offline: they drop hand frames and score a finished take. A second path is
needed for a **live-style coach**: keep every frame (hands included), sample
faster than 1 fps, show the gold board next to the live frame, and tell the
builder whether the current gold part is in the right holes.

Color / template matching on empty cream boards produced false boxes and
class swaps (DIP as capacitor). A vision-language model can return tighter
boxes. `Qwen/Qwen3-VL-8B-Instruct` fits this GPU (~98 GB). The 32B sibling
is a better detector on paper but is ~65 GB on disk and is not cached here.
`Qwen2.5-VL-7B-Instruct` stays the hand filter only
([ADR-0002](0002-qwen-hand-frame-filter.md)).

## Decision

1. **Coach path does not drop hand frames.** Input is the raw video
   (`data/raw/<stem>.MOV`), sampled at `--fps` (default **3**).
2. **Detector for live boxes:** `Qwen/Qwen3-VL-8B-Instruct`. It returns
   `bbox_2d` JSON (0–1000). Class is refined from crop color so DIP / UART /
   IMU do not swap. Unique ids `C01`–`C08` stay the gold ids
   ([ADR-0003](0003-component-class-codes.md)).
3. **Weights** live under `/home/jl_fs/hf` (`HF_HOME`). Never commit them.
4. **Layout of each output frame:** gold annotated board (left) | live frame
   (right); top ribbon STEP 1–8; red `PLACE HERE` for the current gold step;
   green tick if that part sits in the gold holes, red X (box-sized) if not;
   detector name on the **bottom left**.
5. **Ribbon rule:** each gold chip shows **two** statuses, not one OK/WRONG
   color. **ORDER** is the first-seen rank of that unique id vs gold STEP
   1–8. **POSITION** is whether the live box sits in the gold holes. Grey
   `--` until that part is seen. Orange outline = current gold step. After
   a part is judged (right or wrong), expect the next gold part. Do not
   stay blocked on a wrong UART.
6. **Script / artifact:** `scripts/coach_assembly.py` writes
   `data/processed/reports/<stem>_coach.mp4`.
7. Gold markdown logs, hole lists, and the juxtaposed compare JPEG stay
   **manual** ([ADR-0004](0004-assembly-step-log.md),
   [ADR-0005](0005-gold-log-and-compare-reports.md)). This ADR does not
   replace those.

## Alternatives considered

- **Reuse Qwen2.5-VL-7B for boxes** — already loaded for hands, weaker
  grounding than Qwen3-VL.
- **Qwen3-VL-32B** — tighter boxes expected; disk on this machine cannot
  hold the weights. Switch with `--model Qwen/Qwen3-VL-32B-Instruct` if
  they are added under `/home/jl_fs/hf`.
- **OpenCV-only color / template match** — empty-board false positives and
  DIP/capacitor swaps.
- **Drop hands in the coach** — hides the placement motion the coach is
  meant to watch (IMG_2012 has hands for t=10–35 s).

## Consequences

- Two pipelines: **offline log** (1 fps, drop hands, manual holes) and
  **coach video** (3 fps, keep hands, Qwen3-VL boxes).
- IMG_2012 coach ribbon: STEP 1 `C01` ORDER BAD + POSITION BAD (UART was
  second and too high); STEP 2 `C02` ORDER BAD + POSITION BAD (DIP was
  first, bottom-right); STEP 3–4 ORDER OK + POSITION OK (IMU, lower
  crystal). Upper crystal (`C05`) is often missed, so later gold steps may
  stay `--` even when caps/pin are visible.
- IMG_2012 `C08` `+R12` vs gold `+R13` is drawn as a red X on the coach
  (strict). The offline compare still treats it as a near-match.
- Agents must print the detector id on the coach frame and must not call
  Qwen2.5-VL-7B the component model.
