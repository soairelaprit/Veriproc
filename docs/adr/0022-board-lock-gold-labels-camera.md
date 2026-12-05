# ADR-0022: Board lock, part names from gold.json, rotation not gated for capacitors, Pi camera tuning

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** Veriproc team
- **Related:** [ADR-0016](0016-qwen-breadboard-bbox.md), [ADR-0021](0021-coach-speed-motion-gate-crop.md)

## Context

After ADR-0021, live runs on the VMS (Pi, Camera Module 3 / imx708) still showed four problems:

1. **The yellow board outline moved** although the board is clamped in place. Each Qwen detect
   call returns its own `breadboard` box, a few pixels different each time and now and then far
   off. Every gold box is placed relative to that box (board-normalized, ADR-0015), so a
   jumping board moved the targets and failed POSITION on parts that were placed correctly.
2. **Part names were fixed in the code.** `assign_uids` and `vl_class` knew only the first
   board's classes, so a gold with other parts or other names could not be matched.
3. **Capacitor rotation flipped red.** A round electrolytic can looks the same at every
   rotation from above. The orientation test on C06/C07 failed on correct parts.
4. **The picture was soft and blown out.** The camera ran at a fixed 33 ms / gain 3.6, so 44-67 %
   of a white board on a white table clipped to 250+. The lens stayed at its far setting
   (LensPosition 1.0), so the board about 30 cm away was blurred (sharpness 20).

## Decision

1. **`BoardLock`** (coach_assembly.py) keeps one board box for the whole run:
   - **Agree:** a new Qwen box with IoU ≥ 0.85 (`BOARD_AGREE_IOU`) against the kept box is
     blended in at 0.2 (`BOARD_SMOOTH`). The first two boxes are blended 50/50.
   - **Disagree:** the box is ignored, unless 3 in a row (`BOARD_MOVE_N`) agree with each
     other. Then the board really moved, and their mean becomes the new box.
   - The OpenCV board finder is used only when Qwen has never given a board.
   - The log prints `Board <first|moved|ignored>` only when the box changes or is ignored.
2. **Part names come from `gold.json`.** Each step's `label` is the name Qwen is asked for; when
   it is missing, the part of the uid after `Cnn_` is used.
   - `GOLD_LABELS` maps uid → label. `gold_label()` and `LABEL_ALIASES` normalise Qwen's
     spelling.
   - Parts that share a label are told apart by position: their gold boxes are sorted along
     the axis they are spread on.
   - `CLASS_HINTS` in `clients/qwen_detect.py` hold one plain description per name, taken from
     the parts guide PDF. IMG_2011 uses `hx711_module`, `logic_level_converter`,
     `ads1220_module`, `lc_filter_module` (×2), `capacitor_470uf_25v` (×2) and
     `10_uf_25v_capacitor`.
   - A new gold is named by Qwen during the build (`build_gold.py`), using the `CLASS_HINTS`
     names.
3. **Rotation is not gated for C06/C07.** `orient_ok` returns True for them: a can from above
   has no measurable rotation. POSITION still has to pass. Rotation was never a gate for moving
   to the next STEP; it is shown only.
4. **Assembly camera** (`vms/apps/veriproc/camera.py`):
   - Automatic exposure and white balance. The shutter is capped at one frame
     (`FrameDurationLimits` 33333 µs, 30 fps).
   - Contrast 1.1, saturation 1.2, sharpness 1.5.
   - **One autofocus pass when the camera opens** (`AfMode` 1, `AfRange` 0), then the lens
     stays put. A hand passing over the board must not pull the focus.
   - Measured result: 0 % clipped, sharpness 20 → 272.

## Alternatives considered

- **Average every board box.** One far-off box still pulls the average. Ignoring disagreeing
  boxes, and requiring 3 agreeing boxes to move, keeps a fixed board fixed.
- **A board box only from the gold photo.** That breaks if the board is put down a little
  differently each time. The lock follows a real move after 3 calls.
- **Continuous autofocus during the assembly.** Hands and parts close to the lens make the focus
  hunt. The board does not move, so one pass is enough. The label scanner keeps its own
  continuous focus.

## Consequences

- A gold made on a phone does not fit the Pi camera exactly (IMG_2011 step 7 was about 25 px
  off). Golds should be recorded on the station's own camera with New PCB.
- Renaming a part means editing its `label` in `gold.json`, and adding a hint to `CLASS_HINTS`
  when the name is new. No code change is needed.
- If the board is moved during a run, the outline follows only after 3 agreeing calls, about
  20-30 s.
