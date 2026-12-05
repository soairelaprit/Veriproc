# Live coach — notes

Gold source: **always** `data/processed/assembly_steps_orient.md` (IMG_2011
holes, order, and orientation). Same `C01`–`C08` ids in logs. Do not fall
back to `assembly_steps.md`. Do not renumber ids to match a candidate’s
paste order. Coach **on-screen** text is the **class name only** (no `Cxx`).

Bar chrome: [ADR-0010](adr/0010-coach-bar-chrome.md). One chip:
[ADR-0009](adr/0009-single-current-step-bar.md). Live green/red:
[ADR-0008](adr/0008-coach-overlay-chrome.md). Model:
[ADR-0007](adr/0007-qwen3-vl-32b.md).

## Original idea

1. Livestream (or a video / camera). Sample around **4 fps** (3 fps is the script default).
2. The board often starts **empty**. On each frame, know the board state. Show a box where the **current gold step** must be placed (`PLACE HERE`).
3. Identify components in real time and draw a box on each one. Track order and step.
4. If the identified part is the expected one, say so. The builder then moves it onto the expected holes. Expected box starts **red**; when the live box overlaps the gold holes and the part is seated, make it **green**, mark the step done, and go to the next gold part.
5. Repeat until all gold steps are followed and all parts sit in the gold holes.
6. Top bar: **one** current-step chip at the **left** (STEP + class name). The chip is the part named in **Now, Place** (the next gold STEP after a success). Hold success/wrong copy until the **next** gold class is scored on a later frame, then replace the hold. Yellow dialog is **full width** to the right with the gold photo **inside** it. After placed successfully, a **thin POSITION | ROTATION** pair (green/red) sits under that line, from the dialog left to the photo.

## Later instructions (do these)

1. **Hand detection first; skip Qwen only if the hand is on the board.** YOLO-World still runs on the **full still** (`hand` / `finger` / `wrist` / `arm` / `glove` / `person`, conf ≥ **0.05**). If a box overlaps the **last frame’s** Qwen `breadboard` AABB, **do not send that frame to Qwen** — keep it, draw no new component boxes, leave scores frozen. A hand **off** the board still calls Qwen. Until a live board box exists, any hand skips Qwen. `--hand-backend qwen` is the old 32B logits path. Offline NO_HAND log is separate. [ADR-0019](adr/0019-hand-on-board-skip-qwen.md).
2. Work video: `data/raw/IMG_2014.MOV` at **4 fps**.
3. **Final output is a video**, not stills. Every frame has the **original gold annotated board juxtaposed on the left** and the live frame on the right, then encode an MP4 (`data/processed/reports/<stem>_coach.mp4`). Last-frame stills (`--dump-dir`, `--times`) skip the MP4 unless `--out` is set.
4. **Do not print `seen`.** Live labels, chip, and dialog are the **class name** only (no `C02` / `Cxx`). No `seen` / `EXPECTED` chips.
5. **No false boxes on an empty board.** No DIP-as-capacitor (or other class swaps). Boxes must be tight on the real part.
6. **Stay on the current gold STEP until POSITION is OK** ([ADR-0018](adr/0018-position-gate-mask-placed.md)). Score ROTATION and show the pill, but do **not** block the next class on ROTATION. Keep rescoring POS on later clean frames until it is OK, then freeze. First-seen ORDER among not-yet-placed ids follows **gold STEP order**, not Qwen’s list order.
7. **Top bar.** Topmost full-width strip: Aliment logo at the **left edge**; yellow **VERIPROC ASSEMBLY ASSIST** centered. No **aliment.co** on the right. Below: current chip (**STEP N** centered slightly high, class name on **two centered lines**) | yellow dialog **full width to the right with the gold photo inside** (no extra box around the photo). 8-step completion ribbon under that; each segment has a **larger bold white centered** step number. No COACH / time in the dialog. At the start, steady white `Place the first component` then the STEP 1 class name and photo. After `{class} placed successfully` (**green**), a **very thin** juxtaposed **POSITION** | **ROTATION** pair (green OK / red BAD for the part just placed) sits **close under** that line and spans from the **left of the dialog to the start of the gold photo**. Below that, steady white `Now, Place the next component` then the next class name on the next line, plus `-->` and **swap the photo to the next gold part**. Hold until a later frame scores that next class (do not skip the chip if DIP and IMU land in the same frame). `{class} is wrongly placed` stays red and also shows the thin POSITION | ROTATION pair.
8. **VL model for component boxes:** `Qwen/Qwen3-VL-32B-Instruct`. Call it **only after** the hand gate says the frame is clean (item 1). One JSON: **`breadboard`** plus the **current STEP class** (`max_new_tokens` 320). Class is the VL `label`. Hands use YOLO-World ([ADR-0011](adr/0011-yolo-hand-gate.md)). Do **not** use `Qwen3-VL-8B` or `Qwen2.5-VL-7B` **unless the user explicitly confirms**. Print the model id on the **bottom left**. Cache 32B under `/home/jl_fs/hf`. Gold holes / ids stay manual.
9. **Green vs red chrome.** If ORDER, POSITION, and ORIENTATION are **all OK** for that gold id, draw the bbox, class-name text, leader, and tick in **green**. If **anything** is wrong (or the hit is not a gold id), draw bbox, class-name text, leader, and X in **red**.
10. **Larger fonts** for item names, STEP chips, PLACE HERE, and the status line.
11. **ORIENTATION** is scored (HSV on the Qwen crop vs `assembly_steps_orient.md`) and shown on the ROTATION pill. It does **not** gate the next STEP ([ADR-0018](adr/0018-position-gate-mask-placed.md)).
12. **Current-chip labels:** **STEP N** is **centered** and slightly high. Class name is **two centered lines** (e.g. `CRYSTAL` / `OSCILLATOR`). At the start that matches **Place the first component**; after a success hold it matches **Now, Place the next component** (the next gold STEP). No `Cxx`. No POSITION / ROTATION on the chip. Header: logo left, **VERIPROC ASSEMBLY ASSIST** center.
13. **Box labels are transparent.** When drawing a detection bbox (and PLACE HERE / PLACED OK), the text has **no filled background chip**. Outline/stroke text only, so the board shows through.
14. **Board labels:** every **class name** starts at the **same left margin** of the live panel, **double** the previous type size, same row as the box, leader into the box.
15. **On a clean (no-hand) frame, always detect the part, even if POSITION is wrong.** A crystal (or any gold id) sitting in the wrong holes, or not yet in the gold STEP-4 box, must still get a box + class name. Detection is not gated on gold holes, current step, or PLACE HERE. Missing STEP 4 `crystal_oscillator` because it is not in the gold holes is a bug. If a hand is in view, do not send the frame to Qwen (item 1).
16. **No color-based class refine.** The VL `label` is the class. Do not re-label UART / DIP / IMU / crystal / pin from crop HSV. HSV is only for the ORI strip after a box exists. On clean frames, draw gold-id VL hits that are **first scored on this frame**. Do not draw or rescore already-placed ids. **Paint frozen parts cream** on the still sent to Qwen and drop overlapping new boxes so DIP is not detected on the UART IC ([ADR-0018](adr/0018-position-gate-mask-placed.md)). Drop tiny false boxes: class min size, nested-box suppression.
17. **Output size 0.5.** When saving stills or encoding the MP4, write the composed frame at **0.5** of its original pixel size (width × 0.5 and height × 0.5). Keep the aspect ratio. Overlay and VL still run at full resolution; only the files on disk are half size (`--scale 0.5`).
18. **End-of-run summary image.** After a coach run, write a still with overall status (ALL 8 OK / ISSUES FOUND / INCOMPLETE) and one row per gold STEP: gold crop, two-line class name, **POSITION** | **ROTATION** pills (green/red/grey). No ORDER on this still. **Append that still to the end of the MP4** (~2.5 s, letterboxed). [ADR-0013](adr/0013-assembly-summary-image.md). **`--live`:** when all 8 STEPs are POSITION-frozen, letterbox that still onto `output.jpeg` and skip models ([ADR-0017](adr/0017-live-assembly-summary.md)).
19. **YOLO and Qwen are separate one-image JSON APIs.** Coach encodes one JPEG per call and continues from JSON. YOLO `POST /v1/hand` first; Qwen `POST /v1/detect` only if `hand` is false. Local clients today; `--yolo-url` / `--qwen-url` later. [ADR-0014](adr/0014-model-json-apis.md). Flow: [docs/spec/model_apis.md](spec/model_apis.md).
20. **Live still in, still out.** `--live` polls `data/processed/frames/from_pi/latest.jpeg` (Pi POST via `recv_live_frames.py`) and overwrites `data/processed/reports/output.jpeg`. No MP4. No window yet. Same YOLO → Qwen → overlay path as the video coach, at `--fps` (default 3) so Qwen is not called at camera rate. Coach JPEG is unstamped; IST is stamped on `latest.jpeg` and on GET `/overlay`.
21. **Board-normalized gold coords.** Save gold boxes as `(u, v)` in `data/processed/annotations/gold_board_norm.json`. Board pose is the Qwen `breadboard` box ([ADR-0016](adr/0016-qwen-breadboard-bbox.md)); OpenCV only if missing. Warp gold `uv` onto the live pose for PLACE HERE ([ADR-0015](adr/0015-board-normalized-coords.md)).
22. **POSITION** is `--iou` of the **gold component box** (on live) vs the **Qwen box**. Code default **0.8**; pass **0.35** for a practical seated match. Not the board box. [ADR-0020](adr/0020-coach-cli-source-iou-reset.md).

## How to run

Full flags: [spec/coach_cli.md](spec/coach_cli.md). [ADR-0020](adr/0020-coach-cli-source-iou-reset.md).

```bash
conda activate qwen2_5_vl
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 3 --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct
# writes data/processed/reports/IMG_2014_coach_<YYYYMMDD_HHMMSS>/

HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 1 --one-per-step --model Qwen/Qwen3-VL-32B-Instruct

python scripts/recv_live_frames.py
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-32B-Instruct
# --live == --source rpi
# in:  data/processed/frames/from_pi/latest.jpeg
# out: data/processed/reports/output.jpeg
# press r in that terminal to RESET CYCLE (models stay loaded)
# 8B: --model Qwen/Qwen3-VL-8B-Instruct
```

`--iou` code default is 0.8; use **0.35** unless you want a stricter hole match.

**On the Pi (VMS):** the same coach runs with no GPU by sending every prompt to the shared
Qwen API (`--qwen-api http://217.18.55.127:8091 --hand-backend qwen`, model
`Qwen/Qwen3-VL-8B-Instruct-FP8`). The commands above are the Jarvis ones and are unchanged.
Full Pi command: [spec/coach_cli.md](spec/coach_cli.md#on-the-pi-vms--qwen-api-no-gpu).
32B is the default `--model`. For 8B pass `--model Qwen/Qwen3-VL-8B-Instruct`.
