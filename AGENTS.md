# AGENTS.md — Project Memory for Veriproc

This file is the persistent memory for humans and AI agents working in this repo.
Read it before making changes; update it when something important changes.

## Project overview

Veriproc is a computer vision project that turns a phone video of breadboard
assembly into a chronological, class-coded placement log.

- **Goal:** Watch a board being built. Offline: drop hand frames, identify
  each part, and record *which unique component* was placed *in which holes*.
  Live coach: keep hands, juxtapose gold, mark right/wrong as parts appear.
  Later videos are scored against the gold log.
- **Inputs:** Phone video (portrait 720×1280, 30 fps). Seed: `IMG_2011.MOV`
  (~42 s). Candidate: `IMG_2012.MOV` (~36.5 s).
- **Outputs:** Extracted frames, hand-labeled inspection copies, no-hand frames,
  YOLO-format gold boxes, assembly logs, compare reports, and a 3 fps coach MP4.

## Model (what is and is not a model)

**Models in use:**

| Stage | How it is done |
| --- | --- |
| Hand / no-hand | YOLOv8s-Worldv2 via one-image JSON (`hand`/`finger`/`wrist`/`arm`/`glove`/`person`, conf 0.05) on the **full still**. Coach skips Qwen only if a box hits the **last board** ([ADR-0019](docs/adr/0019-hand-on-board-skip-qwen.md)). `--yolo-url` later. `--hand-backend qwen` opt-in. |
| Live component boxes (coach) | `Qwen/Qwen3-VL-32B-Instruct` via one-image JSON (`bbox_2d` + class; no color refine). Local client today; `--qwen-url` later. |
| Live / gold breadboard pose | **Qwen** `breadboard` box on the same detect call ([ADR-0016](docs/adr/0016-qwen-breadboard-bbox.md)). OpenCV edges only if that label is missing. |
| Gold class / boxes / holes | **Manual** (`annotate_components.py` + 830-point map) |
| Hole IDs and assembly log | **Manual** (830-point map on NO_HAND frames) |
| Gold vs candidate report | **Manual** compare of the two markdown logs + overlay image |

No YOLO (or other) **trained** component detector. Live coach boxes come from
Qwen3-VL-32B, not from YOLO. Default `--model` is 32B. 8B only if you pass
`--model Qwen/Qwen3-VL-8B-Instruct`. Never 7B.

## Tech stack

- **Language:** Python 3.11
- **Conda env:** `qwen2_5_vl` — run everything with it:
  `conda activate qwen2_5_vl` or `/home/ubuntu/miniconda3/envs/qwen2_5_vl/bin/python`
- **Frameworks:** OpenCV (frames, overlays), PyTorch + Transformers
  (coach VL), Ultralytics YOLO-World (hand gate), Pillow (HAND banners)
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell (~98 GB)
- **Weights:** `/home/jl_fs/hf` → `Qwen/Qwen3-VL-32B-Instruct` (coach boxes).
  Hand gate: `/home/jl_fs/hf/yolo/yolov8s-worldv2.pt`. Never commit `.pt` /
  `.safetensors`.

## Pipeline (current)

```
data/raw/<stem>.MOV
    → scripts/extract_frames.py --fps 1
    → data/processed/frames/<stem>/
    → scripts/filter_hand_frames.py --annotate
         --annotate-dir data/processed/hand_detection/<stem>
         --report data/processed/hand_detection/<stem>/hand_report.csv
    → HAND_* labeled copies; NO HAND originals → data/processed/NO_HAND/<stem>/
    → boxes on last clean frame → data/processed/annotations/<stem>/
    → assembly log (gold = assembly_steps.md; others = assembly_steps_<stem>.md)
    → if not gold: compare report in data/processed/reports/

Coach (separate; hands kept; flags: docs/spec/coach_cli.md):
data/raw/<stem>.MOV
    → scripts/coach_assembly.py --source video <file> --fps 3 --iou 0.35
    → data/processed/reports/<stem>_coach_<stamp>/  (mp4 + stills)

Live coach (Pi JPEG, no MP4):
scripts/recv_live_frames.py
    → data/processed/frames/from_pi/latest.jpeg
    → scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35
    → data/processed/reports/output.jpeg   (overwritten; press r to reset STEPs)
```

Namespace later videos under `hand_detection/<stem>/` and `NO_HAND/<stem>/`
so they do not overwrite IMG_2011.

## Videos run so far

| Video | Length | @1 fps | NO HAND | Log | Role |
| --- | --- | --- | --- | --- | --- |
| `IMG_2011.MOV` | 42.4 s | 43 | 16 | `assembly_steps.md` | **gold** |
| `IMG_2012.MOV` | 36.5 s | 37 | 5 | `assembly_steps_IMG_2012.md` | **fail** vs gold |

IMG_2012 vs gold: **2 of 8 placement steps wrong**, **2 of 8 components wrong**.
DIP was pasted first (STEP 1 `C02_ic_dip8` at bottom-right); UART second
(STEP 2 `C01_usb_uart` too high). Gold is STEP 1 `C01` at the bottom, STEP 2
`C02` on the left. IMU, crystals, caps, and the rail pin match.

Coach on IMG_2012 (110 frames @ 3 fps, hands kept): ribbon STEP 1–2 ORDER
BAD + POSITION BAD; 3–4 ORDER OK + POSITION OK; `C05` often missed so later
steps may stay pending (`--`). Ticks/X still draw on whatever Qwen3-VL sees.

## Component class codes

Canonical list: `data/processed/annotations/classes.txt` and `data.yaml`.
**Do not renumber `C01`–`C08` to match a candidate’s insert order.**

**Labels come from `gold.json`** (`label`, default = the part of the uid after `Cnn_`).
The coach matches Qwen's answers to steps from the gold's own labels, so any part name
works, and a part can be renamed while keeping its uid (QR codes and orientation rules stay
with the uid). Parts that share a label are told apart by their gold position. On 2026-12-04
IMG_2011 was renamed: C01 `hx711_module`, C02 `logic_level_converter`, C03 `ads1220_module`,
C04/C05 `lc_filter_module`, C06/C07 `capacitor_470uf_25v`, C08 `10_uf_25v_capacitor`, each with a
`title` for the screens. Capacitor ROTATION is not checked (a round can from above has no
reliable direction).

| ID | Class | Gold unique ID and holes (IMG_2011) |
| --- | --- | --- |
| 0 | `electrolytic_capacitor` | `C06` D6/E6 (left), `C07` F6/G6 (right) |
| 1 | `crystal_oscillator` | `C04` D25/H25 (lower), `C05` D20/H20 (upper) |
| 2 | `imu_breakout` | `C03` C33–J33, C41–J41 |
| 3 | `ic_dip8` | `C02` B47–E47, B50–E50 |
| 4 | `usb_uart` | `C01` B58–B61, I58–I61 |
| 5 | `header_pin` | `C08` +R13 |

Gold paste sequence: STEP 1 `C01` → 2 `C02` → 3 `C03` → 4 `C04` → 5 `C05`
→ 6 `C06` → 7 `C07` → 8 `C08`.

## Breadboard hole map

830-point board: rows **1 (top) → 63 (bottom)**; columns `+L -L | A–E | gap | F–J | -R +R`.
A hole is `<column><row>` (e.g. `E25`, `+R13`). On one row, A–E share a node and F–J share a node.

## Repository layout

```
Veriproc/
├── AGENTS.md
├── README.md
├── docs/adr/  docs/spec/pipeline.md  docs/spec/pipeline.png
├── docs/spec/coach_cli.md           # run commands + every flag
├── docs/spec/model_apis.md  docs/spec/model_apis.png
├── src/veriproc/clients/       # YOLO / Qwen one-image JSON clients
├── scripts/extract_frames.py
├── scripts/filter_hand_frames.py
├── scripts/annotate_components.py
├── scripts/coach_assembly.py    # coach; talks to YOLO + Qwen as JSON APIs
├── scripts/recv_live_frames.py  # Pi POST /frame → 90° CW → from_pi/latest.jpeg
├── scripts/rpi_sender.py        # Pi camera POST to this PC
├── scripts/send_to_rpi.py       # unused unless Pi port 8089 is forwarded
├── scripts/receive_from_jarvis.py  # Pi GETs /overlay from Jarvis → ~/from_jarvis/latest.jpeg
├── scripts/send_live_frames.py  # camera JPEG POST to this PC
├── data/raw/                    # IMG_2011.MOV, IMG_2012.MOV (gitignored)
└── data/processed/
    ├── frames/<stem>/
    ├── frames/from_pi/latest.jpeg   # live inbound still, 90° right / CW
    ├── hand_detection/          # IMG_2011 flat; later videos in <stem>/
    ├── NO_HAND/                 # IMG_2011 jpgs at root; IMG_2012/ subfolder
    ├── annotations/             # gold + annotations/IMG_2012/
    │                              # gold_board_norm.json = C01–C08 in board (u,v) 0–1
    ├── assembly_steps.md
    ├── assembly_steps_orient.md
    ├── assembly_steps_IMG_2012.md
    └── reports/
        ├── output.jpeg                 # live coach overlay (overwritten)
        ├── IMG_2012_vs_IMG_2011.md
        ├── IMG_2012_sequence_and_placement.md
        ├── IMG_2012_wrong_vs_correct.jpg   # gold | candidate, STEP+id labels
        ├── IMG_2012_coach.mp4              # 3 fps coach, gold | live (historical 8B)
        ├── IMG_2014_coach.mp4              # 3 fps coach, gold | live (32B)
        └── IMG_2014_assembly_summary.jpg   # end-of-run POS/ROT report
```

## Common commands

```bash
conda activate qwen2_5_vl
pip install -r requirements.txt
pip install -e .
pytest

python scripts/extract_frames.py data/raw/IMG_2011.MOV --fps 1
python scripts/extract_frames.py data/raw/IMG_2012.MOV --fps 1

python scripts/filter_hand_frames.py data/processed/frames/IMG_2011 \
  --annotate --annotate-dir data/processed/hand_detection \
  --report data/processed/hand_detection/hand_report.csv

python scripts/filter_hand_frames.py data/processed/frames/IMG_2012 \
  --annotate --annotate-dir data/processed/hand_detection/IMG_2012 \
  --report data/processed/hand_detection/IMG_2012/hand_report.csv

# live-style coach (same scoring for video file or Pi JPEG)
# flags: docs/spec/coach_cli.md   ADR-0020
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 3 --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct
# → data/processed/reports/IMG_2014_coach_<YYYYMMDD_HHMMSS>/  mp4 + frames/

HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 1 --one-per-step --model Qwen/Qwen3-VL-32B-Instruct

python scripts/recv_live_frames.py
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-32B-Instruct
# --live is an alias of --source rpi
# in:  data/processed/frames/from_pi/latest.jpeg
# out: data/processed/reports/output.jpeg
# reset STEPs (no reload): press r in this terminal; or http://127.0.0.1:8090/
# 8B: add --model Qwen/Qwen3-VL-8B-Instruct  (cached under HF_HOME)

# send coach overlay to the Pi (Pi pulls; Jarvis cannot open home-router 8089)
# restart recv_live_frames.py so GET /overlay is live
# copy receive_from_jarvis.py to the Pi, then:
#   python receive_from_jarvis.py
# GET http://151.185.34.101:8088/overlay → ~/from_jarvis/latest.jpeg
```

## Data and models

- **Raw:** `data/raw/IMG_2011.MOV`, `data/raw/IMG_2012.MOV` — not committed.
- **Gold log:** `data/processed/assembly_steps.md`
- **Gold + orientation:** `data/processed/assembly_steps_orient.md`
- **Gold board-normalized boxes:** `data/processed/annotations/gold_board_norm.json` (`u,v` 0–1)
- **IMG_2012 log:** `data/processed/assembly_steps_IMG_2012.md`
- **Compare (counts + image):** `data/processed/reports/IMG_2012_sequence_and_placement.md`
- **Coach video (historical 3 fps, 8B):** `data/processed/reports/IMG_2012_coach.mp4`
- **Coach video (current 3 fps, 32B, IMG_2014):** `data/processed/reports/IMG_2014_coach_20260929_091058/IMG_2014_coach.mp4`
  — folder also has `frames/` (overlay + live JPEG + `*_yolo.json` + `*_qwen.json` per sample).
  — gold board left, live take right; Aliment logo at left, yellow **VERIPROC ASSEMBLY
  ASSIST** centered (no aliment.co); current-step chip (centered STEP N slightly high,
  class name on two centered lines) +
  full-width yellow dialog with the gold photo inside; thin **POSITION** |
  **ROTATION** pair under `{class} placed successfully` (dialog left to the
  photo, green/red after placement) + completion ribbon
  with bold white centered step numbers; opening dialog shows **Place the first
  component** (steady white; class name stays); after success, green `{class} placed successfully`
  plus steady white `Now, Place the next component`
  and the next class name on the following line, plus the next-part photo
  until that class appears; the assembly summary still is the last ~2.5 s of the MP4;
  live chrome green iff all
  OK else red; class names from a fixed left margin at 2× type;
  `detect: Qwen/Qwen3-VL-32B-Instruct` on the bottom left. Hand frames stay
  in the MP4 with no boxes; first clean STEP scores stay frozen.
- **End-of-run summary still:** `data/processed/reports/IMG_2014_assembly_summary.jpg`
  — one row per gold STEP, POSITION / ROTATION pills (green/red/grey),
  overall ALL 8 OK / ISSUES FOUND / INCOMPLETE; also the last ~2.5 s of the coach MP4
  ([ADR-0013](docs/adr/0013-assembly-summary-image.md)).
- **Juxtaposed overlay:** `data/processed/reports/IMG_2012_wrong_vs_correct.jpg`
  — left gold with `STEP N Cxx_class`; right IMG_2012 actual STEPs; red =
  wrong; green ghost = gold crop in gold holes.
- **Weights:** HF cache only; never commit `.pt` / `.safetensors`.

## Conventions

- Record significant decisions as ADRs in `docs/adr/`.
- Do not commit datasets, model weights, or secrets.
- Run all Python with `qwen2_5_vl`.
- Inspect with `--annotate` before moving or deleting frames.
- Assembly write-ups and reports are markdown.
- Compare reports always include sequence count, component count, and
  `STEP N` + unique id on the overlay.

## Key decisions

See [`docs/adr/`](docs/adr/README.md). Current ADRs:

- [ADR-0001](docs/adr/0001-record-architecture-decisions.md) — Record architecture decisions
- [ADR-0002](docs/adr/0002-qwen-hand-frame-filter.md) — Hand-filter *procedure* (model → ADR-0011)
- [ADR-0003](docs/adr/0003-component-class-codes.md) — Component class codes
- [ADR-0004](docs/adr/0004-assembly-step-log.md) — Chronological assembly log
- [ADR-0005](docs/adr/0005-gold-log-and-compare-reports.md) — Gold log and visual compare reports
- [ADR-0006](docs/adr/0006-live-coach-qwen3-vl.md) — Live coach video + Qwen3-VL (superseded model: 8B)
- [ADR-0007](docs/adr/0007-qwen3-vl-32b.md) — Qwen3-VL-32B for coach VL (hands → ADR-0011)
- [ADR-0008](docs/adr/0008-coach-overlay-chrome.md) — Green/red live chrome + same-row labels
- [ADR-0009](docs/adr/0009-single-current-step-bar.md) — One current-step chip
- [ADR-0010](docs/adr/0010-coach-bar-chrome.md) — Header, two-line chip, dialog POS/ROT, ribbon
- [ADR-0011](docs/adr/0011-yolo-hand-gate.md) — YOLO-World hand gate (skip region → 0019)
- [ADR-0012](docs/adr/0012-ignore-already-placed-detections.md) — Ignore already-placed detections (mask → 0018)
- [ADR-0013](docs/adr/0013-assembly-summary-image.md) — End-of-run assembly summary image
- [ADR-0014](docs/adr/0014-model-json-apis.md) — YOLO and Qwen as one-image JSON APIs
- [ADR-0015](docs/adr/0015-board-normalized-coords.md) — Board-normalized gold coordinates (pose source → 0016)
- [ADR-0016](docs/adr/0016-qwen-breadboard-bbox.md) — Qwen breadboard box + detect budget
- [ADR-0017](docs/adr/0017-live-assembly-summary.md) — Live overlay holds the summary after STEP 8
- [ADR-0018](docs/adr/0018-position-gate-mask-placed.md) — POSITION is `--iou` vs gold holes; mask seated parts
- [ADR-0019](docs/adr/0019-hand-on-board-skip-qwen.md) — Skip Qwen only when a hand is on the board
- [ADR-0020](docs/adr/0020-coach-cli-source-iou-reset.md) — Coach CLI (`--source`, `--iou`, reset `r`, `--model`)
- [ADR-0021](docs/adr/0021-coach-speed-motion-gate-crop.md) — Faster coach: `--hand-backend motion`, IoU 0.5 + centre test, `--crop` around the STEP
- [ADR-0022](docs/adr/0022-board-lock-gold-labels-camera.md) — `BoardLock` (fixed board stays fixed), part names from `gold.json` + `CLASS_HINTS`, no rotation gate on C06/C07, Pi camera auto exposure + focus once
- [ADR-0023](docs/adr/0023-vms-uploads-gold-video-auto-end.md) — `_<pcb>_GOLD_VIDEO` / `_ASSEMBLY_RECORDING` / `_RESULT` into the normal upload folders; gold video leaves the device after a ready build (`cloud.json`, fetched back for MAKE AGAIN); `--result-jpeg`; assembly ends 5 s after the last STEP; REC has no limit

## Known issues / gotchas

- Base/system Python has no OpenCV; use `qwen2_5_vl`.
- Phone frames are portrait 720×1280; OpenCV reads them upright.
- Hand scores on IMG_2011 were bimodal for the old Qwen logits (NO HAND ≈ 0.00,
  HAND ≥ 0.78). YOLO-World default conf **0.05** matched those labels on
  IMG_2011 (0 false positives).
- Capacitor lead holes (`D6/E6`, `F6/G6`) are visual estimates; the can hides the exact entry.
- Gold frame 1 is **not** empty: `C01_usb_uart` is already seated. IMG_2012 frames 1–2 **are** empty.
- IMG_2012 has only 5 NO HAND frames (0s, 1s, 6s, 9s, 36s); steps 3–8 of that
  take are first seen on the last clean frame (hands in view t=10–35s).
- `--annotate` implies dry-run (originals are not moved).
- IMG_2012 `C08` is `+R12` vs gold `+R13`: offline compare treats this as a
  near-match; the coach draws a red X (strict hole check).
- Coach **does not drop** hand frames from the MP4. Hand YOLO runs **first** on
  the full still. Qwen runs unless a hand box overlaps the **last-frame
  breadboard** box ([ADR-0019](docs/adr/0019-hand-on-board-skip-qwen.md)). A
  hand beside the board does not skip detect. Until a live board box exists,
  any hand still skips. A STEP is frozen
  when POSITION is OK — IoU of the **Qwen box** vs the **gold component
  box** on that still (`--iou`, default 0.5, or the centre test `--center-tol`,
  [ADR-0021](docs/adr/0021-coach-speed-motion-gate-crop.md)); ROTATION is shown, not a gate. Until then the chip
  stays on that class and later clean frames may still update POS. After freeze,
  later VL boxes for that id are ignored. Already-placed parts are **painted
  out** of the Qwen still (and overlapping new boxes dropped) so e.g. DIP is
  not detected on the UART IC.
- Coach class comes from the VL `label` only. Do **not** re-label from crop
  color. HSV is used only for ORIENTATION after a box exists.
- Detect: one Qwen JSON call on the full still asks for **breadboard** plus the
  current gold STEP class (`max_new_tokens` 320). Board pose is that VL box
  (OpenCV edges only if Qwen omits it). Crop-to-board is not applied before Qwen.
- Every coach frame draws VL boxes only for gold ids **first scored on
  that frame**. Already-placed parts are not redrawn or rescored
  ([ADR-0012](docs/adr/0012-ignore-already-placed-detections.md)). The
  **class name** sits on the **same row** as the box with a horizontal
  leader. Box, text, line, and tick are **green** only when ORDER, POSITION,
  and ORIENTATION are all OK; otherwise all of that chrome is **red**. Tiny
  leftover extras (holes tagged as pins / IMU) are not drawn.
- Coach bar: Aliment logo at left, **VERIPROC ASSEMBLY ASSIST** center (no aliment.co); chip is **STEP N** centered slightly high plus a two-line class name; photo inside the yellow dialog;
  no `Cxx` on screen; opening line is steady white **Place the first component**; after success the chip is the next gold STEP (the
  class in `Now, Place the next component`); green `{class} placed successfully` then a thin **POSITION** | **ROTATION** pair close under that line (green/red) from dialog left to the photo; steady
  white `Now, Place the next component` then the next class name, and next-part photo; wrongly placed stays red; ribbon step numbers bold and centered.
  End of run: `assembly_summary.jpg` with POSITION / ROTATION only, **held as the last ~2.5 s of the MP4** ([ADR-0013](docs/adr/0013-assembly-summary-image.md)).
  Live (`--source rpi` / `--live`): when all 8 gold STEPs are POSITION-frozen, write that summary still to the dump dir and `reports/live_assembly_summary.jpg`, letterbox it onto `output.jpeg`, and skip YOLO/Qwen until Ctrl-C or **`r`** reset ([ADR-0017](docs/adr/0017-live-assembly-summary.md)).
- If the next gold class is missing (IMG_2014 often misses DIP / upper
  crystal), the chip does not advance.
- Cache under `/home/jl_fs/hf` (`HF_HOME`): **32B** (~63 GB) and **8B** (~17 GB).
  Default `--model` is 32B. Use 8B only with
  `--model Qwen/Qwen3-VL-8B-Instruct`. Root disk cannot hold these weights.
- `--source rpi` (alias `--live`) polls `from_pi/latest.jpeg` and overwrites
  `reports/output.jpeg`. `--source video <file>` writes
  `reports/<stem>_coach_<stamp>/` (MP4 + stills). Same scoring. CLI:
  [docs/spec/coach_cli.md](docs/spec/coach_cli.md) ([ADR-0020](docs/adr/0020-coach-cli-source-iou-reset.md)).
- `--iou` is POSITION (Qwen box vs gold component box). Code default **0.5**,
  plus a centre test (`--center-tol` 0.3 of the gold box's short side).
- VMS (Pi, remote 8B API): `--hand-backend motion` asks Qwen only when the board is
  still and changed; `--crop` sends the area around the current STEP once the board
  is known. Gold boxes must fit the visible part the way Qwen boxes it
  ([ADR-0021](docs/adr/0021-coach-speed-motion-gate-crop.md)). Press **`r`** in the
  live coach TTY to reset STEPs without reloading. `--reset-port` 8090 busy
  is skipped (not a crash).
- `recv_live_frames.py` writes `latest.jpeg` (90° CW + IST) and serves GET
  `/overlay`. Restart it after changing that script; run with `qwen2_5_vl`.
- Gold placement boxes are **board-normalized** `(u, v)` in
  `data/processed/annotations/gold_board_norm.json` ([ADR-0015](docs/adr/0015-board-normalized-coords.md)).
  Coach localizes the breadboard with Qwen (`breadboard` box; OpenCV fallback),
  then warps those coords so zoom, board size, and in-plane rotation do not
  move “place here” ([ADR-0016](docs/adr/0016-qwen-breadboard-bbox.md)).
  Amber `board` outline is that pose. Coach JPEG is unstamped; IST is added
  on `latest.jpeg` (recv) and on GET `/overlay` / `send_to_rpi` only.
