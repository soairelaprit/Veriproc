# Spec: breadboard assembly capture pipeline

Status: current as of 2026-10-01 (`--source rpi|video`, `--iou` POSITION,
reset `r`, Qwen board, mask seated parts, live summary).

![Veriproc pipeline](pipeline.png)

## Purpose

From a phone video **or** a live Pi camera of a breadboard being assembled:

1. Extract frames at a chosen FPS (offline video only)
2. Split hand / no-hand (offline log only)
3. Class-code parts and record unique ids + holes (gold is manual)
4. If the take is not gold: a compare report
5. A **coach**: hands kept, gold board on the left, live take on the right  
   — video → MP4, or live Pi stills → `output.jpeg`

## Three paths

```
data/raw/<stem>.MOV
        │
        ├─ offline log ─► extract @ 1 fps ─► YOLO hand filter ─► NO_HAND
        │                      ─► manual gold boxes / holes / assembly_steps_orient.md
        │                      ─► gold_board_norm.json  (u,v 0–1 on the board)
        │                      ─► compare JPEG + markdown (non-gold)
        │
        └─ coach video ─► sample @ 3 fps ─► YOLO hand gate (full still)
                              │
                              ├─ hand on last board?  keep frame, no Qwen, scores frozen
                              └─ else Qwen breadboard + current class;
                                        mask seated parts; freeze on POSITION OK;
                                        overlay MP4 / live summary after STEP 8

Pi camera (rpi_sender.py)
        │  POST http://151.185.34.101:8088/frame
        ▼
recv_live_frames.py  (rotate 90° CW)
        → data/processed/frames/from_pi/latest.jpeg
        │
        ▼
coach_assembly.py --source rpi --fps 3 --iou 0.35
        → data/processed/reports/output.jpeg
        │
recv_live_frames.py also serves GET /overlay  (= output.jpeg)
        │  Pi pulls (home router blocks Jarvis → Pi :8089)
        ▼
receive_from_jarvis.py  →  ~/from_jarvis/latest.jpeg
```

The Pi always **starts** HTTP. Camera frames are POSTed out to Jarvis. The
overlay is **pulled** with GET. Do not use `send_to_rpi.py` unless port 8089
is forwarded on the home router (it times out otherwise).

## Model scope

| Task | Implementation |
| --- | --- |
| Hand / no-hand (offline + coach gate) | **YOLOv8s-Worldv2** (`hand` / `finger` / `wrist` / `arm` / `glove` / `person`, conf ≥ 0.05) on the full still. Coach skips Qwen only if a box hits the last board AABB. [ADR-0011](../adr/0011-yolo-hand-gate.md), [ADR-0019](../adr/0019-hand-on-board-skip-qwen.md). `--backend qwen` / `--hand-backend qwen` is the old 32B logits path. |
| Live component boxes (coach) | **Qwen/Qwen3-VL-32B-Instruct** `bbox_2d` + VL class label (no color refine). Prompt is **`breadboard` + current gold STEP class**. Called unless a hand box hits the last board AABB. Seated parts are painted out of that JPEG ([ADR-0016](../adr/0016-qwen-breadboard-bbox.md), [ADR-0018](../adr/0018-position-gate-mask-placed.md), [ADR-0019](../adr/0019-hand-on-board-skip-qwen.md)). |
| Live / gold breadboard pose | Qwen `breadboard` box; OpenCV edges only if missing. |
| Gold boxes, holes, logs, compare JPEG | Manual (not a trained detector). Coach maps boxes in board `(u,v)` ([ADR-0015](../adr/0015-board-normalized-coords.md)). |

Default VL is 32B. Pass `--model Qwen/Qwen3-VL-8B-Instruct` only when you
want 8B. Never 7B. Do not train a YOLO **component** detector.

## Environment

- Conda env: `qwen2_5_vl`
- Python 3.11, OpenCV, PyTorch, Transformers, Ultralytics
- Weights: `/home/jl_fs/hf` (`HF_HOME`) — 32B default, 8B if `--model` names it
- YOLO-World: `/home/jl_fs/hf/yolo/yolov8s-worldv2.pt`
- Jarvis public IP (Pi posts here): `151.185.34.101:8088`

## Stages

### 1. Extract frames (offline)

```bash
python scripts/extract_frames.py data/raw/<stem>.MOV --fps 1
```

Writes `data/processed/frames/<stem>/` as
`<stem>_<index:05d>_t<seconds>s.jpg`.

### 2. Hand filter (offline log; inspect first)

```bash
python scripts/filter_hand_frames.py data/processed/frames/<stem> \
  --annotate --annotate-dir data/processed/hand_detection/<stem> \
  --report data/processed/hand_detection/<stem>/hand_report.csv
```

- Default: YOLOv8s-Worldv2. Flag if any matching box ≥ **0.05**.
- `--annotate` writes banners and does not move originals
- HAND copies: `HAND_<original_name>`
- Clean originals go to `data/processed/NO_HAND/<stem>/` (IMG_2011 still at `NO_HAND/` root)

### 3. Component boxes (gold / last clean frame)

Last clean frame: `scripts/annotate_components.py` → `data/processed/annotations/`.

Format: YOLO `class_id xc yc w h` (normalized), plus a drawn preview.

**Manual** for the gold log. Pixel boxes on the gold still are converted at
coach start into board-normalized `(u, v)` in
`data/processed/annotations/gold_board_norm.json`. The coach does not write
YOLO label files at run time.

### 4. Assembly log

- Gold (IMG_2011): `data/processed/assembly_steps.md` plus
  `assembly_steps_orient.md` (coach gold for ORDER / POSITION / ROTATION)
- Other videos: `data/processed/assembly_steps_<stem>.md`
- Same `C01`…`C08` ids as gold. Do not renumber to match insert order.

### 5. Compare to gold (non-gold videos)

Write `data/processed/reports/`:

- counts: **N of 8 steps wrong**, **N of 8 components wrong**
- markdown tables of sequence and holes
- one juxtaposed JPEG: gold left, candidate right

Example: `reports/IMG_2012_sequence_and_placement.md` and
`reports/IMG_2012_wrong_vs_correct.jpg`.

### 6. Coach video (hands kept)

**Order on every frame:** encode one JPEG, POST to the YOLO hand API
(full still). Skip Qwen only if a hand box overlaps the **last**
`breadboard` AABB ([ADR-0019](../adr/0019-hand-on-board-skip-qwen.md)).
Otherwise POST the current JPEG to Qwen. Coach continues from JSON
([ADR-0014](../adr/0014-model-json-apis.md),
[model API diagram](model_apis.md)).

Qwen sees **breadboard** plus the **current gold STEP class** on the full
still (seated parts painted cream). The coach **freezes when POSITION is
OK** (ROTATION is shown, not a gate), then ignores later boxes for that
id ([ADR-0012](../adr/0012-ignore-already-placed-detections.md),
[ADR-0018](../adr/0018-position-gate-mask-placed.md)).

```bash
# video → MP4 + stills
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 3 --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct
# → data/processed/reports/<stem>_coach_<timestamp>/

# Pi stills → output.jpeg  (--live == --source rpi)
python scripts/recv_live_frames.py
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-32B-Instruct

# one still per gold STEP (no MP4):
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 1 --one-per-step --model Qwen/Qwen3-VL-32B-Instruct
```

Flags: [coach CLI](coach_cli.md) ([ADR-0020](../adr/0020-coach-cli-source-iou-reset.md)).
`--iou` default in code is **0.8**; **0.35** is the practical POSITION threshold.

- Default sample rate is **3 fps**; latest IMG_2014 coach MP4 is **3 fps**.
- Hand frames stay in the MP4 with **no boxes** and **no score changes**.
- After `{class} placed successfully` (**green**), a thin **POSITION** |
  **ROTATION** pair (green/red) from dialog left to the photo, then
  white `Now, Place the next component` then the next class name, a `-->`, and the **next** gold photo.
- Opening dialog (no score yet): white `Place the first component`
  then the STEP 1 class name and photo.
- End of run: `assembly_summary.jpg` — overall red/green status plus per-step
  POSITION / ROTATION; the same still is the **last ~2.5 s of the MP4**
  ([ADR-0013](../adr/0013-assembly-summary-image.md)).
- Live box chrome is **green** only if ORDER + POSITION + ORIENTATION are all OK;
  otherwise **red** (box-sized X). Ribbon segments are green iff POS and ORI are OK.
- Overlay is composed at full resolution; **stills and MP4 are written at 0.5
  scale** (aspect kept, `--scale 0.5`).
- Footer: `detect: Qwen/Qwen3-VL-32B-Instruct`
- MP4 is remuxed to H.264 `yuv420p` so it does not play as a green screen.
- **PLACE HERE** is the gold `(u, v)` box warped onto the **live Qwen board
  pose**. [ADR-0015](../adr/0015-board-normalized-coords.md),
  [ADR-0016](../adr/0016-qwen-breadboard-bbox.md).
- After STEP 8 is POSITION-frozen in `--live`, `output.jpeg` holds the
  summary still ([ADR-0017](../adr/0017-live-assembly-summary.md)).

### 7. Live Pi stills (no MP4, no window)

Same YOLO → Qwen overlay as the video coach. Frames come from the Pi instead
of a `.MOV`.

**On Jarvis (this PC):**

```bash
python scripts/recv_live_frames.py
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-32B-Instruct
# press r in this terminal to reset STEPs (models stay loaded)
```

**On the Pi:**

```bash
python rpi_sender.py                 # POST camera → :8088/frame
python receive_from_jarvis.py        # GET /overlay → ~/from_jarvis/latest.jpeg
```

| Direction | Script | URL | File |
| --- | --- | --- | --- |
| Pi → Jarvis | `rpi_sender.py` POST | `http://151.185.34.101:8088/frame` | `data/processed/frames/from_pi/latest.jpeg` (90° CW) |
| Jarvis coach | `coach_assembly.py --source rpi` | polls `latest.jpeg` at `--fps` | `data/processed/reports/output.jpeg` |
| Jarvis → Pi | `receive_from_jarvis.py` GET | `http://151.185.34.101:8088/overlay` | `~/from_jarvis/latest.jpeg` |

`recv_live_frames.py` both receives `/frame` and serves `/overlay` (the current
`output.jpeg`). Restart it after pulling code so GET `/overlay` exists.

Chrome: [ADR-0010](../adr/0010-coach-bar-chrome.md). Hands:
[ADR-0011](../adr/0011-yolo-hand-gate.md). Model JSON APIs:
[ADR-0014](../adr/0014-model-json-apis.md). Board `(u,v)`:
[ADR-0015](../adr/0015-board-normalized-coords.md). Qwen board + detect:
[ADR-0016](../adr/0016-qwen-breadboard-bbox.md). Live summary:
[ADR-0017](../adr/0017-live-assembly-summary.md). Position gate / mask:
[ADR-0018](../adr/0018-position-gate-mask-placed.md). Hand on board skip:
[ADR-0019](../adr/0019-hand-on-board-skip-qwen.md). Coach CLI:
[ADR-0020](../adr/0020-coach-cli-source-iou-reset.md)
([flag table](coach_cli.md)).

## Class map

See [ADR-0003](../adr/0003-component-class-codes.md) and
`data/processed/annotations/classes.txt`.

Gold paste sequence: STEP 1 `C01_usb_uart` → 2 `C02_ic_dip8` → 3
`C03_imu_breakout` → 4 `C04_crystal_oscillator` → 5 `C05_crystal_oscillator`
→ 6 `C06_electrolytic_capacitor` → 7 `C07_electrolytic_capacitor` → 8
`C08_header_pin`.

## Hole map

830-point breadboard: rows 1 (top) … 63 (bottom); columns
`+L -L | A–E | gap | F–J | -R +R`.

Board-normalized space: `u` left→right (`+L`→`+R`), `v` top→bottom
(row 1→63), both `0–1`. File:
`data/processed/annotations/gold_board_norm.json`.

## Out of scope (for now)

- Automatic hole IDs on every frame
- Training a YOLO **component** detector
- Using Qwen to assign hole names
- Confirming exact IC vendor part numbers
- Jarvis pushing overlay to the Pi (`send_to_rpi.py`) without port-forwarding 8089
- OpenCV window for live coach (overlay is a JPEG file only)
