# Spec: coach and capture CLIs

Status: current as of 2026-10-01 ([ADR-0020](../adr/0020-coach-cli-source-iou-reset.md)).

Always: `conda activate qwen2_5_vl` and `HF_HOME=/home/jl_fs/hf` for Qwen.

## Coach — `scripts/coach_assembly.py`

### Commands

```bash
# Pi stills → overlay JPEG (recv must be writing latest.jpeg)
python scripts/recv_live_frames.py
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-32B-Instruct
# alias: --live
# in:  data/processed/frames/from_pi/latest.jpeg
# out: data/processed/reports/output.jpeg
# reset STEPs: focus this terminal, press r  (models stay loaded)

# Video file → MP4 + stills (same scoring)
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 3 --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct
# writes data/processed/reports/IMG_2014_coach_<YYYYMMDD_HHMMSS>/
#   IMG_2014_coach.mp4, assembly_summary.jpg, frames/*.{jpg,json}

# 8B (only if you pass --model; weights in HF_HOME)
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.5 \
  --model Qwen/Qwen3-VL-8B-Instruct

# one overlay still per gold STEP (no MP4 unless --out)
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 1 --one-per-step --model Qwen/Qwen3-VL-32B-Instruct
```

### Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `video` (positional) | none | `.MOV` path when `--source video`. Omit for Pi. |
| `--source` | inferred | `rpi` = poll Pi JPEG. `video` = sample the file. Same YOLO/Qwen/overlay. |
| `--live` | off | Alias of `--source rpi`. |
| `--live-jpeg` | `data/processed/frames/from_pi/latest.jpeg` | Pi inbound still. |
| `--live-out` | `data/processed/reports/output.jpeg` | Live overlay (overwritten). |
| `--fps` | `3` | Sample rate. Video output fps. Live: max Qwen rate. |
| `--iou` | `0.5` | POSITION = IoU(Qwen box, gold component box on live) ([ADR-0021](../adr/0021-coach-speed-motion-gate-crop.md)). |
| `--center-tol` | `0.3` | POSITION also passes when the box centre is within this × the gold box's short side (similar size). `0` = IoU only. |
| `--crop` / `--no-crop` | on | Once the board is known, send Qwen only the area around the current STEP; a crop that does not pass asks the whole frame next. |
| `--model` | `Qwen/Qwen3-VL-32B-Instruct` | VL weights. Pass 8B only when you want 8B. |
| `--out` | `…/<stem>_coach.mp4` in dump dir | Video MP4 path. |
| `--dump-dir` | `reports/<stem>_coach_<stamp>/` or `reports/live_coach` | Stills + JSON + log. |
| `--times` | all samples | Comma timestamps in seconds, e.g. `0,8,16`. |
| `--max-frames` | none | Stop after N sampled frames. |
| `--one-per-step` | off | One overlay JPEG per gold STEP; no MP4 unless `--out`. |
| `--scale` | `0.5` | Write stills/MP4 at this fraction (aspect kept). Overlay runs full-res. |
| `--hand-backend` | `yolo` | `yolo`, `qwen` (old logits gate, one more API call per frame) or `motion` (local: Qwen only when the board is still and changed; the VMS default). |
| `--hand-conf` | YOLO `0.05` / Qwen `0.5` | Hand score floor. |
| `--yolo-url` | local | `POST {url}/v1/hand`. |
| `--qwen-url` | local | `POST {url}/v1/detect`. |
| `--reset-file` | `data/processed/reports/reset_cycle` | Creating this file resets STEPs (live). |
| `--result-jpeg` | none (VMS: `data/processed/reports/result.jpeg`) | Live: when every STEP is scored, the camera frame of the finished board is written here once (no overlay). The VMS hands it to the Images upload as `_<pcb>_RESULT.jpg` and ends the assembly 5 s later ([ADR-0023](../adr/0023-vms-uploads-gold-video-auto-end.md)). |
| `--reset-port` | `8090` | Live web RESET button. `0` = off. If the port is busy, skip and continue. |
| `--qwen-api` | none (local model) | Shared Qwen API base URL, e.g. `http://217.18.55.127:8091`. Same prompts as the local model; nothing loads on this machine. VMS / Pi only — leave it off on Jarvis. |
| `--qwen-api-style` | `upload` | `upload` = the team's API, multipart `images` + `prompt` to `POST /generate`. `chat` = OpenAI-style `POST /v1/chat/completions` (plain vLLM). |
| `--qwen-api-path` | per style | Override the endpoint path on `--qwen-api`. |
| `--frame-dump` / `--no-frame-dump` | on | Live: also save every coach screen under `reports/live_coach_*/frames`. The Pi passes `--no-frame-dump` (SD card). |

`QWEN_API_KEY` in the environment is sent as `x-api-key` by the `upload` client, for when the server turns auth on.

### On the Pi (VMS) — Qwen API, no GPU

The VMS Veriproc cycle (`vms/apps/veriproc/config.py`) starts the coach like this. The
Jarvis commands above stay as they are; this is the GPU-less variant.

```bash
python scripts/coach_assembly.py --source rpi \
  --live-jpeg data/processed/frames/from_pi/latest.jpeg \
  --live-out data/processed/reports/vms_coach.jpeg \
  --reset-file data/processed/reports/reset_cycle \
  --qwen-api http://217.18.55.127:8091 --qwen-api-style upload \
  --model Qwen/Qwen3-VL-8B-Instruct-FP8 --hand-backend motion --no-frame-dump
# check the API first:  curl -s http://217.18.55.127:8091/health  ->  "model_loaded": true
```

Live reset (no model reload): press **`r`** in the coach TTY, or open `http://127.0.0.1:8090/`.

`--iou` cheat sheet: `0.05` too loose; `0.35` seated-in-holes; `0.5` stricter; `0.8` often red even when seated.

## Receiver — `scripts/recv_live_frames.py`

```bash
python scripts/recv_live_frames.py
# optional: --host 0.0.0.0 --port 8088 --out data/processed/frames/from_pi
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Bind address. |
| `--port` | `8088` | `POST /frame`, `GET /overlay`. |
| `--out` | `data/processed/frames/from_pi` | Writes `latest.jpeg` (90° CW + IST). |

## Pi camera — `scripts/rpi_sender.py` (on the Pi)

```bash
python rpi_sender.py --to http://151.185.34.101:8088/frame --fps 3 --quality 80
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--to` | `http://151.185.34.101:8088/frame` | POST JPEG. |
| `--fps` | `30` | Send rate. |
| `--quality` | `90` | JPEG 1–100. |

Pi overlay pull: `python receive_from_jarvis.py` → `GET …:8088/overlay`.

## Offline extract — `scripts/extract_frames.py`

```bash
python scripts/extract_frames.py data/raw/IMG_2011.MOV --fps 1
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `video` | required | Input `.MOV`. |
| `--fps` | `1` | Extracted frames per second of video. |
| `--out` | `data/processed/frames/<stem>/` | Output folder. |
| `--ext` | `jpg` | `jpg` or `png`. |
| `--quality` | `95` | JPEG quality. |

## Offline hand filter — `scripts/filter_hand_frames.py`

```bash
python scripts/filter_hand_frames.py data/processed/frames/IMG_2011 \
  --annotate --annotate-dir data/processed/hand_detection \
  --report data/processed/hand_detection/hand_report.csv
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `frames_dir` | required | Extracted frames. |
| `--backend` | `yolo` | `yolo` or `qwen`. |
| `--yolo-url` | local | `POST {url}/v1/hand`. |
| `--model` | 32B | Only if `--backend qwen`. |
| `--threshold` | YOLO `0.05` / Qwen `0.5` | Flag hand if score ≥ this. |
| `--batch-size` | `8` | Images per Qwen pass. |
| `--max-pixels` | `1280×28×28` | Qwen pixel cap. |
| `--rejected-dir` | `<frames_dir>_with_hands` | Move hand frames here (if not annotate/delete). |
| `--annotate` | off | Draw boxes; implies dry-run. |
| `--annotate-dir` | `<frames_dir>_labeled` | HAND labeled copies. |
| `--report` | `<frames_dir>_hand_report.csv` | CSV. |
| `--dry-run` | with `--annotate` | Do not move originals. |
| `--delete` | off | Delete hand frames instead of moving. |

## USB / RTSP sender — `scripts/send_live_frames.py`

```bash
python scripts/send_live_frames.py --to http://127.0.0.1:8088/frame --camera 0 --fps 3
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--to` | `http://151.185.34.101:8088/frame` | POST JPEG. |
| `--camera` | `0` | OpenCV index or RTSP URL. |
| `--fps` | `30` | Send rate. |
| `--quality` | `80` | JPEG 1–100. |

## RTSP dump — `scripts/dump_rtsp_frames.py`

```bash
python scripts/dump_rtsp_frames.py rtsp://host/stream --out data/processed/frames/rtsp --fps 30
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `url` | script `RTSP_URL` | RTSP URL. |
| `--out` | script `SAVE_DIR` | JPEG folder. |
| `--fps` | `30` | Write rate. |
| `--seconds` | none | Stop after this many seconds. |
| `--max-frames` | none | Stop after N JPEGs. |
| `--quality` | `95` | JPEG 1–100. |
| `--udp` | off | Use UDP instead of TCP. |

`send_to_rpi.py` has **no flags** (edit the config block). Prefer Pi pull
`receive_from_jarvis.py` unless 8089 is forwarded.

`receive_from_jarvis.py` has **no flags**. `GET http://151.185.34.101:8088/overlay`
→ `~/from_jarvis/latest.jpeg`.

Default VL is 32B. Pass `--model Qwen/Qwen3-VL-8B-Instruct` only for 8B.
Cache is `HF_HOME=/home/jl_fs/hf`. Never 7B.
