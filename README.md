# Veriproc

Computer vision for breadboard assembly: extract frames, drop hands (offline
log), class-code parts, write a chronological hole-level placement log, and
run a coach (hands kept, gold juxtaposed, Qwen3-VL boxes).

## Setup

```bash
conda activate qwen2_5_vl
pip install -r requirements.txt
pip install -e .
pytest
```

Set `HF_HOME=/home/jl_fs/hf` for Qwen weights (32B and 8B live here). Do not
use 8B unless you pass `--model Qwen/Qwen3-VL-8B-Instruct`.

## Reproduce on a new server

Git has **code only** (videos, frames, reports, and weights are gitignored).
Clone the repo, unpack the data zip, then copy or download the Hugging Face
cache.

**1. Code**

```bash
git clone git@github.com:akashsoair/Veriproc.git
cd Veriproc
conda activate qwen2_5_vl
pip install -r requirements.txt
pip install -e .
```

**2. Data zip** (`data/raw` + `data/processed`, ~3.8 GB)

Built on the old box as `/home/ubuntu/akash/Veriproc-data.zip` (raw `.MOV`s,
gold annotations, frames, reports, live dumps). Copy it next to the clone,
then:

```bash
# from the old server
scp /home/ubuntu/akash/Veriproc-data.zip user@new-server:

# on the new server, inside the clone
cd Veriproc
unzip ../Veriproc-data.zip
# → data/raw/IMG_2011.MOV, IMG_2012.MOV, IMG_2014.MOV
# → data/processed/ (frames, annotations, assembly logs, reports)
```

To rebuild that zip later (from the repo root):

```bash
python3 - <<'PY'
from pathlib import Path
import zipfile
root = Path("data")
out = Path("/home/ubuntu/akash/Veriproc-data.zip")
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
    for p in sorted(root.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=str(Path("data") / p.relative_to(root)))
print(out)
PY
```

**3. Model weights** (`HF_HOME`, ~79 GB — not in the data zip)

```bash
# copy cache from the old box (keeps 32B / 8B / YOLO)
rsync -aH --info=progress2 /home/jl_fs/hf/ user@new-server:/home/jl_fs/hf/
```

Or let Hugging Face download again (needs disk under `HF_HOME`):

| Use | Path |
| --- | --- |
| Coach VL (default 32B) | `$HF_HOME/…/Qwen/Qwen3-VL-32B-Instruct` |
| Coach VL 8B | `$HF_HOME/…/Qwen/Qwen3-VL-8B-Instruct` |
| Hand gate | `/home/jl_fs/hf/yolo/yolov8s-worldv2.pt` |

```bash
export HF_HOME=/home/jl_fs/hf
```

**4. Smoke-test**

```bash
conda activate qwen2_5_vl
pytest
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 3 --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct
```

Live Pi coach is the next section (recv → Pi sender → coach).

## Documentation

- [`AGENTS.md`](AGENTS.md) — project memory
- [`docs/spec/coach_cli.md`](docs/spec/coach_cli.md) — **all run commands and flags**
- [`docs/NOTES.md`](docs/NOTES.md) — live coach overlay notes
- [`docs/spec/pipeline.md`](docs/spec/pipeline.md) — pipeline ([diagram](docs/spec/pipeline.png))
- [`docs/spec/model_apis.md`](docs/spec/model_apis.md) — YOLO / Qwen JSON APIs ([diagram](docs/spec/model_apis.png))
- [`docs/adr/`](docs/adr/README.md) — ADRs 0001 … 0020
- [`data/processed/assembly_steps_orient.md`](data/processed/assembly_steps_orient.md) — gold + orientation

## Running

Always on the GPU PC (Jarvis):

```bash
conda activate qwen2_5_vl
cd /home/ubuntu/akash/repos/Veriproc
```

Use **separate terminals** (or tmux windows). Start in this order so the Pi
has somewhere to POST and the coach has a still to read.

### Live coach (Pi camera → overlay)

**1. Frame receiver (GPU PC)** — listen for Pi JPEGs, rotate 90° CW, write
`latest.jpeg`. Serves `GET /overlay` from `output.jpeg` (no clock drawn).

```bash
conda activate qwen2_5_vl
cd /home/ubuntu/akash/repos/Veriproc
python scripts/recv_live_frames.py
# optional: --host 0.0.0.0 --port 8088 --out data/processed/frames/from_pi
```

Leave this running. You should see:

```
listening on http://0.0.0.0:8088/frame
overlay GET http://0.0.0.0:8088/overlay
save → data/processed/frames/from_pi/latest.jpeg
```

Then lines like `#1  bytes=…  rot=90°CW  …/latest.jpeg` once the Pi is sending.

**2. Pi camera sender (on the Raspberry Pi)** — copy `scripts/rpi_sender.py`
to the Pi if it is not already there, then:

```bash
python rpi_sender.py --to http://151.185.34.101:8088/frame --fps 30 --quality 90
```

Change the IP if Jarvis is not `151.185.34.101`. USB / RTSP instead of Picamera2:

```bash
python scripts/send_live_frames.py --to http://151.185.34.101:8088/frame --camera 0 --fps 30
```

Confirm `data/processed/frames/from_pi/latest.jpeg` is updating on the GPU PC
before starting the coach.

**3. Coach (GPU PC, second terminal)** — poll `latest.jpeg`, score, overwrite
`reports/output.jpeg`.

```bash
conda activate qwen2_5_vl
cd /home/ubuntu/akash/repos/Veriproc
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-32B-Instruct
```

`--live` is the same as `--source rpi`. First load of 32B takes a while. After
that, the terminal prints `Calling VLM for …` / `Awaiting a response from VLM`.

| Path | Role |
| --- | --- |
| `data/processed/frames/from_pi/latest.jpeg` | inbound still (recv writes) |
| `data/processed/reports/output.jpeg` | coach overlay (Jarvis / Pi pull this) |
| `data/processed/reports/live_coach_<stamp>/frames/` | dump of overlays this run |

**4. Pull the overlay on the Pi (optional, third process on the Pi)** — Jarvis
cannot open home-router 8089, so the Pi GETs `/overlay`:

```bash
# copy scripts/receive_from_jarvis.py to the Pi, then:
python receive_from_jarvis.py
# GET http://151.185.34.101:8088/overlay → ~/from_jarvis/latest.jpeg
```

Restart `recv_live_frames.py` after you change that script so `GET /overlay`
is the new code.

**Reset STEPs** (models stay loaded, new dump folder):

- focus the **coach** terminal and press `r`, or
- open `http://127.0.0.1:8090/`, or
- `touch data/processed/reports/reset_cycle`

**8B instead of 32B** (only if you want 8B):

```bash
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source rpi --fps 3 --iou 0.35 \
  --model Qwen/Qwen3-VL-8B-Instruct
```

### Video coach (no Pi)

Same scoring as live; writes an MP4 + stills instead of `output.jpeg`.

```bash
conda activate qwen2_5_vl
cd /home/ubuntu/akash/repos/Veriproc
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 3 --iou 0.35 --model Qwen/Qwen3-VL-32B-Instruct
# → data/processed/reports/IMG_2014_coach_<YYYYMMDD_HHMMSS>/
#    IMG_2014_coach.mp4, assembly_summary.jpg, frames/
```

One still per gold STEP (no MP4 unless `--out`):

```bash
HF_HOME=/home/jl_fs/hf python scripts/coach_assembly.py --source video data/raw/IMG_2014.MOV \
  --fps 1 --one-per-step --model Qwen/Qwen3-VL-32B-Instruct
```

### Offline extract + hand inspect

```bash
conda activate qwen2_5_vl
python scripts/extract_frames.py data/raw/IMG_2011.MOV --fps 1
python scripts/filter_hand_frames.py data/processed/frames/IMG_2011 \
  --annotate --annotate-dir data/processed/hand_detection \
  --report data/processed/hand_detection/hand_report.csv
```

`--iou` is POSITION (gold box vs Qwen box). Use **0.35** (code default is 0.8).
Full flag table: [docs/spec/coach_cli.md](docs/spec/coach_cli.md).

### Coach arguments (short)

| Flag | Default | What it does |
| --- | --- | --- |
| `--source` | inferred | `rpi` or `video`. Same overlay/scoring. |
| `video` | — | File path with `--source video`. |
| `--live` | off | Alias of `--source rpi`. |
| `--fps` | 3 | Sample rate. |
| `--iou` | 0.8 | IoU(Qwen, gold component). Prefer 0.35. |
| `--model` | Qwen3-VL-32B | Pass 8B only when you want 8B. |
| `--one-per-step` | off | One still per gold STEP, no MP4. |
| `--scale` | 0.5 | Output size. |
| `--reset-port` | 8090 | Live web RESET; `0` = off. Busy port is skipped. |
| `--reset-file` | `reports/reset_cycle` | Create this file to reset STEPs. |

Pi: `rpi_sender.py --to http://151.185.34.101:8088/frame --fps 30 --quality 90`.
Pull overlay with `receive_from_jarvis.py` (`GET :8088/overlay`; no flags).
`--reset-file`: create that path to reset STEPs if the TTY is not focused.
