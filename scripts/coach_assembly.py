#!/usr/bin/env python3
"""Live-style assembly coach: overlay gold targets on every frame (hands kept).

Reads a video at --fps (default 3), never drops hand frames, draws:
  - the Qwen breadboard box (OpenCV edges only if that label is missing)
  - a dashed expected-hole box for the current gold STEP
  - VL boxes only for the current gold STEP class, on the full still
    (already-placed parts are not redrawn or rescored from a later box)
  - green chrome (box, class name, leader, tick) only when ORD+POS+ORI are all OK;
    otherwise red chrome (box, class name, leader, X)
  - class-name text on the same horizontal row as the box, joined by a leader line
  - a top bar: Aliment logo at left, VERIPROC ASSEMBLY ASSIST center; one current-step chip (class name);
    full-width yellow dialog with the gold photo inside; thin POSITION | ROTATION pair under
    the placed-successfully line (dialog left to the photo); completion ribbon with bold step numbers
  - the gold board juxtaposed on the left
  - the detector model name on the bottom-left
and writes an MP4 (video mode) or overwrites a single JPEG (--live).
Class is the VL label only (no crop-color re-label).
"""

from __future__ import annotations

import argparse
import atexit
import json
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from veriproc.clients.qwen_detect import (  # noqa: E402
    BOARD_LABEL,
    CLASS_HINTS,
    HAND_THR,
    detect_prompt,
    make_qwen_client,
)
from veriproc.clients.schemas import DETECT_SCHEMA, DetectRequest, DetectResponse, HandRequest, VlBox  # noqa: E402
from veriproc.clients.yolo_hand import HAND_YOLO_CONF, make_yolo_client  # noqa: E402
from veriproc.utils.qr_label import LabelReader, label_key, same_part  # noqa: E402

# The gold the coach checks against. These constants are the first board (IMG_2011) and
# stay the defaults; use_gold() below replaces them from golds/<name>/gold.json when the
# coach is started with --gold. Every other function reads them at call time.
GOLDS_DIR = ROOT / "golds"
DEFAULT_GOLD = GOLDS_DIR / "IMG_2011"
GOLD_NAME = "IMG_2011"
GOLD_FRAME = ROOT / "data/processed/NO_HAND/IMG_2011_00042_t00042.00s.jpg"
GOLD_ANNOT = ROOT / "data/processed/annotations/IMG_2011_00042_t00042.00s_annotated.jpg"
GOLD_ORIENT = ROOT / "data/processed/assembly_steps_orient.md"
GOLD_NORM = ROOT / "data/processed/annotations/gold_board_norm.json"
ASSIST_LOGO = ROOT / "data/processed/reports/aliment-logo-on-paper.png"
DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
LIVE_JPEG = ROOT / "data/processed/frames/from_pi/latest.jpeg"
OUTPUT_JPEG = ROOT / "data/processed/reports/output.jpeg"
RESET_CYCLE = ROOT / "data/processed/reports/reset_cycle"

GOLD_STEPS = [
    (1, "C01_usb_uart", (258, 1062, 468, 1182)),
    (2, "C02_ic_dip8", (267, 892, 347, 993)),
    (3, "C03_imu_breakout", (300, 698, 438, 848)),
    (4, "C04_crystal_oscillator", (302, 566, 426, 620)),
    (5, "C05_crystal_oscillator", (302, 488, 426, 548)),
    (6, "C06_electrolytic_capacitor", (241, 277, 326, 373)),
    (7, "C07_electrolytic_capacitor", (357, 307, 432, 385)),
    (8, "C08_header_pin", (520, 413, 558, 442)),
]

GOLD_UIDS = {uid for _, uid, _ in GOLD_STEPS}
GOLD_STEP_BY_UID = {uid: step for step, uid, _ in GOLD_STEPS}
# On-screen names that are not just the label in capitals (gold.json "title").
GOLD_TITLES = {"C02_ic_dip8": "LOGIC LEVEL CONVERTER"}
# uid -> the label Qwen is asked for and answers with (gold.json "label"). It defaults to the part
# of the uid after Cnn_, but may differ: a part can be renamed in gold.json and keep its uid, so
# its saved QR code and orientation rule stay with it.
GOLD_LABELS: dict[str, str] = {uid: uid.split("_", 1)[1] for _, uid, _ in GOLD_STEPS}
# Steps whose part must be scanned before it is placed (gold.json "qr"): uid -> the taught
# label code, or "" while it has not been taught yet. Parts that look the same (two U2s,
# two capacitors) are told apart by their reel label, not by Qwen.
GOLD_QR: dict[str, str] = {}
GOLD_SCHEMA = "veriproc.gold.v1"


def load_gold(folder: Path) -> dict:
    """Read golds/<name>/gold.json and resolve its photo paths. Raises ValueError if it is unusable.

    The photos are looked for in the folder first; a gold that also names `legacy` paths
    (IMG_2011 on Jarvis) falls back to those, so an old checkout runs without copying.
    """
    folder = Path(folder)
    meta_path = folder / "gold.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{meta_path}: {exc}") from exc
    if meta.get("schema") != GOLD_SCHEMA:
        raise ValueError(f"{meta_path}: schema is {meta.get('schema')!r}, expected {GOLD_SCHEMA!r}")

    steps, seen = [], set()
    for item in sorted(meta.get("steps") or [], key=lambda it: int(it.get("step", 0))):
        uid, box = str(item.get("uid", "")), item.get("box") or []
        label = norm_label(item.get("label") or (uid.split("_", 1)[1] if "_" in uid else ""))
        if "_" not in uid or not label or uid in seen or len(box) != 4:
            raise ValueError(f"{meta_path}: bad step {item!r}")
        seen.add(uid)
        steps.append(
            {
                "step": len(steps) + 1,
                "uid": uid,
                "label": label,
                "box": tuple(int(v) for v in box),
                "hint": str(item.get("hint") or ""),
                "title": str(item.get("title") or ""),
                "qr": gold_qr_key(item.get("qr")),
            }
        )
    if not steps:
        raise ValueError(f"{meta_path}: no steps")

    def photo(key: str, default: str) -> Path:
        here = folder / str(meta.get(key) or default)
        legacy = (meta.get("legacy") or {}).get(key)
        if not here.exists() and legacy and (ROOT / legacy).exists():
            return ROOT / legacy
        return here

    return {
        "folder": folder,
        "name": str(meta.get("name") or folder.name),
        "frame": photo("frame", "gold.jpg"),
        "annotated": photo("annotated", "gold_annotated.jpg"),
        "orient": folder / "assembly_steps_orient.md",
        "norm": folder / "gold_board_norm.json",
        "steps": steps,
    }


def gold_qr_key(value) -> str | None:
    """gold.json "qr" -> None (no scan), "" (scan, not taught yet) or the taught code.

    Accepted: absent / false, true, "CODE", or {"key": "CODE", ...} as the VMS QR setup writes it.
    {"key": ..., "on": false} is a code kept while QR is OFF: no scan.
    """
    if value is None or value is False:
        return None
    if isinstance(value, dict) and value.get("on") is False:
        return None
    if value is True:
        return ""
    if isinstance(value, str):
        return value.strip().upper()
    if isinstance(value, dict):
        return str(value.get("key") or "").strip().upper()
    raise ValueError(f"bad qr value {value!r}")


def use_gold(folder: Path) -> dict:
    """Make `folder` the gold for this run: replace the GOLD_* constants and add its hints."""
    global GOLD_NAME, GOLD_FRAME, GOLD_ANNOT, GOLD_ORIENT, GOLD_NORM
    global GOLD_STEPS, GOLD_UIDS, GOLD_STEP_BY_UID, GOLD_TITLES, GOLD_QR, GOLD_LABELS
    gold = load_gold(folder)
    GOLD_NAME = gold["name"]
    GOLD_FRAME, GOLD_ANNOT = gold["frame"], gold["annotated"]
    GOLD_ORIENT, GOLD_NORM = gold["orient"], gold["norm"]
    GOLD_STEPS = [(s["step"], s["uid"], s["box"]) for s in gold["steps"]]
    GOLD_UIDS = {s["uid"] for s in gold["steps"]}
    GOLD_STEP_BY_UID = {s["uid"]: s["step"] for s in gold["steps"]}
    GOLD_TITLES = {s["uid"]: s["title"] for s in gold["steps"] if s["title"]}
    GOLD_QR = {s["uid"]: s["qr"] for s in gold["steps"] if s["qr"] is not None}
    GOLD_LABELS = {s["uid"]: s["label"] for s in gold["steps"]}
    for s in gold["steps"]:
        # a renamed part keeps the size floor of the name in its uid (C01_usb_uart -> usb_uart)
        was = s["uid"].split("_", 1)[1]
        if s["label"] not in CLASS_MIN and was in CLASS_MIN:
            CLASS_MIN[s["label"]] = CLASS_MIN[was]
    for s in gold["steps"]:
        # the detect prompt only asks for labels it has a hint for: a part without one is
        # still asked for, by its name
        if s["hint"]:
            CLASS_HINTS[s["label"]] = s["hint"]
        elif s["label"] not in CLASS_HINTS:
            CLASS_HINTS[s["label"]] = f"{s['label']}: {s['label'].replace('_', ' ')}"
    return gold

OK_BGR = (40, 210, 40)
BAD_BGR = (0, 0, 230)
BOARD_BGR = (0, 200, 255)

# Stills and MP4 are written at this fraction of the composed frame (aspect kept).
OUTPUT_SCALE = 0.5
FIRST_PLACE = "Place the first component"
NEXT_PLACE = "Now, Place the next component"
SUMMARY_HOLD_S = 2.5


@dataclass
class Hit:
    uid: str
    box: tuple[int, int, int, int]
    score: float = 1.0


@dataclass
class BoardPose:
    """Breadboard pose: unit-square (u,v) ↔ image pixels.

    u: left → right (+L → +R), v: top → bottom (row 1 → 63), both in [0, 1].
    ``quad`` is tl, tr, br, bl in image pixels.
    ``aabb`` is (x, y, w, h) of that quad.
    """

    quad: np.ndarray
    aabb: tuple[int, int, int, int]

    @property
    def H(self) -> np.ndarray:
        src = np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        return cv2.getPerspectiveTransform(src, self.quad.astype(np.float32))

    @property
    def Hinv(self) -> np.ndarray:
        src = np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        return cv2.getPerspectiveTransform(self.quad.astype(np.float32), src)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Coach overlay video from a take, gold juxtaposed.")
    p.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=None,
        help="Video file when --source video (omit for Pi stills)",
    )
    p.add_argument(
        "--source",
        choices=("rpi", "video"),
        default=None,
        help="Where frames come from: rpi (from_pi/latest.jpeg) or video. Same coach otherwise.",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Same as --source rpi. Poll LIVE_JPEG, write OUTPUT_JPEG, no MP4",
    )
    p.add_argument(
        "--gold",
        type=Path,
        default=DEFAULT_GOLD,
        help="Gold folder with gold.json + photos (golds/<name>). Default: golds/IMG_2011, the first board.",
    )
    p.add_argument("--live-jpeg", type=Path, default=LIVE_JPEG, help="Incoming still from the Pi")
    p.add_argument("--live-out", type=Path, default=OUTPUT_JPEG, help="Composed coach JPEG (overwritten)")
    p.add_argument(
        "--reset-file",
        type=Path,
        default=RESET_CYCLE,
        help="Live: creating this file restarts STEPs without reloading models",
    )
    p.add_argument(
        "--qr-request",
        type=Path,
        default=None,
        help="Live: a QR step is scanned on the VMS screen, not in these frames - the coach "
             "writes the step it needs here and waits for --qr-result (the VMS scan popup)",
    )
    p.add_argument(
        "--qr-result",
        type=Path,
        default=None,
        help="Live: the VMS writes the scanned label here (with --qr-request)",
    )
    p.add_argument(
        "--result-jpeg",
        type=Path,
        default=None,
        help="Live: when every STEP is scored, the camera frame of the finished board is "
             "written here once (the VMS names it <pcb>_RESULT and hands it to the image upload)",
    )
    p.add_argument(
        "--reset-port",
        type=int,
        default=8090,
        help="Live: HTTP page with RESET CYCLE button (default 8090)",
    )
    p.add_argument("--fps", type=float, default=3.0, help="Sample rate and output fps (default: 3)")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output MP4 (default: data/processed/reports/<stem>_coach_<timestamp>.mp4)",
    )
    p.add_argument(
        "--iou",
        type=float,
        default=IOU_DEFAULT,
        help=f"IoU(Qwen box, gold component box on live); POSITION gate (default {IOU_DEFAULT})",
    )
    p.add_argument(
        "--center-tol",
        type=float,
        default=CENTER_TOL,
        help="POSITION also passes when the box centre is within this x the gold box's short side "
        f"(similar size). 0 = IoU only (default {CENTER_TOL})",
    )
    p.add_argument(
        "--crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Once the board is found, send Qwen only the area around the current STEP's gold box "
        "(faster, small parts bigger). A miss there asks the whole frame next time (default on)",
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"HF VL model (default: {DEFAULT_MODEL})")
    p.add_argument(
        "--qwen-url",
        default=None,
        help="Qwen detect API base URL (POST /v1/detect, JSON in/out). Local 32B if omitted.",
    )
    p.add_argument(
        "--qwen-api",
        default=None,
        help="Shared Qwen API base URL, e.g. http://HOST:PORT. Same prompts as the local model; "
        "use with --hand-backend qwen for a GPU-less machine.",
    )
    p.add_argument(
        "--qwen-api-style",
        choices=("upload", "chat"),
        default="upload",
        help="upload: the team's Qwen API, images + prompt to /generate (default); "
        "chat: OpenAI-style /v1/chat/completions",
    )
    p.add_argument(
        "--qwen-api-path",
        default=None,
        help="Endpoint path on --qwen-api (default /generate for upload, /v1/chat/completions for chat)",
    )
    p.add_argument(
        "--frame-dump",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Live: also save every coach screen under reports/live_coach_*/frames (default on). "
        "--no-frame-dump keeps only detections.txt and the cycle summary - use it on a Pi SD card.",
    )
    p.add_argument(
        "--yolo-url",
        default=None,
        help="YOLO hand API base URL (POST /v1/hand, JSON in/out). Local YOLO-World if omitted.",
    )
    p.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="Write composed JPEG stills here (default: reports/<stem>_coach_<timestamp>/)",
    )
    p.add_argument(
        "--times",
        default=None,
        help="Comma-separated timestamps in seconds, e.g. 0,8,16,24,36",
    )
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N sampled frames")
    p.add_argument(
        "--one-per-step",
        action="store_true",
        help="Save only the first still for each gold STEP (no MP4 unless --out)",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=OUTPUT_SCALE,
        help="Write stills and MP4 at this fraction of the composed size (default: 0.5, aspect kept)",
    )
    p.add_argument(
        "--hand-backend",
        choices=("yolo", "qwen", "motion"),
        default="yolo",
        help="Hand gate: YOLO-World (default), Qwen yes/no (one more API call per frame), or "
        "motion: local, no call - Qwen is asked only when the board is still and has changed",
    )
    p.add_argument(
        "--hand-conf",
        type=float,
        default=None,
        help="Hand threshold (YOLO default 0.05, Qwen default 0.5)",
    )
    return p.parse_args()


def resolve_frame_source(live: bool, source: str | None, video: Path | None) -> tuple[bool, Path, str]:
    """Pick Pi stills vs video file. Scoring, IoU, overlay, and models stay the same."""
    src = (source or "").strip().lower() or None
    if live or src in {"rpi", "pi", "raspberry"}:
        return True, video or Path("live"), "rpi"
    if src == "video" or (src is None and video is not None):
        if video is None or not Path(video).is_file():
            raise SystemExit("video source needs a video file, e.g. --source video data/raw/IMG_2014.MOV")
        return False, Path(video), "video"
    raise SystemExit("pass --source rpi  or  --source video <file.MOV>  (or --live)")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def _write_json_atomic(path: Path, data: dict) -> None:
    """Written whole or not at all: the VMS reads this file while the coach writes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def api_sidecar(frame_i: int, t: float, live_name: str, overlay_name: str, response: dict) -> dict:
    return {
        "frame": int(frame_i),
        "t": float(t),
        "live": live_name,
        "overlay": overlay_name,
        "response": response,
    }


def run_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def live_dump_dir(reports: Path, stamp: str) -> Path:
    return reports / f"live_coach_{stamp}"


def unused_live_dump_dir(parent: Path, stamp: str | None = None) -> Path:
    stamp = stamp or run_stamp()
    path = live_dump_dir(parent, stamp)
    n = 2
    while path.exists():
        path = live_dump_dir(parent, f"{stamp}_{n}")
        n += 1
    return path


def live_overlay_name(index: int, t: float) -> str:
    return f"live_{index:04d}_t{t:07.2f}s.jpg"


def prompt_blink_on(t: float) -> bool:
    """Place-instruction lines stay on (no blink). `t` kept for overlay callers."""
    return True


def dialog_place_line(hold_pst: str | None) -> str | None:
    """Instruction in the yellow dialog. Class name is drawn separately."""
    if hold_pst is None:
        return FIRST_PLACE
    if hold_pst == "ok":
        return NEXT_PLACE
    return None


def letterbox_bgr(img: np.ndarray, size_wh: tuple[int, int], fill=(18, 18, 18)) -> np.ndarray:
    """Fit img into (width, height) with letterbox, for appending the summary to the MP4."""
    tw, th = int(size_wh[0]), int(size_wh[1])
    if tw < 2 or th < 2:
        raise ValueError(f"letterbox size must be >= 2, got {size_wh}")
    h, w = img.shape[:2]
    scale = min(tw / max(w, 1), th / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((th, tw, 3), fill, dtype=np.uint8)
    x = (tw - nw) // 2
    y = (th - nh) // 2
    canvas[y : y + nh, x : x + nw] = resized
    return canvas


def scale_output(img: np.ndarray, scale: float = OUTPUT_SCALE) -> np.ndarray:
    """Resize for disk/video. Aspect ratio is kept; even size for H.264 yuv420p."""
    if scale <= 0:
        raise ValueError(f"--scale must be > 0, got {scale}")
    if abs(scale - 1.0) < 1e-9:
        h, w = img.shape[:2]
        return img if (w % 2 == 0 and h % 2 == 0) else img[: h - h % 2, : w - w % 2]
    h, w = img.shape[:2]
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    nw -= nw % 2
    nh -= nh % 2
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def remux_h264(path: Path) -> None:
    """Re-encode mp4v → H.264 yuv420p so the file does not play as a green screen."""
    try:
        import imageio_ffmpeg
    except ImportError:
        print("imageio-ffmpeg not installed; MP4 may play green in some viewers", flush=True)
        return
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = path.with_name(path.stem + ".h264.mp4")
    cmd = [
        exe,
        "-y",
        "-i",
        str(path),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-800:], file=sys.stderr)
        return
    tmp.replace(path)


def pose_from_aabb(x: float, y: float, w: float, h: float) -> BoardPose:
    quad = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return BoardPose(quad=quad, aabb=(int(x), int(y), int(w), int(h)))


def as_pose(obj) -> BoardPose:
    if isinstance(obj, BoardPose):
        return obj
    x, y, w, h = obj
    return pose_from_aabb(x, y, w, h)


def aabb_of_quad(quad: np.ndarray) -> tuple[int, int, int, int]:
    xs, ys = quad[:, 0], quad[:, 1]
    x1, y1 = int(np.floor(xs.min())), int(np.floor(ys.min()))
    x2, y2 = int(np.ceil(xs.max())), int(np.ceil(ys.max()))
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def axis_error_deg(rect) -> float:
    """0° = axis-aligned; 45° = diamond. OpenCV minAreaRect angle is the first side."""
    ang = abs(float(rect[2])) % 90.0
    return float(min(ang, 90.0 - ang))


def aabb_looks_like_board(aabb, shape) -> bool:
    x, y, w, h = [int(v) for v in aabb]
    H, W = int(shape[0]), int(shape[1])
    if w < 80 or h < 160:
        return False
    rar = w / max(h, 1.0)
    if not (0.22 <= rar <= 0.55):
        return False
    frac = (w * h) / max(W * H, 1)
    return 0.08 <= frac <= 0.62


def _outward_edge(col_s: np.ndarray, origin: int, direction: int) -> int:
    n = len(col_s)
    if direction > 0:
        mx = float(col_s[origin:].max()) if origin < n else 0.0
    else:
        mx = float(col_s[: origin + 1].max()) if origin >= 0 else 0.0
    thr = 0.50 * mx
    last = origin
    low = 0
    i = origin
    while True:
        i += direction
        if i <= 0 or i >= n - 1:
            break
        if col_s[i] >= thr:
            last = i
            low = 0
        else:
            low += 1
            if last != origin and low > 48:
                break
    return int(last)


def board_aabb_from_edges(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """Axis-aligned board box from the long vertical edges (fast; no minAreaRect tilt)."""
    H, W = img.shape[:2]
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    blur = cv2.GaussianBlur(v, (5, 5), 0)
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    y0, y1 = int(0.10 * H), int(0.88 * H)
    col = gx[y0:y1].mean(0)
    col_s = np.convolve(col, np.ones(21, dtype=np.float64) / 21.0, mode="same")
    col_s[: int(0.05 * W)] = 0
    col_s[int(0.95 * W) :] = 0
    origin = W // 2
    left = _outward_edge(col_s, origin, -1)
    right = _outward_edge(col_s, origin, 1)
    if right - left < 0.20 * W:
        return None
    pad = int(round(0.04 * (right - left)))
    left = max(0, left - pad)
    right = min(W, right + pad)
    strip = v[:, left:right]
    frac = (strip > 35).mean(axis=1)
    frac_s = np.convolve(frac, np.ones(9, dtype=np.float64) / 9.0, mode="same")
    on = frac_s > 0.12
    on[: int(0.04 * H)] = False
    best = (0, 0, 0)
    i = 0
    while i < H:
        if on[i]:
            j = i
            while j < H and on[j]:
                j += 1
            if j - i > best[0]:
                best = (j - i, i, j)
            i = j
        else:
            i += 1
    top, bot = best[1], best[2]
    if bot - top < 0.35 * H:
        return None
    py = int(0.01 * H)
    top = max(0, top - py)
    bot = min(H, bot + py)
    return left, top, right - left, bot - top


def pose_from_contour(cnt) -> BoardPose:
    """Prefer AABB when the board is upright so a ragged mask cannot draw a diamond."""
    rect = cv2.minAreaRect(cnt)
    if axis_error_deg(rect) <= 18.0:
        x, y, w, h = cv2.boundingRect(cnt)
        return pose_from_aabb(x, y, w, h)
    quad = quad_from_min_area_rect(rect)
    return BoardPose(quad=quad, aabb=aabb_of_quad(quad))


def quad_from_min_area_rect(rect) -> np.ndarray:
    """tl, tr, br, bl. Long axis is board v (row 1 → 63); short axis is u."""
    (cx, cy), (rw, rh), _ang = rect
    rw, rh = float(rw), float(rh)
    box = cv2.boxPoints(rect).astype(np.float32)
    p0 = box[0]
    near = sorted(((float(np.linalg.norm(box[i] - p0)), i) for i in range(1, 4)))
    e1 = box[near[0][1]] - p0
    e2 = box[near[1][1]] - p0
    if float(np.linalg.norm(e1)) >= float(np.linalg.norm(e2)):
        long_vec = e1
    else:
        long_vec = e2
    v_hat = long_vec / max(float(np.linalg.norm(long_vec)), 1e-6)
    if float(v_hat[0] + v_hat[1]) < 0:
        v_hat = -v_hat
    u_hat = np.array([v_hat[1], -v_hat[0]], dtype=np.float32)
    half_v = 0.5 * max(rw, rh)
    half_u = 0.5 * min(rw, rh)
    c = np.array([cx, cy], dtype=np.float32)
    tl = c - half_v * v_hat - half_u * u_hat
    tr = c - half_v * v_hat + half_u * u_hat
    br = c + half_v * v_hat + half_u * u_hat
    bl = c + half_v * v_hat - half_u * u_hat
    return np.stack([tl, tr, br, bl]).astype(np.float32)


def _board_mask_ranges():
    return (
        ((0, 0, 180), (180, 40, 255)),
        ((0, 0, 160), (180, 55, 255)),
        ((0, 0, 170), (40, 50, 255)),
        ((0, 0, 150), (180, 50, 255)),
        ((0, 0, 175), (30, 45, 255)),
    )


def _score_board_contour(cnt, W: int, H: int) -> float | None:
    area = float(cv2.contourArea(cnt))
    if area < 8000:
        return None
    rect = cv2.minAreaRect(cnt)
    rw, rh = rect[1]
    short, long = min(rw, rh), max(rw, rh)
    if long < 180 or short < 70:
        return None
    rar = short / max(long, 1.0)
    if not (0.26 <= rar <= 0.52):
        return None
    frac = area / max(W * H, 1)
    if not (0.07 <= frac <= 0.55):
        return None
    return area


def board_pose(img: np.ndarray) -> BoardPose:
    """Localize the breadboard. Upright boards use an axis-aligned box; tilt only if real."""
    H, W = img.shape[:2]
    aabb = board_aabb_from_edges(img)
    if aabb is not None and aabb_looks_like_board(aabb, img.shape):
        return pose_from_aabb(*aabb)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best = None
    for lo, hi in _board_mask_ranges():
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            score = _score_board_contour(cnt, W, H)
            if score is None:
                continue
            err = axis_error_deg(cv2.minAreaRect(cnt))
            score = float(score) * (1.0 - 0.04 * err)
            if best is None or score > best[0]:
                best = (score, cnt)
    if best is not None:
        return pose_from_contour(best[1])
    if aabb is not None:
        return pose_from_aabb(*aabb)
    return pose_from_aabb(int(W * 0.18), int(H * 0.08), int(W * 0.64), int(H * 0.88))


def board_bbox(img: np.ndarray) -> tuple[int, int, int, int]:
    return board_pose(img).aabb


def xy_to_uv(xy, pose: BoardPose) -> tuple[float, float]:
    pt = np.float32([[xy[0], xy[1]]]).reshape(1, 1, 2)
    uv = cv2.perspectiveTransform(pt, pose.Hinv)[0, 0]
    return float(uv[0]), float(uv[1])


def uv_to_xy(uv, pose: BoardPose) -> tuple[float, float]:
    pt = np.float32([[uv[0], uv[1]]]).reshape(1, 1, 2)
    xy = cv2.perspectiveTransform(pt, pose.H)[0, 0]
    return float(xy[0]), float(xy[1])


def box_to_uv(box, pose: BoardPose) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    uvs = [xy_to_uv(p, pose) for p in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
    us = [p[0] for p in uvs]
    vs = [p[1] for p in uvs]
    return min(us), min(vs), max(us), max(vs)


def uv_box_to_quad(uv_box, pose: BoardPose) -> np.ndarray:
    u1, v1, u2, v2 = uv_box
    return np.float32(
        [
            uv_to_xy((u1, v1), pose),
            uv_to_xy((u2, v1), pose),
            uv_to_xy((u2, v2), pose),
            uv_to_xy((u1, v2), pose),
        ]
    )


def uv_box_to_aabb(uv_box, pose: BoardPose) -> tuple[int, int, int, int]:
    quad = uv_box_to_quad(uv_box, pose)
    x, y, w, h = aabb_of_quad(quad)
    return x, y, x + w, y + h


def map_box(box, src_bb, dst_bb) -> tuple[int, int, int, int]:
    src, dst = as_pose(src_bb), as_pose(dst_bb)
    return uv_box_to_aabb(box_to_uv(box, src), dst)


def gold_uv_for(uid: str, gold_uv: dict | None, gold_pose: BoardPose) -> tuple[float, float, float, float]:
    if gold_uv and uid in gold_uv:
        return gold_uv[uid]
    for _, u, box in GOLD_STEPS:
        if u == uid:
            return box_to_uv(box, gold_pose)
    raise KeyError(uid)


def export_gold_board_norm(
    gold_img: np.ndarray, path: Path | None = None, pose: BoardPose | None = None
) -> dict:
    """Write gold component boxes in board-normalized (u, v) so zoom/size drop out."""
    path = GOLD_NORM if path is None else path
    pose = pose if pose is not None else board_pose(gold_img)
    steps = []
    for step, uid, box in GOLD_STEPS:
        uv = box_to_uv(box, pose)
        steps.append(
            {
                "step": step,
                "uid": uid,
                "box_px": [int(v) for v in box],
                "uv": [round(float(v), 6) for v in uv],
            }
        )
    data = {
        "schema": "veriproc.gold_board.v1",
        "source": GOLD_FRAME.name,
        "image_wh": [int(gold_img.shape[1]), int(gold_img.shape[0])],
        "board_quad_px": [[round(float(x), 2), round(float(y), 2)] for x, y in pose.quad],
        "board_aabb_px": [int(v) for v in pose.aabb],
        "uv_space": "u left→right (+L→+R), v top→bottom (row 1→63), 0–1, independent of board size/zoom",
        "steps": steps,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return data


def load_gold_uv(path: Path | None = None) -> dict[str, tuple[float, float, float, float]]:
    data = json.loads((GOLD_NORM if path is None else path).read_text())
    out: dict[str, tuple[float, float, float, float]] = {}
    for item in data.get("steps", []):
        u1, v1, u2, v2 = item["uv"]
        out[str(item["uid"])] = (float(u1), float(v1), float(u2), float(v2))
    return out


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / area if area else 0.0


def center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def center_dist(a, b) -> float:
    ac, bc = center(a), center(b)
    return float(np.hypot(ac[0] - bc[0], ac[1] - bc[1]))


def box_wh(box) -> tuple[int, int]:
    return int(box[2] - box[0]), int(box[3] - box[1])


def box_area(box) -> int:
    w, h = box_wh(box)
    return max(0, w) * max(0, h)


# Min width, height, area on a 720-wide frame. Tiny hole / noise boxes fail these.
CLASS_MIN = {
    "usb_uart": (90, 40, 5000),
    "ic_dip8": (36, 36, 1600),
    "imu_breakout": (60, 60, 5000),
    "crystal_oscillator": (48, 22, 1400),
    "electrolytic_capacitor": (36, 36, 1600),
    "header_pin": (16, 16, 280),
}
# The same floors under the part names from the parts guide (2026-12-04 rename).
CLASS_MIN.update({
    "hx711_module": CLASS_MIN["usb_uart"],
    "logic_level_converter": CLASS_MIN["ic_dip8"],
    "ads1220_module": CLASS_MIN["imu_breakout"],
    "lc_filter_module": CLASS_MIN["crystal_oscillator"],
    "capacitor_470uf_25v": CLASS_MIN["electrolytic_capacitor"],
    "10_uf_25v_capacitor": CLASS_MIN["header_pin"],
})


def plausible_box(lab: str, box, frame_w: int, frame_h: int) -> bool:
    bw, bh = box_wh(box)
    if bw < 1 or bh < 1:
        return False
    s = min(frame_w, frame_h) / 720.0
    mw, mh, ma = CLASS_MIN.get(lab, (28, 28, 900))
    return bw >= mw * s and bh >= mh * s and bw * bh >= ma * s * s


def inter_area(a, b) -> int:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    return iw * ih


def drop_nested(hits: list[Hit]) -> list[Hit]:
    """Drop a box that sits mostly inside a larger one (hole inside a part, etc.)."""
    order = sorted(hits, key=lambda h: box_area(h.box), reverse=True)
    kept: list[Hit] = []
    for h in order:
        area = box_area(h.box)
        if area <= 0:
            continue
        if any(inter_area(h.box, k.box) / area >= 0.65 or iou(h.box, k.box) >= 0.45 for k in kept):
            continue
        kept.append(h)
    return kept


def norm_label(lab) -> str:
    return str(lab or "").strip().lower().replace(" ", "_").replace("-", "_")


# Other names Qwen answers for a gold label. Used only when the gold has the label and not the alias.
LABEL_ALIASES = {"logic_level_converter": "ic_dip8", "level_converter": "ic_dip8", "llc": "ic_dip8"}


def gold_label(lab) -> str:
    """Qwen's label as the gold names it."""
    lab = norm_label(lab)
    labels = set(GOLD_LABELS.values())
    if lab not in labels and LABEL_ALIASES.get(lab) in labels:
        return LABEL_ALIASES[lab]
    return lab


def vl_class(uid: str) -> str:
    """The label Qwen is asked for for this gold part (gold.json "label")."""
    return GOLD_LABELS.get(uid) or uid.split("_", 1)[1]


def _centre(box, axis: int) -> float:
    return (box[axis] + box[axis + 2]) / 2.0


def assign_uids(
    labeled: list[tuple[str, tuple[int, int, int, int]]],
    want_uids: set[str] | None = None,
) -> list[Hit]:
    """Map VL labels to gold unique ids, from the gold's own labels (any part name works).

    A label one gold part has: its largest box. A label several parts share (two crystals, two
    capacitors): parts and boxes are both sorted along the axis the gold boxes spread on (the
    crystals sit one above the other, the capacitors side by side), and matched by rank - with as
    many boxes as parts, in order; with fewer, the earlier STEPs get them (the next to place).
    No leftover extra boxes. No color re-label.
    """
    want = GOLD_UIDS if want_uids is None else want_uids
    groups: dict[str, list] = {}
    for lab, box in labeled:
        lab = gold_label(lab)
        if not lab or box[2] <= box[0]:
            continue
        groups.setdefault(lab, []).append(box)

    parts_of: dict[str, list] = {}
    for step, uid, gbox in GOLD_STEPS:
        parts_of.setdefault(vl_class(uid), []).append((step, uid, gbox))

    hits: dict[str, tuple[int, int, int, int]] = {}
    for lab, boxes in groups.items():
        parts = parts_of.get(lab)
        if not parts:
            continue
        if len(parts) == 1:
            if parts[0][1] in want:
                hits[parts[0][1]] = max(boxes, key=box_area)
            continue
        xs = [_centre(g, 0) for _, _, g in parts]
        ys = [_centre(g, 1) for _, _, g in parts]
        axis = 0 if max(xs) - min(xs) >= max(ys) - min(ys) else 1
        parts = sorted(parts, key=lambda p: _centre(p[2], axis))
        boxes = sorted(boxes, key=lambda b: _centre(b, axis))
        wanted = [(rank, p) for rank, p in enumerate(parts) if p[1] in want]
        if not wanted:
            continue
        nb, n_parts = len(boxes), len(parts)
        if nb >= n_parts or len(wanted) == 1:
            # every part can have its own box (or only one is wanted): rank among all the parts
            for rank, (_, uid, _) in wanted:
                hits[uid] = boxes[int(round(rank * (nb - 1) / (n_parts - 1)))]
            continue
        # fewer boxes than parts: the earliest STEPs wanted get them, still in position order
        take = sorted(sorted(wanted, key=lambda w: w[1][0])[:nb], key=lambda w: w[0])
        if len(take) == 1:
            hits[take[0][1][1]] = boxes[0]
            continue
        for i, (_, (_, uid, _)) in enumerate(take):
            hits[uid] = boxes[int(round(i * (nb - 1) / (len(take) - 1)))]
    return [Hit(uid, box) for uid, box in hits.items()]


def scale_bbox(bbox, w, h) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if max(x1, y1, x2, y2) <= 1000.0:
        x1, x2 = x1 / 1000.0 * w, x2 / 1000.0 * w
        y1, y2 = y1 / 1000.0 * h, y2 / 1000.0 * h
    x1, x2 = int(np.clip(min(x1, x2), 0, w - 1)), int(np.clip(max(x1, x2), 0, w - 1))
    y1, y2 = int(np.clip(min(y1, y2), 0, h - 1)), int(np.clip(max(y1, y2), 0, h - 1))
    if x2 - x1 < 6 or y2 - y1 < 6:
        return 0, 0, 0, 0
    return x1, y1, x2, y2


BOARD_LABELS = {BOARD_LABEL, "board", "solderless_breadboard"}


def hits_from_vl(
    resp: DetectResponse | list,
    frame: np.ndarray,
    want_uids: set[str] | None = None,
    origin: tuple | None = None,
    merge_same: bool = False,
) -> list[Hit]:
    """Map Qwen JSON detections onto gold unique ids. Scoring stays in the coach.

    `origin` = (x0, y0, k, full_w, full_h) when `frame` is a crop of the full still, scaled by k:
    boxes come back in full-still pixels and are judged at full-still size.
    `merge_same` joins the boxes of one label into one (a crop around one part: enlarged, Qwen
    sometimes boxes the two ends of a crystal module separately)."""
    if isinstance(resp, DetectResponse):
        items: list[VlBox] = resp.detections
    else:
        items = [VlBox.from_dict(item) for item in resp if isinstance(item, dict)]
    h, w = frame.shape[:2]
    x0, y0, k = 0, 0, 1.0
    if origin is not None:
        x0, y0, k, w_full, h_full = origin
    else:
        w_full, h_full = w, h
    labeled = []
    for item in items:
        lab = item.label.strip().lower().replace(" ", "_")
        bbox = item.bbox_2d
        if not lab or lab in BOARD_LABELS or len(bbox) != 4:
            continue
        lab = gold_label(lab)
        box = scale_bbox(bbox, w, h)
        if box[2] <= box[0]:
            continue
        if origin is not None:
            box = tuple(int(round(v / k)) + off for v, off in zip(box, (x0, y0, x0, y0)))
        labeled.append((lab, box))
    if merge_same:
        joined: dict[str, tuple[int, int, int, int]] = {}
        for lab, box in labeled:
            b = joined.get(lab)
            joined[lab] = box if b is None else (
                min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3]))
        labeled = list(joined.items())
    labeled = [(lab, box) for lab, box in labeled if plausible_box(lab, box, w_full, h_full)]
    return drop_nested(assign_uids(labeled, want_uids=want_uids))


def aabb_to_xyxy(aabb) -> tuple[int, int, int, int]:
    x, y, w, h = aabb
    return int(x), int(y), int(x + w), int(y + h)


def pad_xyxy(box, pad: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    pw = max(0.0, (x2 - x1) * float(pad))
    ph = max(0.0, (y2 - y1) * float(pad))
    return x1 - pw, y1 - ph, x2 + pw, y2 + ph


def _hand_xyxy(box) -> tuple[float, float, float, float] | None:
    if box is None:
        return None
    if hasattr(box, "xyxy"):
        xy = list(box.xyxy)
    elif isinstance(box, dict):
        xy = list(box.get("xyxy") or box.get("bbox") or [])
    else:
        xy = list(box)
    if len(xy) != 4:
        return None
    x1, y1, x2, y2 = (float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def boxes_hit_board(boxes, pose, pad: float = 0.06) -> bool:
    """True if any hand-style xyxy overlaps the padded last-frame board AABB."""
    if pose is None:
        return False
    region = pad_xyxy(aabb_to_xyxy(as_pose(pose).aabb), pad)
    for box in boxes or []:
        xy = _hand_xyxy(box)
        if xy is not None and iou(xy, region) > 0:
            return True
    return False


def skip_qwen_for_hand(hand: bool, boxes, pose) -> bool:
    """Skip Qwen only when a hand is on the white board.

    YOLO still runs on the full still. The board region is the last Qwen
    `breadboard` box (stable; not re-estimated this frame). Until that
    exists, any hand skips Qwen (same as the old whole-image gate).
    """
    if not hand:
        return False
    if pose is None:
        return True
    if not boxes:
        return True
    return boxes_hit_board(boxes, pose)


def pose_from_vl_board(resp: DetectResponse | list, frame: np.ndarray) -> BoardPose | None:
    """Largest Qwen breadboard box → axis-aligned BoardPose. None if missing/tiny."""
    if isinstance(resp, DetectResponse):
        items: list[VlBox] = resp.detections
    else:
        items = [VlBox.from_dict(item) for item in resp if isinstance(item, dict)]
    h, w = frame.shape[:2]
    best = None
    for item in items:
        lab = item.label.strip().lower().replace(" ", "_")
        if lab not in BOARD_LABELS or len(item.bbox_2d) != 4:
            continue
        box = scale_bbox(item.bbox_2d, w, h)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        area = box_area(box)
        if best is None or area > best[0]:
            best = (area, box)
    if best is None:
        return None
    x1, y1, x2, y2 = best[1]
    aabb = (x1, y1, x2 - x1, y2 - y1)
    if not aabb_looks_like_board(aabb, frame.shape):
        if best[0] < 0.06 * w * h:
            return None
    return pose_from_aabb(*aabb)


# The board is fixed on the station, but Qwen's breadboard box is not: a hand or an arm over one end,
# or a part on the edge, and the box comes back hundreds of pixels short (2026-12-04: the crop for
# one STEP moved 300 px between calls). Every expected position comes from this box, so one bad box
# put a correctly placed part "wrong". The coach keeps the board where it is.
BOARD_AGREE_IOU = 0.85       # a box this close to the kept board is the same board
BOARD_SMOOTH = 0.2           # ... and moves the kept board this far towards it (slow drift)
BOARD_MOVE_N = 3             # this many boxes in a row that agree with each other, not with the
                             # kept board: the board really moved


def _mean_box(boxes) -> tuple[int, int, int, int]:
    return tuple(int(round(sum(b[i] for b in boxes) / len(boxes))) for i in range(4))


class BoardLock:
    """Where the board is: Qwen's breadboard boxes, filtered."""

    def __init__(self):
        self.box = None              # kept board, xyxy
        self.sure = False            # two boxes agreed (the first one could be a bad one)
        self.odd: list = []          # recent boxes that disagree with the kept board

    @property
    def pose(self):
        if self.box is None:
            return None
        x1, y1, x2, y2 = self.box
        return pose_from_aabb(x1, y1, x2 - x1, y2 - y1)

    def update(self, pose) -> str:
        """Feed one Qwen board pose (or None). Returns what it did: "first", "kept", "moved",
        "ignored" or "none"."""
        if pose is None:
            return "none"
        box = aabb_to_xyxy(as_pose(pose).aabb)
        if self.box is None:
            self.box, self.sure, self.odd = box, False, []
            return "first"
        if iou(box, self.box) >= BOARD_AGREE_IOU:
            k = BOARD_SMOOTH if self.sure else 0.5
            self.box = tuple(int(round((1 - k) * a + k * b)) for a, b in zip(self.box, box))
            self.sure, self.odd = True, []
            return "kept"
        if not self.sure:
            self.box, self.odd = box, []         # the first box was the odd one
            return "first"
        self.odd = (self.odd + [box])[-BOARD_MOVE_N:]
        if len(self.odd) == BOARD_MOVE_N and all(
                iou(a, b) >= BOARD_AGREE_IOU for a in self.odd for b in self.odd):
            self.box, self.odd = _mean_box(self.odd), []
            return "moved"
        return "ignored"


def padded_board_crop(img: np.ndarray, pose, pad: float = 0.08) -> tuple[np.ndarray, int, int]:
    """Crop a padded AABB around the localized board. Boxes are in this crop until offset."""
    pose = as_pose(pose)
    x, y, w, h = pose.aabb
    px, py = int(round(w * pad)), int(round(h * pad))
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(img.shape[1], x + w + px)
    y2 = min(img.shape[0], y + h + py)
    if x2 - x1 < 32 or y2 - y1 < 32:
        return img, 0, 0
    return img[y1:y2, x1:x2], x1, y1


def offset_hits(hits: list[Hit], x0: int, y0: int) -> list[Hit]:
    if x0 == 0 and y0 == 0:
        return hits
    out = []
    for h in hits:
        x1, y1, x2, y2 = h.box
        out.append(Hit(h.uid, (x1 + x0, y1 + y0, x2 + x0, y2 + y0), h.score))
    return out


# The area around the current STEP sent to Qwen once the board is known (--crop): the gold box
# plus this much on every side (x its long side, at least CROP_PAD_PX), so a part placed a bit
# off is still in view. A crop smaller than CROP_MIN_SIDE is enlarged before it is sent.
CROP_PAD = 1.0
CROP_PAD_PX = 96
CROP_MIN_SIDE = 512
BOARD_REFRESH_S = 30.0       # ask the whole frame (and the board box) again at least this often


def step_roi(expected, frame_shape, pad: float = CROP_PAD, min_px: int = CROP_PAD_PX):
    """xyxy crop around the gold part's box on the live still, clipped to the frame."""
    x1, y1, x2, y2 = [int(v) for v in expected]
    m = max(int(round(pad * max(x2 - x1, y2 - y1))), int(min_px))
    h, w = frame_shape[:2]
    box = (max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m))
    if box[2] - box[0] < 32 or box[3] - box[1] < 32:
        return None
    return box


# --hand-backend motion: a hand check without asking the API. Two stills ~0.3 s apart are compared
# on the board (a 1/4-size grey copy, blurred, specks removed): a lot of change = a hand moving,
# wait. Qwen is asked when the board is still AND differs from the still it was last asked about,
# so it is free the moment the hand leaves instead of busy with an 8 s call on an old picture.
MOTION_SCALE = 4             # measured on a 1/MOTION_SCALE grey copy
MOTION_DIFF = 30             # grey levels: a pixel that moved this much has changed
MOVE_PX = 150                # changed pixels (small copy) between two stills: something moves
CHANGE_PX = 20               # changed pixels since the last ask: the board changed (a header pin
                             # is ~10x10 px in the small copy)
STILL_GAP_S = 1.0            # two stills further apart than this prove nothing about stillness
RECHECK_S = 8.0              # an unchanged board is asked again after this long anyway


def motion_small(frame: np.ndarray) -> np.ndarray:
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape[:2]
    small = cv2.resize(grey, (max(1, w // MOTION_SCALE), max(1, h // MOTION_SCALE)),
                       interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


_SPECK = np.ones((3, 3), np.uint8)


def changed_px(a: np.ndarray, b: np.ndarray, region=None) -> int:
    """Changed pixels between two motion_small() copies inside `region` (full-still xyxy)."""
    if a.shape != b.shape:
        return a.size
    if region is not None:
        x1, y1, x2, y2 = [max(0, int(v) // MOTION_SCALE) for v in region]
        a, b = a[y1:y2, x1:x2], b[y1:y2, x1:x2]
        if a.size == 0:
            return 0
    diff = (cv2.absdiff(a, b) > MOTION_DIFF).astype(np.uint8)
    return int(cv2.countNonZero(cv2.morphologyEx(diff, cv2.MORPH_OPEN, _SPECK)))


class MotionGate:
    """Decides, from the stills alone, whether this one is worth a Qwen call."""

    def __init__(self):
        self.prev = None
        self.prev_t = None
        self.asked_img = None
        self.asked_t = None
        self.asked_step = None
        self._last = None

    def reset(self) -> None:
        self.__init__()

    def check(self, frame: np.ndarray, now: float, region=None, step=None) -> str | None:
        """None = ask Qwen now. Otherwise why not: "settling" (no recent still to compare with),
        "moving" (a hand / the board moves) or "unchanged" (same picture as the last ask)."""
        small = motion_small(frame)
        prev, prev_t = self.prev, self.prev_t
        self.prev, self.prev_t, self._last = small, now, small
        if prev is None or now - prev_t > STILL_GAP_S:
            return "settling"
        if changed_px(prev, small, region) >= MOVE_PX:
            return "moving"
        if (self.asked_img is not None and step == self.asked_step
                and now - self.asked_t < RECHECK_S
                and changed_px(self.asked_img, small, region) < CHANGE_PX):
            return "unchanged"
        return None

    def asked(self, step, now: float) -> None:
        """Qwen was just asked about the still check() last saw."""
        self.asked_img, self.asked_t, self.asked_step = self._last, now, step

    def ask_again(self) -> None:
        """The last ask was only a crop that did not pass: the same picture is worth a
        whole-frame ask, so "unchanged" must not hold it back."""
        self.asked_img = None


class Qwen3VLDetector:
    """Coach-side adapter: one JPEG to the Qwen client, JSON boxes, then gold uids."""

    def __init__(self, client, model_id: str):
        self.client = client
        self.model_id = model_id

    def hand_present(self, frame: np.ndarray, thr: float = HAND_THR) -> bool:
        """True if P(hand) >= thr. Qwen fallback; default gate is YOLO-World."""
        resp = self.client.infer_hand(HandRequest.from_bgr(frame, conf=thr))
        return bool(resp.hand)

    def detect(
        self,
        frame: np.ndarray,
        pose=None,
        labels: list[str] | None = None,
        want_uids: set[str] | None = None,
        roi=None,
    ) -> tuple[list[Hit], DetectResponse, dict]:
        """Ask Qwen for `labels` (and the breadboard) on the whole still - or, with `roi` (xyxy),
        only for the parts inside that area: no breadboard box, fewer image and reply tokens."""
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = roi if roi is not None else (0, 0, fw, fh)
        view, x0, y0 = frame[y1:y2, x1:x2], x1, y1
        k = 1.0
        if roi is not None and max(view.shape[:2]) < CROP_MIN_SIDE:
            k = CROP_MIN_SIDE / float(max(view.shape[:2]))     # small parts: let Qwen see them big
            view = cv2.resize(view, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        prompt = detect_prompt(labels, include_board=roi is None)
        req = DetectRequest.from_bgr(view, model=self.model_id, prompt=prompt)
        resp = self.client.infer(req)
        hits = hits_from_vl(resp, view, want_uids=want_uids, origin=(x0, y0, k, fw, fh),
                            merge_same=roi is not None)
        board = pose_from_vl_board(resp, view) if roi is None else None
        meta = {
            "crop_xy": [int(x0), int(y0)],
            "crop_wh": [int(x2 - x1), int(y2 - y1)],
            "crop_scale": round(k, 3),
            "prompt_classes": list(labels or []),
            "board_source": "qwen" if board is not None else "none",
            "board_aabb": list(board.aabb) if board is not None else None,
            "board_pose": board,
        }
        return hits, resp, meta


def _crop(img: np.ndarray, box) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    return img[y1:y2, x1:x2]


def _mean_v(bgr: np.ndarray) -> float:
    if bgr.size == 0:
        return 0.0
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].mean())


def _mask_cx(mask: np.ndarray) -> float | None:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()) / max(mask.shape[1], 1)


def orient_ok(img: np.ndarray, uid: str, box) -> bool:
    """Facing vs assembly_steps_orient.md (rot=0 gold still)."""
    crop = _crop(img, box)
    if crop.size == 0 or min(crop.shape[:2]) < 6:
        return False
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    dark = hsv[:, :, 2] < 95
    mx, my = max(1, w // 2), max(1, h // 2)
    top, bot = crop[:my], crop[my:]

    if uid == "C01_usb_uart":
        if w < h * 1.15:
            return False
        return float(dark[:, mx:].mean()) > float(dark[:, :mx].mean())
    if uid == "C02_ic_dip8":
        if w < h * 0.45:
            return False
        return True
    if uid == "C03_imu_breakout":
        if w > h * 1.35:
            return False
        return _mean_v(top) <= _mean_v(bot) + 8
    if uid in ("C04_crystal_oscillator", "C05_crystal_oscillator"):
        return w > h * 1.05
    if uid in ("C06_electrolytic_capacitor", "C07_electrolytic_capacitor"):
        # Not checked. A round can seen from above has no reliable "which way": measured on the
        # gold photo (2026-12-04), shifting the box 4 px moved the orange / white / dark centres
        # more than turning the capacitor 180 deg did. The old rules (orange cx < 0.55, white cx
        # in 0.28-0.72) only held on the old, shifted gold box, and flipped red at random on the
        # box that fits the part.
        return True
    if uid == "C08_header_pin":
        ar = w / max(h, 1)
        return 0.4 <= ar <= 2.4
    return True


# POSITION. IoU 0.8 failed most good placements: Qwen's box drifts a few pixels from frame to
# frame, and on a small part (header pin ~40 px) that alone drops the IoU under 0.8 - one live run
# had 190 of 364 frames "found, position wrong". So: IoU >= --iou (0.5), or the centres within
# --center-tol of the gold box's SHORT side (a part one row off still fails) with a similar size.
IOU_DEFAULT = 0.5
CENTER_TOL = 0.3
SIZE_RANGE = (0.4, 2.5)      # Qwen box area / gold box area for the centre test


def placed_ok(hit_box, expected, live_bb=None, iou_thr=IOU_DEFAULT, expected_uv=None,
              live_pose=None, center_tol=CENTER_TOL) -> bool:
    """Correct POSITION: the Qwen box overlaps the gold part's box on this frame (IoU >= `--iou`),
    or its centre is within `center_tol` x the gold box's short side and its size is similar.

    `hit_box` is the VL `bbox_2d` in pixels. `expected` is that gold part's box
    warped onto the live still (same PLACE HERE rectangle). Not the board box.
    """
    if iou(hit_box, expected) >= float(iou_thr):
        return True
    ew, eh = box_wh(expected)
    if ew < 1 or eh < 1 or center_tol <= 0:
        return False
    ratio = box_area(hit_box) / float(ew * eh)
    if not SIZE_RANGE[0] <= ratio <= SIZE_RANGE[1]:
        return False
    return center_dist(hit_box, expected) <= float(center_tol) * min(ew, eh)


def gold_expected(uid: str, gold_bb, live_bb, gold_uv=None):
    gold_pose, live_pose = as_pose(gold_bb), as_pose(live_bb)
    uv = gold_uv_for(uid, gold_uv, gold_pose)
    return uv_box_to_aabb(uv, live_pose)


def put_label(img, x, y, text, color, scale=0.70, thickness=2) -> tuple[int, int, int, int]:
    """Unfilled label: outline + color, no background rectangle."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = int(np.clip(x, 2, img.shape[1] - tw - 4))
    y = int(np.clip(y, th + 4, img.shape[0] - 4))
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return x, y, tw, th


LIVE_LABEL_X = 8
LIVE_LABEL_SCALE = 0.58 * 2
LIVE_LABEL_THICK = 4


def draw_row_label(img, box, text, color, baseline: int | None = None) -> int:
    """Id at a fixed left margin, same row as the box, doubled type, leader in."""
    x1, y1, x2, y2 = [int(v) for v in box]
    cy = (y1 + y2) // 2
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, LIVE_LABEL_SCALE, LIVE_LABEL_THICK)
    ty = (baseline if baseline is not None else cy + th // 2)
    x, y, tw, th = put_label(img, LIVE_LABEL_X, ty, text, color, LIVE_LABEL_SCALE, LIVE_LABEL_THICK)
    cv2.line(img, (x + tw + 6, y - th // 2), (x1, cy), color, 2, cv2.LINE_AA)
    return y


def draw_board_quad(img, pose, color=BOARD_BGR, thickness=2) -> None:
    """Draw the localized breadboard (tl-tr-br-bl quad), not the axis-aligned hull."""
    pose = as_pose(pose)
    pts = np.round(pose.quad).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)
    for x, y in pose.quad:
        cv2.circle(img, (int(round(x)), int(round(y))), 4, color, -1, cv2.LINE_AA)
    x0, y0 = int(round(pose.quad[0][0])), int(round(pose.quad[0][1]))
    put_label(img, x0, max(18, y0 - 8), "board", color, 0.5, 1)


def draw_dashed(img, box, color, thickness=3):
    x1, y1, x2, y2 = [int(v) for v in box]
    draw_dashed_poly(img, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)), color, thickness)


def draw_dashed_poly(img, pts, color, thickness=3, dash=14, gap=6):
    pts = np.asarray(pts, dtype=np.int32).reshape(-1, 2)
    n = len(pts)
    for i in range(n):
        x0, y0 = int(pts[i][0]), int(pts[i][1])
        x1, y1 = int(pts[(i + 1) % n][0]), int(pts[(i + 1) % n][1])
        length = max(1.0, float(np.hypot(x1 - x0, y1 - y0)))
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        pos = 0.0
        on = True
        while pos < length:
            span = dash if on else gap
            nxt = min(length, pos + span)
            if on:
                a = (int(x0 + dx * pos), int(y0 + dy * pos))
                b = (int(x0 + dx * nxt), int(y0 + dy * nxt))
                cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            pos = nxt
            on = not on


def _stroke(box) -> int:
    x1, y1, x2, y2 = box
    return max(5, min(x2 - x1, y2 - y1) // 7)


def draw_cross(img, box, color=(0, 0, 230)):
    """Red X as large as the detection box."""
    x1, y1, x2, y2 = box
    t = _stroke(box)
    cv2.line(img, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x2, y1), color, t, cv2.LINE_AA)


def draw_tick(img, box, color=(40, 210, 40)):
    """Green check as large as the detection box."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    t = _stroke(box)
    p1 = (x1 + int(0.12 * w), y1 + int(0.55 * h))
    p2 = (x1 + int(0.42 * w), y2 - int(0.10 * h))
    p3 = (x2 - int(0.08 * w), y1 + int(0.10 * h))
    cv2.line(img, p1, p2, color, t, cv2.LINE_AA)
    cv2.line(img, p2, p3, color, t, cv2.LINE_AA)


def _strip_color(v: str | None) -> tuple[tuple[int, int, int], str]:
    if v == "ok":
        return (28, 140, 40), "OK"
    if v == "wrong":
        return (0, 0, 210), "BAD"
    return (70, 70, 70), "--"


def pretty_class(uid: str) -> str:
    if uid in GOLD_TITLES:
        return GOLD_TITLES[uid]
    return vl_class(uid).replace("_", " ").upper()


def gold_crops(gold: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for _, uid, box in GOLD_STEPS:
        x1, y1, x2, y2 = box
        pad = 10
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(gold.shape[1], x2 + pad), min(gold.shape[0], y2 + pad)
        out[uid] = gold[y1:y2, x1:x2].copy()
    return out


def fit_photo(crop: np.ndarray | None, size: int) -> np.ndarray:
    canvas = np.full((size, size, 3), (28, 28, 28), dtype=np.uint8)
    if crop is None or crop.size == 0:
        return canvas
    h, w = crop.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
    x, y = (size - nw) // 2, (size - nh) // 2
    canvas[y : y + nh, x : x + nw] = resized
    return canvas


def _fit_scale(
    text: str,
    max_w: int,
    max_scale: float,
    min_scale: float,
    thick: int,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> tuple[float, int, int]:
    scale = max_scale
    tw = th = 0
    while scale >= min_scale - 1e-6:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        if tw <= max_w:
            return scale, tw, th
        scale -= 0.06
    (tw, th), _ = cv2.getTextSize(text, font, min_scale, thick)
    return min_scale, tw, th


_assist_logo_src: np.ndarray | None | bool = None
ALIMENT_GOLD_BGR = (10, 143, 217)  # mustard gold from the Aliment wordmark
BRAND_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _trim_logo_paper(im: np.ndarray) -> np.ndarray:
    """Crop to the wordmark; keep the cream/white paper opaque."""
    corners = np.concatenate(
        [im[0, :], im[-1, :], im[:, 0], im[:, -1]],
        axis=0,
    ).astype(np.float32)
    paper = np.median(corners, axis=0)
    diff = np.linalg.norm(im.astype(np.float32) - paper, axis=2)
    ink = diff > 28
    ys, xs = np.where(ink)
    if xs.size == 0:
        bgra = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = 255
        return bgra
    pad = max(12, int(0.08 * max(int(xs.max()) - int(xs.min()), int(ys.max()) - int(ys.min()))))
    x1, x2 = max(0, int(xs.min()) - pad), min(im.shape[1], int(xs.max()) + 1 + pad)
    y1, y2 = max(0, int(ys.min()) - pad), min(im.shape[0], int(ys.max()) + 1 + pad)
    crop = im[y1:y2, x1:x2]
    bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = 255
    return bgra


def _italic_brand(text: str, max_h: int, max_w: int) -> np.ndarray:
    """True-type italic-looking aliment.co in logo gold (BGRA)."""
    from PIL import Image, ImageDraw, ImageFont

    size = max(14, int(max_h * 0.92))
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    font = ImageFont.truetype(BRAND_FONT, size)
    bbox = probe.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    while (tw > max_w or th > max_h) and size > 12:
        size -= 2
        font = ImageFont.truetype(BRAND_FONT, size)
        bbox = probe.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    canvas = Image.new("RGBA", (tw + 28, th + 16), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text(
        (6 - bbox[0], 6 - bbox[1]),
        text,
        font=font,
        fill=(ALIMENT_GOLD_BGR[2], ALIMENT_GOLD_BGR[1], ALIMENT_GOLD_BGR[0], 255),
    )
    bgra = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGBA2BGRA)
    shear = 0.32
    h, w = bgra.shape[:2]
    M = np.float32([[1, shear, 0], [0, 1, 0]])
    warped = cv2.warpAffine(
        bgra,
        M,
        (int(w + abs(shear) * h) + 2, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    a = warped[:, :, 3]
    ys, xs = np.where(a > 12)
    if xs.size:
        warped = warped[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return warped


def fit_assist_logo(max_h: int, max_w: int) -> np.ndarray | None:
    """Scale the Aliment wordmark to fit the header band (cream paper kept)."""
    global _assist_logo_src
    if _assist_logo_src is None:
        im = cv2.imread(str(ASSIST_LOGO), cv2.IMREAD_COLOR)
        _assist_logo_src = _trim_logo_paper(im) if im is not None else False
    if _assist_logo_src is False or max_h < 4 or max_w < 4:
        return None
    h, w = _assist_logo_src.shape[:2]
    scale = min(max_h / max(h, 1), max_w / max(w, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(_assist_logo_src, (nw, nh), interpolation=cv2.INTER_AREA)


def _paste_bgra(dst: np.ndarray, overlay: np.ndarray, x: int, y: int) -> None:
    h, w = overlay.shape[:2]
    x2, y2 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x2 <= x or y2 <= y:
        return
    roi = dst[y:y2, x:x2]
    src = overlay[: y2 - y, : x2 - x]
    if src.shape[2] < 4:
        roi[:] = src[:, :, :3]
        return
    a = src[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = (a * src[:, :, :3].astype(np.float32) + (1.0 - a) * roi.astype(np.float32)).astype(np.uint8)


def ribbon(
    width: int,
    current: int,
    order_st: dict[int, str],
    pos_st: dict[int, str],
    ori_st: dict[int, str],
    photos: dict[str, np.ndarray],
    clock: str = "",
) -> np.ndarray:
    """Left Aliment logo, centered VERIPROC ASSEMBLY ASSIST."""
    chip_w, chip_h = 360, 300
    pad = 10
    prog_h = 34
    thick = 5
    title = "VERIPROC ASSEMBLY ASSIST"
    logo = fit_assist_logo(52, max(40, width // 4))
    logo_w = 0 if logo is None else logo.shape[1]
    logo_gap = 16
    left_occ = pad + logo_w + (logo_gap if logo is not None else 0)
    title_scale, title_w, title_h = _fit_scale(
        title, max(40, width - left_occ - pad), 1.85, 0.80, thick
    )
    head_h = 10 + max(title_h, 0 if logo is None else logo.shape[0]) + 8
    h = head_h + chip_h + pad + prog_h + 6
    bar = np.full((h, width, 3), (18, 18, 18), dtype=np.uint8)
    done = current > len(GOLD_STEPS)
    if done:
        hold_step = len(GOLD_STEPS)
        show_step = hold_step
    else:
        hold_step = current
        show_step = place_step(current, pos_st, ori_st)
    hold_uid = GOLD_STEPS[hold_step - 1][1]
    uid = GOLD_STEPS[show_step - 1][1]
    name = pretty_class(uid)
    hold_name = pretty_class(hold_uid)

    tx = (width - title_w) // 2
    tx = max(tx, left_occ)
    if logo is not None:
        ly = max(2, (head_h - 1 - logo.shape[0]) // 2)
        _paste_bgra(bar, logo, pad, ly)
    cv2.putText(
        bar,
        title,
        (tx, 8 + title_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_scale,
        (0, 255, 255),
        thick,
        cv2.LINE_AA,
    )
    cv2.line(bar, (0, head_h - 1), (width - 1, head_h - 1), (0, 255, 255), 1, cv2.LINE_AA)

    x0, y0 = pad, head_h + 4
    chat_x1 = x0 + chip_w + 12
    chat_x2 = width - pad
    inner_w = chip_w - 20

    cv2.rectangle(bar, (x0, y0), (x0 + chip_w, y0 + chip_h), (28, 28, 28), -1)
    cv2.rectangle(bar, (x0, y0), (x0 + chip_w, y0 + chip_h), (0, 165, 255), 4)

    step_label = f"STEP {show_step}"
    step_scale, step_w, step_h = _fit_scale(step_label, inner_w, 1.85, 0.80, thick)
    words = name.split()
    if len(words) >= 2:
        mid = (len(words) + 1) // 2
        name_lines = [" ".join(words[:mid]), " ".join(words[mid:])]
    else:
        name_lines = [name]
    id_scale = 0.69 * 2
    id_thick = 6
    name_scale = id_scale
    name_h = 0
    for line in name_lines:
        sc, _, th = _fit_scale(line, inner_w, id_scale, 0.40, id_thick)
        name_scale = min(name_scale, sc)
        name_h = max(name_h, th)
    line_ws: list[int] = []
    for line in name_lines:
        tw, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, name_scale, id_thick)[0]
        line_ws.append(tw)
    name_gap = int(name_h * 1.18)
    y_step = y0 + int(chip_h * 0.30) + step_h
    cv2.putText(
        bar,
        step_label,
        (x0 + (chip_w - step_w) // 2, y_step),
        cv2.FONT_HERSHEY_SIMPLEX,
        step_scale,
        (255, 255, 255),
        thick,
        cv2.LINE_AA,
    )
    y_name = y_step + name_gap
    for line, tw in zip(name_lines, line_ws):
        cv2.putText(
            bar,
            line,
            (x0 + (chip_w - tw) // 2, y_name),
            cv2.FONT_HERSHEY_SIMPLEX,
            name_scale,
            (255, 255, 255),
            id_thick,
            cv2.LINE_AA,
        )
        y_name += name_gap

    inset = 8
    photo_size = max(40, chip_h - inset * 2)
    photo_x = chat_x2 - inset - photo_size
    photo_y = y0 + inset
    cv2.rectangle(bar, (chat_x1, y0), (chat_x2, y0 + chip_h), (42, 36, 32), -1)
    cv2.rectangle(bar, (chat_x1, y0), (chat_x2, y0 + chip_h), (80, 180, 255), 3)
    hold_pst = pos_st.get(hold_step)
    prompt_uid = uid if (hold_pst == "ok" and show_step != hold_step) else None
    prompt_name = pretty_class(prompt_uid) if prompt_uid else ""
    photo_uid = prompt_uid if prompt_uid else hold_uid
    photo = fit_photo(photos.get(photo_uid), photo_size)
    bar[photo_y : photo_y + photo_size, photo_x : photo_x + photo_size] = photo
    arrow = "-->"
    arrow_scale, arrow_w, arrow_h = _fit_scale(arrow, 90, 1.40, 0.70, thick)
    arrow_x = photo_x - 16 - arrow_w
    chat_right = photo_x - 16
    chat_w = max(40, chat_right - chat_x1 - 18)
    now_chat_w = max(40, arrow_x - 12 - chat_x1 - 18)
    dialog_scale, _, line_h = _fit_scale("IC DIP8", chat_w, 1.55, 0.70, thick)
    gap = int(line_h * 1.18)
    def paint_blink_place(txt: str, class_name: str, y_line: int) -> None:
        now_scale, _, now_h = _fit_scale(txt, now_chat_w, dialog_scale, 0.50, thick)
        now_gap = int(now_h * 1.22)
        cv2.putText(
            bar,
            txt,
            (chat_x1 + 18, y_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            now_scale,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )
        name_sc, _, _ = _fit_scale(class_name, now_chat_w, now_scale, 0.50, thick)
        cv2.putText(
            bar,
            class_name,
            (chat_x1 + 18, y_line + now_gap),
            cv2.FONT_HERSHEY_SIMPLEX,
            name_sc,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )
        arrow_y = min(y0 + chip_h - 12, y_line + now_gap + arrow_h // 2)
        cv2.putText(
            bar,
            arrow,
            (arrow_x, arrow_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            arrow_scale,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )

    def chat_lines(text: str, scale: float = dialog_scale) -> list[str]:
        font = cv2.FONT_HERSHEY_SIMPLEX
        words = text.split()
        lines: list[str] = []
        cur = ""
        for word in words:
            trial = (cur + " " + word).strip()
            tw, _ = cv2.getTextSize(trial, font, scale, thick)[0]
            if tw <= chat_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines or [text]

    def paint_block(
        text: str,
        color: tuple[int, int, int],
        y: int,
        scale: float = dialog_scale,
        line_gap: int | None = None,
    ) -> int:
        step = gap if line_gap is None else line_gap
        for line in chat_lines(text, scale):
            if y > y0 + chip_h - 8:
                break
            cv2.putText(
                bar,
                line,
                (chat_x1 + 18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thick,
                cv2.LINE_AA,
            )
            y += step
        return y

    def draw_pos_rot_row(y: int) -> int:
        """Thin POSITION | ROTATION from dialog left to the photo."""
        row_h = 24
        x1 = chat_x1 + 8
        x2 = photo_x - 8
        if x2 - x1 < 80:
            return y
        gap_b = 4
        box_w = max(36, (x2 - x1 - gap_b) // 2)
        for i, (lab, val) in enumerate(
            (("POSITION", pos_st.get(hold_step)), ("ROTATION", ori_st.get(hold_step)))
        ):
            xa = x1 + i * (box_w + gap_b)
            xb = min(x2, xa + box_w)
            col, _ = _strip_color(val)
            cv2.rectangle(bar, (xa, y), (xb, y + row_h), col, -1)
            lab_scale, tw, th = _fit_scale(lab, max(16, xb - xa - 10), 0.55, 0.28, 2)
            cv2.putText(
                bar,
                lab,
                (xa + max(2, (xb - xa - tw) // 2), y + (row_h + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                lab_scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return y + row_h + 6

    y = y0 + 18 + line_h
    if done:
        y = paint_block("Assembly complete", OK_BGR, y)
    elif hold_pst == "ok":
        y = paint_block(f"{hold_name} placed successfully", OK_BGR, y)
        y = draw_pos_rot_row(y - int(gap * 0.55))
        if prompt_uid:
            now_h = _fit_scale(NEXT_PLACE, now_chat_w, dialog_scale, 0.50, thick)[2]
            now_gap = int(now_h * 1.22)
            y_now = y0 + chip_h - 16 - now_gap - int(now_gap * 0.35)
            y_now = max(y_now, y + int(now_gap * 0.25))
            paint_blink_place(NEXT_PLACE, prompt_name, y_now)
    elif hold_pst == "wrong":
        y = paint_block(f"{hold_name} is wrongly placed", BAD_BGR, y)
        draw_pos_rot_row(y - int(gap * 0.55))
    else:
        paint_blink_place(FIRST_PLACE, name, y)

    n_steps = len(GOLD_STEPS)
    gap_x = 3
    ry = y0 + chip_h + 6
    usable = width - pad * 2
    seg_w = max(8, (usable - gap_x * (n_steps - 1)) // n_steps)
    for i, (st, _, _) in enumerate(GOLD_STEPS):
        sx = pad + i * (seg_w + gap_x)
        pos, ori = pos_st.get(st), ori_st.get(st)
        if pos == "ok" and ori == "ok":
            col = OK_BGR
        elif pos == "wrong" or ori == "wrong":
            col = BAD_BGR
        else:
            col = (48, 48, 48)
        cv2.rectangle(bar, (sx, ry), (sx + seg_w, ry + prog_h), col, -1)
        if (not done and st == show_step) or (done and st == n_steps):
            cv2.rectangle(bar, (sx, ry), (sx + seg_w, ry + prog_h), (0, 165, 255), 1)
        num = str(st)
        n_thick = 3
        n_scale, n_w, n_h = _fit_scale(num, max(10, seg_w - 8), 0.78, 0.45, n_thick)
        cv2.putText(
            bar,
            num,
            (sx + (seg_w - n_w) // 2, ry + (prog_h + n_h) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            n_scale,
            (255, 255, 255),
            n_thick,
            cv2.LINE_AA,
        )
    return bar


def step_verdict(
    step: int,
    order_st: dict[int, str],
    pos_st: dict[int, str],
    ori_st: dict[int, str],
) -> str:
    if step not in pos_st and step not in ori_st:
        return "pending"
    if pos_st.get(step) == "ok" and ori_st.get(step) == "ok":
        return "ok"
    return "wrong"


def _axis_col(v: str | None) -> tuple[int, int, int]:
    return _strip_color(v)[0]


def compose_summary(
    stem: str,
    order_st: dict[int, str],
    pos_st: dict[int, str],
    ori_st: dict[int, str],
    photos: dict[str, np.ndarray],
    model_id: str = DEFAULT_MODEL,
) -> np.ndarray:
    """End-of-run report: per-step POSITION / ROTATION and overall status."""
    width = 1448
    pad = 16
    n = len(GOLD_STEPS)
    row_h = 92
    head_reserve = 70
    banner_h = 78
    foot_h = 44
    h = head_reserve + banner_h + 12 + n * (row_h + 6) + foot_h + 20
    img = np.full((h, width, 3), (18, 18, 18), dtype=np.uint8)

    title = "VERIPROC ASSEMBLY ASSIST"
    thick = 5
    logo = fit_assist_logo(48, max(40, width // 4))
    logo_w = 0 if logo is None else logo.shape[1]
    left_occ = pad + logo_w + 16
    t_scale, t_w, t_h = _fit_scale(title, max(40, width - left_occ - pad), 1.70, 0.70, thick)
    head_h = 10 + max(t_h, 0 if logo is None else logo.shape[0]) + 8
    if logo is not None:
        ly = max(2, (head_h - 1 - logo.shape[0]) // 2)
        _paste_bgra(img, logo, pad, ly)
    tx = max(left_occ, (width - t_w) // 2)
    cv2.putText(img, title, (tx, 8 + t_h), cv2.FONT_HERSHEY_SIMPLEX, t_scale, (0, 255, 255), thick, cv2.LINE_AA)
    cv2.line(img, (0, head_h - 1), (width - 1, head_h - 1), (0, 255, 255), 1, cv2.LINE_AA)

    verdicts = [step_verdict(st, order_st, pos_st, ori_st) for st, _, _ in GOLD_STEPS]
    n_ok = sum(v == "ok" for v in verdicts)
    n_bad = sum(v == "wrong" for v in verdicts)
    n_pend = sum(v == "pending" for v in verdicts)
    if n_ok == n and n_pend == 0:
        overall, ocol, olab = "ok", OK_BGR, "ALL 8 STEPS OK"
    elif n_bad:
        overall, ocol, olab = "wrong", BAD_BGR, "ISSUES FOUND"
    else:
        overall, ocol, olab = "pending", (40, 140, 220), "INCOMPLETE"

    by = head_h + 10
    cv2.rectangle(img, (pad, by), (width - pad, by + banner_h), (28, 28, 28), -1)
    cv2.rectangle(img, (pad, by), (width - pad, by + banner_h), ocol, 3)
    sub = f"ASSEMBLY REPORT   {stem}"
    s_sc, s_w, s_h = _fit_scale(sub, 520, 0.78, 0.42, 2)
    cv2.putText(img, sub, (pad + 18, by + 28), cv2.FONT_HERSHEY_SIMPLEX, s_sc, (220, 220, 220), 2, cv2.LINE_AA)
    lab_sc, lab_w, lab_h = _fit_scale(olab, 420, 1.05, 0.50, 3)
    cv2.putText(
        img,
        olab,
        (width - pad - 18 - lab_w, by + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        lab_sc,
        ocol,
        3,
        cv2.LINE_AA,
    )
    counts = f"{n_ok} of {n} fully OK    {n_bad} with errors    {n_pend} not seen"
    cv2.putText(img, counts, (pad + 18, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 200, 200), 2, cv2.LINE_AA)

    y = by + banner_h + 12
    thumb = 76
    for st, uid, _ in GOLD_STEPS:
        ya, yb = y, y + row_h
        cv2.rectangle(img, (pad, ya), (width - pad, yb), (28, 28, 28), -1)
        verd = step_verdict(st, order_st, pos_st, ori_st)
        edge = OK_BGR if verd == "ok" else BAD_BGR if verd == "wrong" else (70, 70, 70)
        cv2.rectangle(img, (pad, ya), (width - pad, yb), edge, 1)
        photo = fit_photo(photos.get(uid), thumb)
        px, py = pad + 8, ya + (row_h - thumb) // 2
        img[py : py + thumb, px : px + thumb] = photo
        step_lab = f"STEP {st}"
        cv2.putText(
            img,
            step_lab,
            (px + thumb + 14, ya + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        words = pretty_class(uid).split()
        if len(words) >= 2:
            mid = (len(words) + 1) // 2
            n1, n2 = " ".join(words[:mid]), " ".join(words[mid:])
        else:
            n1, n2 = pretty_class(uid), ""
        cv2.putText(img, n1, (px + thumb + 14, ya + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 2, cv2.LINE_AA)
        if n2:
            cv2.putText(img, n2, (px + thumb + 14, ya + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 2, cv2.LINE_AA)

        pill_w, pill_h, gap_p = 200, 28, 10
        pills_x = width - pad - 18 - 2 * pill_w - gap_p - 110
        axes = (
            ("POSITION", pos_st.get(st)),
            ("ROTATION", ori_st.get(st)),
        )
        for i, (lab, val) in enumerate(axes):
            xa = pills_x + i * (pill_w + gap_p)
            col = _axis_col(val)
            cv2.rectangle(img, (xa, ya + (row_h - pill_h) // 2), (xa + pill_w, ya + (row_h + pill_h) // 2), col, -1)
            psc, pw, ph = _fit_scale(lab, pill_w - 12, 0.52, 0.28, 2)
            cv2.putText(
                img,
                lab,
                (xa + (pill_w - pw) // 2, ya + (row_h + ph) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                psc,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        tag = "OK" if verd == "ok" else "FAIL" if verd == "wrong" else "--"
        tcol = OK_BGR if verd == "ok" else BAD_BGR if verd == "wrong" else (140, 140, 140)
        cv2.putText(
            img,
            tag,
            (width - pad - 96, ya + (row_h + 16) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            tcol,
            2,
            cv2.LINE_AA,
        )
        y = yb + 6

    fy = h - foot_h
    cv2.rectangle(img, (0, fy), (width, h), (14, 14, 14), -1)
    cv2.putText(
        img,
        f"detect: {model_id}    gold: {GOLD_NAME}    class names only",
        (pad, fy + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def compose(
    gold_vis: np.ndarray,
    live: np.ndarray,
    status: str,
    model_id: str,
    live_stem: str = "LIVE",
) -> np.ndarray:
    h = max(gold_vis.shape[0], live.shape[0])

    def pad(im):
        if im.shape[0] == h:
            return im
        return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(18, 18, 18))

    gold_p, live_p = pad(gold_vis), pad(live)
    gutter = np.full((h, 8, 3), (18, 18, 18), dtype=np.uint8)
    row = np.hstack([gold_p, gutter, live_p])
    cap = np.full((44, row.shape[1], 3), (18, 18, 18), dtype=np.uint8)
    cv2.putText(cap, f"GOLD  {GOLD_NAME}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (180, 255, 180), 2, cv2.LINE_AA)
    cv2.putText(
        cap,
        f"LIVE  {live_stem}  (hands kept)",
        (gold_p.shape[1] + 24, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (200, 200, 255),
        2,
        cv2.LINE_AA,
    )
    stat = np.full((48, row.shape[1], 3), (28, 28, 28), dtype=np.uint8)
    cv2.putText(stat, status[:120], (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    foot = np.full((40, row.shape[1], 3), (18, 18, 18), dtype=np.uint8)
    cv2.putText(foot, f"detect: {model_id}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 220, 255), 2, cv2.LINE_AA)
    return np.vstack([cap, row, stat, foot])


def place_step(current: int, pos_st: dict[int, str], ori_st: dict[int, str] | None = None) -> int:
    """Gold STEP the builder should place now. Advance only when POSITION is OK."""
    if current > len(GOLD_STEPS):
        return len(GOLD_STEPS)
    if pos_st.get(current) == "ok" and current < len(GOLD_STEPS):
        return current + 1
    return current


def gold_uids_for_steps(steps: set[int]) -> set[str]:
    return {GOLD_STEPS[s - 1][1] for s in steps if 1 <= s <= len(GOLD_STEPS)}


def fresh_hits(hits: list[Hit], frozen: set[int]) -> list[Hit]:
    """VL hits for gold ids that have not been scored yet."""
    done = gold_uids_for_steps(frozen)
    return [h for h in hits if h.uid in GOLD_UIDS and h.uid not in done]


def expand_box(box, frame_shape, pad: float = 0.18) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px = max(8, int(round(bw * pad)))
    py = max(8, int(round(bh * pad)))
    H, W = int(frame_shape[0]), int(frame_shape[1])
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(W - 1, x2 + px),
        min(H - 1, y2 + py),
    )


def occupy_placed_boxes(
    frozen: set[int],
    placed_live: dict[str, tuple[int, int, int, int]],
    gold_uv,
    gold_bb,
    live_bb,
    frame_shape,
) -> list[tuple[int, int, int, int]]:
    """Pixel regions of already-placed gold parts (live box and/or warped gold uv)."""
    gold_pose, live_pose = as_pose(gold_bb), as_pose(live_bb)
    boxes: list[tuple[int, int, int, int]] = []
    for uid in gold_uids_for_steps(frozen):
        if uid in placed_live:
            boxes.append(expand_box(placed_live[uid], frame_shape, 0.22))
        try:
            uv = gold_uv_for(uid, gold_uv, gold_pose)
            x1, y1, x2, y2 = uv_box_to_aabb(uv, live_pose)
            boxes.append(expand_box((x1, y1, x2, y2), frame_shape, 0.15))
        except KeyError:
            continue
    return boxes


def mask_placed_regions(frame: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Paint already-placed parts cream so Qwen cannot re-detect them (e.g. DIP on UART)."""
    out = frame.copy()
    fill = (210, 210, 200)
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        out[y1:y2, x1:x2] = fill
    return out


def hits_not_on_placed(hits: list[Hit], occupied: list[tuple[int, int, int, int]]) -> list[Hit]:
    """Drop a new-class box that sits on an already-placed part."""
    if not occupied:
        return hits
    kept: list[Hit] = []
    for h in hits:
        area = box_area(h.box)
        if area <= 0:
            continue
        on_old = False
        for ob in occupied:
            if iou(h.box, ob) >= 0.12 or inter_area(h.box, ob) / area >= 0.30:
                on_old = True
                break
        if not on_old:
            kept.append(h)
    return kept


def note_appear_order(hits: list[Hit], appear_order: dict[str, int]) -> None:
    """First-seen rank among not-yet-placed gold ids, in gold STEP order (not VL list order)."""
    uids = sorted(
        {h.uid for h in hits if h.uid in GOLD_UIDS},
        key=lambda uid: GOLD_STEP_BY_UID[uid],
    )
    for uid in uids:
        if uid not in appear_order:
            appear_order[uid] = len(appear_order) + 1


def scored_ok(uid: str, order_st: dict[int, str], pos_st: dict[int, str], ori_st: dict[int, str]) -> bool:
    """True only when the frozen ORDER, POSITION, and ORIENTATION are all OK."""
    step = GOLD_STEP_BY_UID.get(uid)
    if step is None:
        return False
    return order_st.get(step) == "ok" and pos_st.get(step) == "ok" and ori_st.get(step) == "ok"


def overlay_live(
    frame,
    gold_bb,
    live_bb,
    hits,
    current,
    verdict,
    order_st,
    pos_st,
    ori_st,
    gold_uv=None,
):
    out = frame.copy()
    gold_pose, live_pose = as_pose(gold_bb), as_pose(live_bb)
    draw_board_quad(out, live_pose)
    judged = None
    status = "board empty — waiting for first part"
    if current <= len(GOLD_STEPS):
        step = place_step(current, pos_st, ori_st)
        uid = GOLD_STEPS[step - 1][1]
        uv = gold_uv_for(uid, gold_uv, gold_pose)
        expected_quad = uv_box_to_quad(uv, live_pose)
        match = next((h for h in hits if h.uid == uid), None)
        if match is not None:
            all_ok = scored_ok(uid, order_st, pos_st, ori_st)
            pos = pos_st.get(step) == "ok"
            judged = (step, "ok" if pos else "wrong")
            draw_dashed_poly(out, expected_quad, OK_BGR if all_ok else BAD_BGR, 3)
            if pos:
                status = f"{pretty_class(uid)} placed successfully"
            else:
                status = f"{pretty_class(uid)} is wrongly placed"
        elif judged_st := verdict.get(step):
            draw_dashed_poly(out, expected_quad, OK_BGR if judged_st == "ok" else BAD_BGR, 3)
            if judged_st == "ok":
                status = f"{pretty_class(uid)} placed successfully"
            else:
                status = f"{pretty_class(uid)} is wrongly placed"
        else:
            draw_dashed_poly(out, expected_quad, BAD_BGR, 3)
            status = f"{FIRST_PLACE}  {pretty_class(uid)}"
    else:
        status = "all 8 gold steps judged"

    labeled: list[tuple[Hit, tuple[int, int, int]]] = []
    for h in hits:
        all_ok = scored_ok(h.uid, order_st, pos_st, ori_st)
        col = OK_BGR if all_ok else BAD_BGR
        x1, y1, x2, y2 = h.box
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
        if all_ok:
            draw_tick(out, h.box, col)
        else:
            draw_cross(out, h.box, col)
        labeled.append((h, col))
    last_bottom = -10_000
    for h, col in sorted(labeled, key=lambda item: (item[0].box[1] + item[0].box[3]) / 2):
        label = pretty_class(h.uid)
        (_, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, LIVE_LABEL_SCALE, LIVE_LABEL_THICK)
        cy = (h.box[1] + h.box[3]) // 2
        desired = cy + th // 2
        if desired - th < last_bottom + 6:
            desired = last_bottom + 6 + th
        last_bottom = draw_row_label(out, h.box, label, col, baseline=desired)

    return out, status, judged


def advance(
    current: int,
    verdict: dict[int, str],
    hits: list[Hit],
    gold_bb,
    live_bb,
    iou_thr,
    frozen: set[int],
    order_st: dict[int, str],
    pos_st: dict[int, str],
    ori_st: dict[int, str],
    appear_order: dict[str, int],
    frame,
    gold_uv=None,
    center_tol=CENTER_TOL,
):
    notes = []
    present = {h.uid: h for h in hits}
    gold_pose, live_pose = as_pose(gold_bb), as_pose(live_bb)
    while current <= len(GOLD_STEPS):
        step, uid, gbox = GOLD_STEPS[current - 1]
        match = present.get(uid)
        if step in frozen:
            if current >= len(GOLD_STEPS):
                break
            next_uid = GOLD_STEPS[current][1]
            if next_uid not in present:
                break
            current += 1
            continue
        if match is None:
            break
        uv = gold_uv_for(uid, gold_uv, gold_pose)
        expected = uv_box_to_aabb(uv, live_pose)
        if uid in appear_order:
            order_st[step] = "ok" if appear_order[uid] == step else "wrong"
        pos_ok = placed_ok(match.box, expected, iou_thr=iou_thr, center_tol=center_tol)
        ori_ok = orient_ok(frame, uid, match.box)
        pos_st[step] = "ok" if pos_ok else "wrong"
        ori_st[step] = "ok" if ori_ok else "wrong"
        verdict[step] = pos_st[step]
        if pos_ok:
            frozen.add(step)
            notes.append(f"STEP {step} ok")
        else:
            notes.append(f"STEP {step} hold pos={pos_st[step]} ori={ori_st[step]}")
        # Stay on this STEP until POSITION is OK (ROTATION is scored, not a gate).
        break
    return current, notes


QR_WAIT_BGR = (0, 200, 255)      # yellow: waiting for a scan
QR_OK_BGR = OK_BGR
QR_BAD_BGR = BAD_BGR
QR_OK_HOLD_S = 2.0               # the green "scanned" popup stays this long, then placement
QR_BAD_HOLD_S = 3.0              # a wrong scan stays on screen this long after the label leaves


class QrGate:
    """Scan-before-place for gold steps whose "qr" has a code. No Qwen: decoding is local.

    The codes are taught on the VMS QR setup screen before START ASSEMBLY (vms/apps/
    veriproc/label_scan.py). Here the label must give the step's code. Another step's code,
    or an unknown one, is "Wrong part, scan again", and the step stays locked. A step marked
    "qr": true with no code yet is not gated (there is nothing to compare with); that is
    said once at start.

    view(now) is the popup to draw (or None); `status` is the line under the panel.
    """

    def __init__(self, reader, request: Path | None = None, result: Path | None = None):
        self.reader = reader
        # On the VMS the label is scanned in its own popup (grey, fast, its own camera set-up):
        # the step goes to `request`, the scanned label comes back in `result`. None = read
        # the label from the coach's frames, as on the breadboard.
        self.request, self.result = request, result
        self._asked: int | None = None        # the step written to `request`
        self.passed: dict[int, str] = {}      # step -> code scanned this cycle
        self.scans: list[dict] = []           # what was scanned this cycle, for the report
        self.status = ""
        self._popup: dict | None = None
        self._flash: tuple[dict, float] | None = None   # (popup, until)
        self._bad: tuple[dict, float] | None = None

    # ------------------------------------------------------------ state
    def needs(self, step: int) -> bool:
        if not 1 <= step <= len(GOLD_STEPS):
            return False
        return bool(GOLD_QR.get(GOLD_STEPS[step - 1][1])) and step not in self.passed

    @property
    def handoff(self) -> bool:
        return self.request is not None and self.result is not None

    def reset(self) -> None:
        self.passed.clear()
        self.scans = []
        self.status = ""
        self._popup = self._flash = self._bad = None
        self.clear_handoff()

    def clear_handoff(self) -> None:
        """No step asked any more: the request and any old answer go."""
        self._asked = None
        for path in (self.request, self.result):
            if path is not None:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print(f"QR handoff: cannot remove {path}: {exc}", flush=True)

    def check_handoff(self, step: int, now: float) -> bool:
        """The VMS scans the label of `step` in its popup. True once it has sent the right one."""
        uid = GOLD_STEPS[step - 1][1]
        name = pretty_class(uid)
        if self._asked != step:
            others = {k: GOLD_STEP_BY_UID.get(u) for u, k in GOLD_QR.items() if u != uid and k}
            _write_json_atomic(self.request, {
                "step": step, "uid": uid, "name": name, "key": GOLD_QR[uid], "others": others,
                "asked": datetime.now().isoformat(timespec="seconds")})
            self._asked = step
            print(f"QR WAIT  STEP {step} {uid}: scan on the VMS screen", flush=True)
        try:
            answer = json.loads(self.result.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            answer = None
        if answer and answer.get("step") == step and answer.get("ok") \
                and same_part(str(answer.get("key", "")), GOLD_QR[uid]):
            key, text = str(answer["key"]).strip().upper(), str(answer.get("text", ""))
            self.clear_handoff()
            return self._pass(step, uid, key, text, now)
        self._popup = {"title": f"SCAN QR  -  STEP {step}: {name}",
                       "lines": ["Scan the label on the VMS screen", "Frames paused - not sending to server"],
                       "color": QR_WAIT_BGR}
        self.status = f"STEP {step}: scan the QR on the screen"
        return False

    def view(self, now: float) -> dict | None:
        if self._flash is not None:
            if now < self._flash[1]:
                return self._flash[0]
            self._flash = None
        return self._popup

    # ------------------------------------------------------------ one frame
    def check(self, step: int, frame: np.ndarray, now: float) -> bool:
        """Look for the label of `step` in `frame`. True once the step is unlocked."""
        uid = GOLD_STEPS[step - 1][1]
        name = pretty_class(uid)
        keys = []
        for text in self.reader.read(frame):
            key = label_key(text)
            if key and key not in [k for k, _ in keys]:
                keys.append((key, text))
        ask = "Scan the QR of the part for this step"
        waiting = {
            "title": f"SCAN QR  -  STEP {step}: {name}",
            "lines": [ask, "Frames paused - not sending to server"],
            "color": QR_WAIT_BGR,
        }
        if not keys:
            if self._bad is not None and now < self._bad[1]:
                self._popup = self._bad[0]
            else:
                self._bad = None
                self._popup = waiting
            self.status = f"STEP {step}: {ask.lower()}"
            return False
        if len(keys) > 1:
            self._popup = {**waiting, "lines": [f"{len(keys)} codes in view - show one label only",
                                                waiting["lines"][1]]}
            self.status = f"STEP {step}: show one label only"
            return False
        key, text = keys[0]
        if same_part(key, GOLD_QR[uid]):
            return self._pass(step, uid, key, text, now)
        other = self._step_with(key, uid)
        why = f"That is the STEP {other} part" if other else "Not the part for this step"
        return self._wrong(step, key, why, now)

    # ------------------------------------------------------------ pieces
    def _step_with(self, key: str, uid: str) -> int | None:
        for other_uid, other_key in GOLD_QR.items():
            if other_uid != uid and same_part(key, other_key):
                return GOLD_STEP_BY_UID.get(other_uid)
        return None

    def _pass(self, step, uid, key, text, now) -> bool:
        self.passed[step] = key
        self.scans.append({"step": step, "uid": uid, "key": key, "text": text,
                           "at": datetime.now().isoformat(timespec="seconds")})
        self._flash = ({"title": f"OK  STEP {step}: {key}", "lines": ["Right part - now place it"],
                        "color": QR_OK_BGR}, now + QR_OK_HOLD_S)
        self._popup = self._bad = None
        self.status = f"STEP {step}: label {key} OK - place {pretty_class(uid)}"
        print(f"QR OK  STEP {step} {uid} key={key}", flush=True)
        return True

    def _wrong(self, step, key, why, now) -> bool:
        popup = {"title": f"WRONG PART  -  STEP {step}",
                 "lines": [f"Read {key}", f"{why} - scan again"], "color": QR_BAD_BGR}
        self._bad = (popup, now + QR_BAD_HOLD_S)
        self._popup = popup
        self.status = f"STEP {step}: wrong part ({key}) - scan again"
        return False


def draw_qr_popup(img: np.ndarray, popup: dict | None) -> np.ndarray:
    """A box over the middle of the coach screen: title in the popup colour, lines in white."""
    if not popup:
        return img
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, w / 1100.0)
    thick = max(1, int(round(scale * 2)))
    title, lines, color = popup["title"], list(popup.get("lines") or []), popup["color"]
    rows = [(title, scale * 1.15, thick + 1, color)] + [(t, scale, thick, (235, 235, 235)) for t in lines]
    sizes = [cv2.getTextSize(t, font, sc, th)[0] for t, sc, th, _ in rows]
    gap = int(18 * scale)
    pad = int(26 * scale)
    bw = min(w - 20, max(tw for tw, _ in sizes) + 2 * pad)
    bh = sum(th for _, th in sizes) + gap * (len(rows) - 1) + 2 * pad
    x0, y0 = (w - bw) // 2, max(10, int(h * 0.45) - bh // 2)
    shade = img.copy()
    cv2.rectangle(shade, (x0, y0), (x0 + bw, y0 + bh), (24, 24, 24), -1)
    cv2.addWeighted(shade, 0.85, img, 0.15, 0, dst=img)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), color, max(2, thick + 1), cv2.LINE_AA)
    y = y0 + pad
    for (text, sc, th, col), (tw, tht) in zip(rows, sizes):
        y += tht
        cv2.putText(img, text, (x0 + (bw - tw) // 2, y), font, sc, col, th, cv2.LINE_AA)
        y += gap
    return img


def write_jpeg_atomic(path: Path, img: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix.lower() in {".jpg", ".jpeg"} else ".jpg"
    tmp = path.with_name(f"{path.stem}.tmp.{threading.get_ident()}{suffix}")
    if not cv2.imwrite(str(tmp), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]):
        raise RuntimeError(f"Could not write {tmp}")
    tmp.replace(path)


def jpeg_file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def read_new_jpeg(path: Path, last_sig: tuple[int, int] | None):
    """If `path` changed, return (new_sig, bgr). Else (last_sig, None)."""
    sig = jpeg_file_sig(path)
    if sig is None or sig == last_sig:
        return last_sig, None
    frame = cv2.imread(str(path))
    if frame is None:
        return last_sig, None
    return sig, frame


def consume_reset_request(path: Path | None) -> bool:
    """True once if `path` exists; then delete it. Models are not loaded here."""
    if path is None:
        return False
    try:
        if not path.is_file():
            return False
        path.unlink()
        return True
    except OSError:
        return False


def write_reset_cycle(path: Path | None = None) -> Path:
    dest = path or RESET_CYCLE
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("reset\n", encoding="utf-8")
    return dest


RESET_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>VERIPROC reset cycle</title>
<style>
  body { margin:0; background:#111; color:#eee; font-family:DejaVu Sans,sans-serif; text-align:center; }
  h1 { color:#ffd20a; margin:24px 0 8px; }
  p { color:#aaa; }
  button {
    font-size:42px; font-weight:700; padding:28px 56px; margin:24px;
    background:#ffd20a; color:#111; border:0; border-radius:12px; cursor:pointer;
  }
  button:active { transform:scale(0.98); }
  .ok { color:#3ad14a; font-size:20px; }
  img { max-width:92vw; margin:16px auto 40px; display:block; background:#222; }
</style>
</head>
<body>
  <h1>VERIPROC ASSEMBLY ASSIST</h1>
  <p>Restart the 8-step cycle. Qwen and YOLO stay loaded.</p>
  <form method="POST" action="/reset">
    <button type="submit">RESET CYCLE</button>
  </form>
  {ok}
  <img src="/overlay" alt="live overlay"/>
</body>
</html>
"""


def reset_page_html(ok: bool = False) -> bytes:
    note = '<p class="ok">Cycle reset. STEP 1 is next.</p>' if ok else ""
    return RESET_PAGE_HTML.replace("{ok}", note).encode("utf-8")


def start_reset_key_listener(reset_event: threading.Event) -> bool:
    """While this terminal is focused, press **r** to reset the cycle (no model reload)."""
    if not sys.stdin.isatty():
        print("stdin is not a TTY — press r here will not work", flush=True)
        return False
    try:
        import termios
        import tty
    except ImportError:
        return False
    fd = sys.stdin.fileno()
    try:
        old = termios.tcgetattr(fd)
    except termios.error:
        return False

    def restore() -> None:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except termios.error:
            pass

    atexit.register(restore)

    def run() -> None:
        try:
            tty.setcbreak(fd)
            while True:
                ch = sys.stdin.read(1)
                if ch in ("r", "R"):
                    reset_event.set()
                    print("\nRESET key r — cycle restarts, models kept", flush=True)
        except Exception:
            pass
        finally:
            restore()

    threading.Thread(target=run, daemon=True, name="reset-key").start()
    print("Press r in this terminal to RESET CYCLE (no Enter, models stay loaded)", flush=True)
    return True


def start_reset_button_server(
    host: str,
    port: int,
    reset_event: threading.Event,
    reset_file: Path,
) -> None:
    if int(port) <= 0:
        print("RESET web button off (--reset-port 0); press r in this terminal", flush=True)
        return
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def _page(self, ok: bool) -> None:
            body = reset_page_html(ok)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            if path in ("/", "/reset"):
                self._page(ok="ok" in qs)
                return
            if path in ("/overlay", "/output.jpeg"):
                if not OUTPUT_JPEG.is_file():
                    self.send_error(404, "output.jpeg not ready")
                    return
                body = OUTPUT_JPEG.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/reset":
                self.send_error(404)
                return
            write_reset_cycle(reset_file)
            reset_event.set()
            self.send_response(303)
            self.send_header("Location", "/?ok=1")
            self.end_headers()

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True

    try:
        httpd = _Server((host, int(port)), Handler)
    except OSError as exc:
        print(
            f"RESET web button skipped ({exc}). Press r in this terminal. "
            f"Or --reset-port 8091",
            flush=True,
        )
        return
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"RESET button  http://{host}:{port}/   (models stay loaded)", flush=True)


def poll_live_jpeg(
    path: Path,
    fps: float,
    reset_path: Path | None = None,
    reset_event: threading.Event | None = None,
    pending: dict | None = None,
    wake_path: Path | None = None,
):
    """Yield (t, frame) when latest.jpeg changes, at most `fps` times per second.

    Always reads the file that is on disk *now*, so frames written while Qwen
    is busy are skipped in favor of the newest still. A reset request yields
    the current still even if it did not change. So does `wake_path` appearing or
    changing (the VMS QR result: the camera is paused for the scan, no still comes).
    """
    last_sig = None
    last_wake = None
    last_frame = None
    t0 = time.monotonic()
    wait = 1.0 / max(float(fps), 0.1)
    next_due = t0
    box = pending if pending is not None else {}
    while True:
        now = time.monotonic()
        why = ""
        if reset_event is not None and reset_event.is_set():
            reset_event.clear()
            why = "button"
        if consume_reset_request(reset_path):
            why = why or "reset file"
        if wake_path is not None:
            try:
                st = wake_path.stat()
                wake = (st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                wake = None
            if wake is not None and wake != last_wake:
                last_wake = wake
                frame = last_frame
                if frame is None and path.is_file():
                    frame = cv2.imread(str(path))
                if frame is not None:
                    last_frame = frame
                    yield time.monotonic() - t0, frame
                    continue
        if why:
            box["reset"] = why
            frame = None
            if path.is_file():
                frame = cv2.imread(str(path))
            if frame is None:
                frame = last_frame
            if frame is not None:
                last_frame = frame
                yield time.monotonic() - t0, frame
            time.sleep(0.02)
            continue
        if now < next_due:
            time.sleep(min(0.05, next_due - now))
            continue
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            time.sleep(0.05)
            continue
        if sig == last_sig:
            time.sleep(0.05)
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            time.sleep(0.05)
            continue
        last_sig = sig
        last_frame = frame
        next_due = time.monotonic() + wait
        yield time.monotonic() - t0, frame


def sample_frames(video: Path, fps: float):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = 1.0 / fps
    next_t = 0.0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / src_fps
        if t + 1e-6 >= next_t:
            yield t, frame
            next_t += interval
        idx += 1
    cap.release()


def parse_times(raw: str | None) -> list[float] | None:
    if not raw:
        return None
    out = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not out:
        raise SystemExit("--times is empty")
    return out


def sample_at_times(video: Path, times: list[float]):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wanted = sorted(times)
    i = 0
    idx = 0
    last = None
    last_t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / src_fps
        last, last_t = frame, t
        while i < len(wanted) and t + (0.5 / src_fps) >= wanted[i]:
            yield t, frame
            i += 1
        if i >= len(wanted):
            break
        idx += 1
    while i < len(wanted) and last is not None:
        yield last_t, last
        i += 1
    cap.release()


def main() -> int:
    args = parse_args()
    live_mode, video_path, source_name = resolve_frame_source(args.live, args.source, args.video)
    args.live = live_mode
    args.video = video_path
    try:
        use_gold(args.gold)
    except ValueError as exc:
        print(f"Gold unusable: {exc}", file=sys.stderr)
        return 1
    print(f"Gold {GOLD_NAME}: {len(GOLD_STEPS)} steps from {args.gold}", flush=True)
    gold = cv2.imread(str(GOLD_FRAME))
    gold_vis = cv2.imread(str(GOLD_ANNOT))
    if gold is None or gold_vis is None:
        missing = [str(p) for p, im in ((GOLD_FRAME, gold), (GOLD_ANNOT, gold_vis)) if im is None]
        print(f"Gold frames missing: {', '.join(missing)}", file=sys.stderr)
        return 1
    photos = gold_crops(gold)
    qwen_client = make_qwen_client(
        url=args.qwen_url,
        model_id=args.model,
        api_url=args.qwen_api,
        api_style=args.qwen_api_style,
        api_path=args.qwen_api_path,
    )
    args.model = getattr(qwen_client, "model_id", args.model)  # the model the API really serves
    detector = Qwen3VLDetector(qwen_client, args.model)
    gold_pose = board_pose(gold)
    _, gold_board_resp, gold_board_meta = detector.detect(gold, labels=[], want_uids=set())
    if gold_board_meta.get("board_pose") is not None:
        gold_pose = gold_board_meta["board_pose"]
        print(f"Gold board from Qwen aabb={gold_pose.aabb}", flush=True)
    else:
        print(f"Gold board from CV aabb={gold_pose.aabb} (Qwen missed breadboard)", flush=True)
    gold_vis = gold_vis.copy()
    draw_board_quad(gold_vis, gold_pose)
    gold_norm = export_gold_board_norm(gold, pose=gold_pose)
    gold_uv = {s["uid"]: tuple(s["uv"]) for s in gold_norm["steps"]}
    print(
        f"Gold board uv → {GOLD_NORM}  "
        f"aabb={gold_pose.aabb}  {GOLD_STEPS[0][1]}_uv={gold_uv.get(GOLD_STEPS[0][1])}",
        flush=True,
    )
    hand_client = None
    motion = MotionGate() if args.hand_backend == "motion" else None
    hand_thr = args.hand_conf
    if args.hand_backend == "yolo":
        if hand_thr is None:
            hand_thr = HAND_YOLO_CONF
        hand_client = make_yolo_client(url=args.yolo_url, conf=hand_thr)
    elif hand_thr is None:
        hand_thr = HAND_THR
    print(
        f"Hand gate: {args.hand_backend}  crop={'on' if args.crop else 'off'}  "
        f"iou={args.iou:g}  center-tol={args.center_tol:g}",
        flush=True,
    )

    qr_gate = None
    untaught = sorted(GOLD_STEP_BY_UID[u] for u, k in GOLD_QR.items() if not k)
    if untaught:
        print(f"QR steps {untaught} have no code yet (scan them in QR setup) - not checked", flush=True)
    if any(GOLD_QR.values()):
        qr_gate = QrGate(LabelReader(), args.qr_request, args.qr_result)
        qr_gate.clear_handoff()               # nothing asked yet: an old request / answer goes
        print(
            f"QR steps {sorted(GOLD_STEP_BY_UID[u] for u, k in GOLD_QR.items() if k)}  "
            f"reader={qr_gate.reader.backend}",
            flush=True,
        )

    stamp = run_stamp()
    reports = ROOT / "data/processed/reports"
    dump_dir = args.dump_dir
    if dump_dir is None:
        dump_dir = unused_live_dump_dir(reports, stamp) if live_mode else reports / f"{args.video.stem}_coach_{stamp}"
    dump_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = dump_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    n_dump = 0
    dump_t0 = time.monotonic()
    write_mp4 = (not live_mode) and (not args.one_per_step) and (args.out is not None or args.dump_dir is None)
    if (not live_mode) and args.out is not None:
        write_mp4 = True
    out_path = args.out or dump_dir / f"{args.video.stem}_coach.mp4"
    if write_mp4:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    current = 1
    verdict: dict[int, str] = {}
    appear_order: dict[str, int] = {}
    order_st: dict[int, str] = {}
    pos_st: dict[int, str] = {}
    ori_st: dict[int, str] = {}
    saved_steps: set[int] = set()
    frozen: set[int] = set()
    placed_live: dict[str, tuple[int, int, int, int]] = {}
    last_status = "board empty — waiting for first part"
    n = 0
    n_still = 0
    last_out = None
    sum_live = None
    last_qwen_board = None
    board_lock = BoardLock()
    board_seen_t = None          # when Qwen last returned the breadboard box (whole-frame ask)
    crop_miss = False            # the last crop held no part: ask the whole frame next
    last_wait = None             # the motion gate's last reason to wait (logged once per change)
    last_draw_hits: list = []
    display_lock = threading.RLock()
    follow_stop = threading.Event()
    times = parse_times(args.times)
    live_stem = "live" if live_mode else args.video.stem
    reset_event = threading.Event()
    reset_pending: dict = {}
    if live_mode:
        def _on_usr1(_sig, _frame):
            reset_event.set()

        try:
            signal.signal(signal.SIGUSR1, _on_usr1)
        except (ValueError, OSError):
            pass
        start_reset_key_listener(reset_event)
        start_reset_button_server("0.0.0.0", args.reset_port, reset_event, args.reset_file)
        print(
            f"LIVE  source=rpi  in={args.live_jpeg}  out={args.live_out}  "
            f"poll={args.fps:g} Hz  iou={args.iou:g}",
            flush=True,
        )
        print(f"RESET: press r in this terminal  (or http://127.0.0.1:{args.reset_port}/)", flush=True)
        frames = poll_live_jpeg(
            args.live_jpeg,
            args.fps,
            reset_path=args.reset_file,
            reset_event=reset_event,
            pending=reset_pending,
            wake_path=args.qr_result,
        )
    else:
        print(
            f"VIDEO  source=video  in={args.video}  fps={args.fps:g}  iou={args.iou:g}",
            flush=True,
        )
        frames = sample_at_times(args.video, times) if times else sample_frames(args.video, args.fps)
    log_f = (dump_dir / "detections.txt").open("w")

    def write_display_jpeg(img: np.ndarray) -> None:
        nonlocal n_dump
        write_jpeg_atomic(OUTPUT_JPEG, img)
        if Path(args.live_out).resolve() != OUTPUT_JPEG.resolve():
            write_jpeg_atomic(args.live_out, img)
        if live_mode and args.frame_dump:
            with display_lock:
                n_dump += 1
                dest = frames_dir / live_overlay_name(n_dump, time.monotonic() - dump_t0)
            write_jpeg_atomic(dest, img)

    def paint_display(frame, status=None, draw_hits=None):
        """Write output.jpeg now from this Pi still + last overlay chrome."""
        nonlocal last_out
        with display_lock:
            hits = last_draw_hits if draw_hits is None else list(draw_hits)
            pose = last_qwen_board if last_qwen_board is not None else board_pose(frame)
            live, st, _ = overlay_live(
                frame,
                gold_pose,
                pose,
                hits,
                current,
                verdict,
                order_st,
                pos_st,
                ori_st,
                gold_uv=gold_uv,
            )
            if status is not None:
                st = status
            panel = compose(gold_vis, live, st, args.model, live_stem=live_stem)
            top = ribbon(panel.shape[1], current, order_st, pos_st, ori_st, photos)
            out_frame = scale_output(np.vstack([top, panel]), args.scale)
            if qr_gate is not None:
                draw_qr_popup(out_frame, qr_gate.view(time.monotonic()))
            last_out = out_frame
            write_display_jpeg(out_frame)
            return out_frame

    def follow_pi_stills() -> None:
        """Refresh output.jpeg from the on-disk Pi still, at most `--fps` (default 3)."""
        wait = 1.0 / max(float(args.fps), 0.1)
        while not follow_stop.wait(wait):
            if sum_live is not None:
                continue
            if not args.live_jpeg.is_file():
                continue
            frame = cv2.imread(str(args.live_jpeg))
            if frame is None:
                continue
            paint_display(frame, last_status)

    def reset_cycle(why: str) -> None:
        nonlocal current, verdict, appear_order, order_st, pos_st, ori_st
        nonlocal saved_steps, frozen, placed_live, last_status, sum_live, last_draw_hits
        nonlocal dump_dir, frames_dir, stamp, log_f, n_dump, dump_t0
        current = 1
        verdict = {}
        appear_order = {}
        order_st = {}
        pos_st = {}
        ori_st = {}
        saved_steps = set()
        frozen = set()
        placed_live = {}
        last_draw_hits = []
        last_status = "board empty — waiting for first part"
        sum_live = None
        if qr_gate is not None:
            qr_gate.reset()
        if motion is not None:
            motion.reset()
        print(f"RESET CYCLE ({why}) — back to STEP 1, models kept", flush=True)
        if live_mode:
            if log_f is not None:
                log_f.close()
            stamp = run_stamp()
            parent = dump_dir.parent if args.dump_dir is not None else reports
            dump_dir = unused_live_dump_dir(parent, stamp)
            dump_dir.mkdir(parents=True, exist_ok=True)
            frames_dir = dump_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            n_dump = 0
            dump_t0 = time.monotonic()
            log_f = (dump_dir / "detections.txt").open("w")
            print(f"Live dump → {frames_dir}  (new folder after reset)", flush=True)

    if live_mode:
        seed = cv2.imread(str(args.live_jpeg)) if args.live_jpeg.is_file() else None
        if seed is None:
            seed = gold.copy()
        paint_display(seed, last_status, [])
        threading.Thread(target=follow_pi_stills, daemon=True).start()
        print(
            f"Live view → {OUTPUT_JPEG}  (max {args.fps:g} fps)  "
            f"dump → {frames_dir if args.frame_dump else 'off (--no-frame-dump)'}",
            flush=True,
        )

    try:
        for t, frame in frames:
            if live_mode and reset_pending.get("reset"):
                reset_cycle(str(reset_pending.pop("reset")))
            if live_mode and sum_live is not None and last_out is not None:
                fitted = letterbox_bgr(sum_live, (last_out.shape[1], last_out.shape[0]))
                write_jpeg_atomic(args.live_out, fitted)
                n += 1
                print(f"[{n:03d}] t={t:05.2f}s  assembly summary (all 8 STEPs scored)", flush=True)
                continue
            if qr_gate is not None and len(frozen) < len(GOLD_STEPS):
                step_q = place_step(current, pos_st, ori_st)
                if qr_gate.needs(step_q):
                    # Scan before place: local decode only, nothing goes to the API. On the VMS
                    # the label is scanned in its popup instead (check_handoff).
                    passed = (qr_gate.check_handoff(step_q, time.monotonic()) if qr_gate.handoff
                              else qr_gate.check(step_q, frame, time.monotonic()))
                    if passed:
                        write_json(dump_dir / "qr_scans.json", {"gold": GOLD_NAME, "scans": qr_gate.scans})
                    last_status = qr_gate.status
                    out_frame = paint_display(frame, last_status)
                    if writer is not None:
                        writer.write(out_frame)
                    n += 1
                    line = f"[{n:03d}] t={t:05.2f}s  current=STEP {step_q}  QR  {qr_gate.status}"
                    print(line, flush=True)
                    log_f.write(line + "\n")
                    log_f.flush()
                    if args.max_frames is not None and n >= args.max_frames:
                        break
                    continue
            live_pose = last_qwen_board if last_qwen_board is not None else board_pose(frame)
            if motion is not None:
                region = (pad_xyxy(aabb_to_xyxy(as_pose(last_qwen_board).aabb), 0.06)
                          if last_qwen_board is not None else None)
                wait = motion.check(frame, t, region, place_step(current, pos_st, ori_st))
                if wait is not None and live_mode:
                    # Nothing to ask: the display thread keeps the screen live; log changes only.
                    if wait != last_wait:
                        line = f"[{n + 1:03d}] t={t:05.2f}s  current=STEP {min(current, 8)}  WAIT {wait}"
                        print(line, flush=True)
                        log_f.write(line + "\n")
                        log_f.flush()
                    last_wait = wait
                    if wait == "moving":
                        last_draw_hits = []
                    continue
                last_wait = wait
                hand_any = wait == "moving"
                yolo_dict = {"backend": "motion", "hand": hand_any, "wait": wait,
                             "on_board": hand_any, "boxes": []}
                yolo_obj = None
                skip_qwen = wait is not None
            elif hand_client is not None:
                yolo_obj = hand_client.infer(HandRequest.from_bgr(frame, conf=hand_thr))
                yolo_dict = yolo_obj.to_dict()
                yolo_dict["backend"] = "yolo"
            else:
                yolo_obj = detector.client.infer_hand(HandRequest.from_bgr(frame, conf=hand_thr))
                yolo_dict = yolo_obj.to_dict()
                yolo_dict["backend"] = "qwen"
            if yolo_obj is not None:
                hand_any = bool(yolo_obj.hand)
                skip_qwen = skip_qwen_for_hand(hand_any, yolo_obj.boxes, last_qwen_board)
                yolo_dict["on_board"] = boxes_hit_board(yolo_obj.boxes, last_qwen_board)
            yolo_dict["skip_qwen"] = skip_qwen
            yolo_dict["gate_board_aabb"] = (
                list(as_pose(last_qwen_board).aabb) if last_qwen_board is not None else None
            )
            just_scored: set[int] = set()
            if skip_qwen:
                hits = []
                draw_hits: list[Hit] = []
                qwen_dict = {
                    "schema": DETECT_SCHEMA,
                    "skipped": True,
                    "reason": yolo_dict.get("wait") or "hand_on_board",
                    "model": args.model,
                    "detections": [],
                    "gate_board_aabb": yolo_dict["gate_board_aabb"],
                }
            else:
                step_now = place_step(current, pos_st, ori_st)
                uid_now = GOLD_STEPS[step_now - 1][1]
                lab_now = vl_class(uid_now)
                occupied = occupy_placed_boxes(
                    frozen, placed_live, gold_uv, gold_pose, live_pose, frame.shape
                )
                detect_frame = mask_placed_regions(frame, occupied)
                roi = None
                if (args.crop and last_qwen_board is not None and board_seen_t is not None
                        and not crop_miss and t - board_seen_t < BOARD_REFRESH_S):
                    try:
                        roi = step_roi(
                            gold_expected(uid_now, gold_pose, last_qwen_board, gold_uv), frame.shape
                        )
                    except KeyError:
                        roi = None
                where = f"crop {roi}" if roi is not None else "whole frame"
                print(f"Calling VLM for {lab_now} ({where}) — awaiting a response from VLM …", flush=True)
                if motion is not None:
                    motion.asked(step_now, t)
                hits, qwen_obj, qwen_meta = detector.detect(
                    detect_frame,
                    labels=[lab_now],
                    want_uids={uid_now},
                    roi=roi,
                )
                qwen_board = qwen_meta.get("board_pose")
                if roi is not None:
                    live_pose = last_qwen_board          # a crop has no board box: keep the last
                    qwen_meta["board_source"] = "kept"
                    qwen_meta["board_aabb"] = list(as_pose(live_pose).aabb)
                else:
                    seen = board_lock.update(qwen_board)
                    if seen in ("first", "kept", "moved"):
                        board_seen_t = t
                    if seen not in ("none", "kept"):
                        print(f"Board {seen}: qwen={list(as_pose(qwen_board).aabb)}  "
                              f"kept={list(board_lock.pose.aabb)}", flush=True)
                    if board_lock.pose is not None:
                        live_pose = last_qwen_board = board_lock.pose
                        qwen_meta["board_source"] = f"qwen_{seen}"
                    else:
                        # Qwen has never seen the board: the colour guess, for this frame only
                        live_pose = board_pose(frame)
                        qwen_meta["board_source"] = "cv_fallback"
                    qwen_meta["board_aabb"] = list(live_pose.aabb)
                qwen_dict = qwen_obj.to_dict()
                qwen_dict.update({k: v for k, v in qwen_meta.items() if k != "board_pose"})
                qwen_dict["prompt"] = detect_prompt([lab_now], include_board=roi is None)[:280]
                placed_before = set(frozen)
                new_hits = hits_not_on_placed(fresh_hits(hits, placed_before), occupied)
                note_appear_order(new_hits, appear_order)
                current, notes = advance(
                    current,
                    verdict,
                    new_hits,
                    gold_pose,
                    live_pose,
                    args.iou,
                    frozen,
                    order_st,
                    pos_st,
                    ori_st,
                    appear_order,
                    frame,
                    gold_uv=gold_uv,
                    center_tol=args.center_tol,
                )
                just_scored = frozen - placed_before
                # A crop that did not pass the STEP (nothing there, or the part looks misplaced):
                # ask the whole frame next - the board may have moved, or the part is further off.
                crop_miss = roi is not None and step_now not in frozen
                if crop_miss and motion is not None:
                    motion.ask_again()
                draw_hits = [h for h in new_hits if GOLD_STEP_BY_UID.get(h.uid) in just_scored]
                for h in new_hits:
                    st = GOLD_STEP_BY_UID.get(h.uid)
                    if st in frozen:
                        placed_live[h.uid] = h.box
            live, status, _ = overlay_live(
                frame,
                gold_pose,
                live_pose,
                draw_hits,
                current,
                verdict,
                order_st,
                pos_st,
                ori_st,
                gold_uv=gold_uv,
            )
            if skip_qwen:
                status = last_status
            else:
                last_status = status
            panel = compose(
                gold_vis, live, f"t={t:05.2f}s   {status}", args.model, live_stem=live_stem
            )
            top = ribbon(
                panel.shape[1], current, order_st, pos_st, ori_st, photos, clock=f"t={t:05.2f}s"
            )
            canvas = np.vstack([top, panel])
            out_frame = scale_output(canvas, args.scale)
            if qr_gate is not None:
                draw_qr_popup(out_frame, qr_gate.view(time.monotonic()))
            last_out = out_frame
            if live_mode:
                last_draw_hits = list(draw_hits)
                if len(frozen) >= len(GOLD_STEPS):
                    if sum_live is None:
                        sum_live = compose_summary(
                            args.video.stem, order_st, pos_st, ori_st, photos, args.model
                        )
                        sum_path = dump_dir / "assembly_summary.jpg"
                        cv2.imwrite(str(sum_path), sum_live)
                        cv2.imwrite(str(reports / "live_assembly_summary.jpg"), sum_live)
                        print(f"All 8 STEPs scored. Summary → {sum_path}", flush=True)
                        if args.result_jpeg is not None:
                            # The finished board as the camera saw it (no overlay): the result photo.
                            write_jpeg_atomic(args.result_jpeg, frame)
                            print(f"Result photo → {args.result_jpeg}", flush=True)
                    out_frame = letterbox_bgr(sum_live, (out_frame.shape[1], out_frame.shape[0]))
                    last_out = out_frame
                    write_display_jpeg(out_frame)
                else:
                    paint_display(frame, status, draw_hits)
            else:
                new_steps = [step for step in sorted(just_scored) if step not in saved_steps]
                save_still = not args.one_per_step
                if args.one_per_step:
                    save_still = bool(new_steps)
                frame_i = n + 1
                base = f"{args.video.stem}_{frame_i:03d}_t{t:07.2f}s"
                live_name = f"{base}_live.jpg"
                overlay_name = f"{base}.jpg"
                if not save_still:
                    overlay_name = ""
                if save_still:
                    if args.one_per_step:
                        overlay_name = None
                        for step in new_steps:
                            saved_steps.add(step)
                            uid = GOLD_STEPS[step - 1][1]
                            overlay_name = f"STEP{step:02d}_{pretty_class(uid).replace(' ', '_')}_t{t:07.2f}s.jpg"
                            cv2.imwrite(str(frames_dir / overlay_name), out_frame)
                            n_still += 1
                    else:
                        cv2.imwrite(str(frames_dir / overlay_name), out_frame)
                        n_still += 1
                cv2.imwrite(str(frames_dir / live_name), frame)
                write_json(
                    frames_dir / f"{base}_yolo.json",
                    api_sidecar(frame_i, t, live_name, overlay_name or "", yolo_dict),
                )
                write_json(
                    frames_dir / f"{base}_qwen.json",
                    api_sidecar(frame_i, t, live_name, overlay_name or "", qwen_dict),
                )
            if write_mp4:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(out_path), fourcc, args.fps, (out_frame.shape[1], out_frame.shape[0])
                    )
                    if not writer.isOpened():
                        print("Could not open VideoWriter", file=sys.stderr)
                        return 1
                writer.write(out_frame)
            n += 1
            ids = [h.uid for h in hits]
            if motion is not None:
                tag = f"WAIT {yolo_dict.get('wait')}  " if skip_qwen else ""
            else:
                tag = 'HAND-ON-BOARD  ' if skip_qwen else ('HAND-OFF-BOARD  ' if hand_any else '')
            line = (
                f"[{n:03d}] t={t:05.2f}s  current=STEP {min(current, 8)}  {tag}"
                f"ord={order_st}  pos={pos_st}  ori={ori_st}  parts={ids}"
            )
            print(line, flush=True)
            log_f.write(line + "\n")
            log_f.flush()
            if args.max_frames is not None and n >= args.max_frames:
                break
            if args.one_per_step and len(saved_steps) >= len(GOLD_STEPS):
                break
    except KeyboardInterrupt:
        print("stop", flush=True)
    finally:
        follow_stop.set()
        log_f.close()

    print(f"ORDER: {order_st}")
    print(f"POSITION: {pos_st}")
    print(f"ORIENTATION: {ori_st}")
    if n:
        sum_img = compose_summary(args.video.stem, order_st, pos_st, ori_st, photos, args.model)
        sum_path = dump_dir / "assembly_summary.jpg"
        cv2.imwrite(str(sum_path), sum_img)
        if not live_mode:
            also = reports / f"{args.video.stem}_coach_{stamp}_summary.jpg"
            cv2.imwrite(str(also), sum_img)
            canonical = reports / f"{args.video.stem}_assembly_summary.jpg"
            cv2.imwrite(str(canonical), sum_img)
        print(f"Summary → {sum_path}")

        if writer:
            if last_out is not None:
                hold = max(1, int(round(float(args.fps) * SUMMARY_HOLD_S)))
                fitted = letterbox_bgr(sum_img, (last_out.shape[1], last_out.shape[0]))
                cv2.imwrite(str(frames_dir / "assembly_summary.jpg"), fitted)
                for _ in range(hold):
                    writer.write(fitted)
                n += hold
                print(f"Appended {hold} summary frames ({SUMMARY_HOLD_S:.1f}s) to MP4")
            writer.release()
            remux_h264(out_path)
    if live_mode:
        print(f"Live overlay → {OUTPUT_JPEG}  scored={n}  dumped={n_dump} → {frames_dir}")
    else:
        print(f"Dumped {n_still} overlay stills + live JPEG/JSON → {frames_dir}")
    if write_mp4:
        print(f"Wrote {n} frames @ {args.fps} fps → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
