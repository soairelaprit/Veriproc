"""Make a gold from a recording: golds/<name>/video.mp4 -> gold.jpg, gold_annotated.jpg, gold.json.

The operator records it on the machine (VMS Veriproc: New image): the empty board first,
then the parts one by one, hands away from the board between two parts. This finds those
still moments, drops the ones with a hand in view, and keeps the board as it grew:

    video   -> one frame every EVERY_S
            -> steady stills: STEADY_N frames in a row that barely move (a hand moving = not steady);
               a still where no spot changed since the one before is the same scene, held longer
            -> Qwen hand check on each still, clean ones kept      (one call per still)
            -> the last clean still is gold.jpg
            -> Qwen boxes on gold.jpg: the breadboard and every part  (one call)
            -> step order: the clean still where each part's box first changed against
               the first clean still (the empty board)
            -> gold.json (schema veriproc.gold.v1) + gold_annotated.jpg

Progress goes to build.json in the same folder - the VMS Images screen shows it:

    {"state": "building" | "ready" | "failed", "progress": 0..100, "message": "..."}

Nothing here is a model: the two questions go to the same Qwen client the coach uses.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from veriproc.clients.qwen_detect import BOARD_LABEL, CLASS_HINTS, boxes_from_text  # noqa: F401
from veriproc.clients.schemas import DetectRequest, HandRequest

SCHEMA = "veriproc.gold.v1"
BUILD_FILE = "build.json"
GOLD_FILE = "gold.json"
FRAME = "gold.jpg"
ANNOTATED = "gold_annotated.jpg"
VIDEO_NAMES = ("video.mp4", "video.avi")

EVERY_S = 0.5           # one frame looked at every half second
SMALL_W = 160           # motion is measured on a small blurred grey copy
STEADY_N = 3            # this many frames in a row without motion = a still moment (~1.5 s)
MOTION_THR = 2.5        # mean grey change between two frames below this = no motion
SAME_THR = 12.0         # no spot changed more than this since the still before: the same scene
SAME_BLOCK = 7          # ... a spot being this many pixels square on the small copy (one small part)
MAX_STILLS = 40         # Qwen hand checks at most; more stills are thinned, the last one kept
HAND_CONF = 0.5
PLACED_MIN = 10.0       # a part's box changed by less than this since the empty board: it was there
PLACED_PART = 0.5       # placed on the first still that shows this share of its final change
DUPLICATE_IOU = 0.6
LABEL_RE = re.compile(r"[^a-z0-9]+")


class BuildError(RuntimeError):
    """Something the operator can act on; the message is shown on the Images screen."""


@dataclass
class Still:
    t: float              # seconds into the video
    frame: np.ndarray     # full size BGR
    small: np.ndarray     # small blurred grey, for motion


@dataclass
class Part:
    label: str
    box: tuple[int, int, int, int]
    placed: int = 0       # index of the clean still it first shows on


# ---------------------------------------------------------------- build.json
def write_status(folder: Path, state: str, progress: int, message: str = "") -> None:
    """build.json, replaced atomically (the Images screen reads it every second)."""
    folder = Path(folder)
    data = {"state": state, "progress": int(max(0, min(100, progress))), "message": message,
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = folder / (BUILD_FILE + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(folder / BUILD_FILE)


def find_video(folder: Path) -> Path | None:
    for name in VIDEO_NAMES:
        if (Path(folder) / name).is_file():
            return Path(folder) / name
    return None


# ---------------------------------------------------------------- stills
def small(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    out = cv2.resize(grey, (SMALL_W, max(1, int(h * SMALL_W / w))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(out, (5, 5), 0)


def motion(a: np.ndarray, b: np.ndarray) -> float:
    """Mean grey change, with the overall brightness change taken out (auto exposure)."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    return float(np.abs((a - a.mean()) - (b - b.mean())).mean())


def local_change(a: np.ndarray, b: np.ndarray) -> float:
    """The largest change in any one spot: a part as small as a header pin still counts,
    where the mean over the whole frame (motion()) hardly moves."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    diff = np.abs((a - a.mean()) - (b - b.mean()))
    return float(cv2.blur(diff, (SAME_BLOCK, SAME_BLOCK)).max())


def read_video(path: Path, every_s: float = EVERY_S):
    """(seconds, frame, share read 0..1) every `every_s` seconds of the video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise BuildError(f"cannot open the recording {Path(path).name}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * every_s)))
        index = 0
        while True:
            if not cap.grab():
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    yield index / fps, frame, (index / total if total else 0.0)
            index += 1
    finally:
        cap.release()


def steady_stills(frames, steady_n: int = STEADY_N, motion_thr: float = MOTION_THR,
                  same_thr: float = SAME_THR) -> list[Still]:
    """One still per quiet moment. `frames` yields (seconds, frame) or (seconds, frame, share).

    Steady = STEADY_N frames in a row with no motion overall and no spot changing. A steady
    frame that shows the same scene as the last still replaces it (the newest is kept, the
    hand has had longest to leave); any other steady frame is a new still."""
    stills: list[Still] = []
    previous = None
    run = 0
    for item in frames:
        t, frame = item[0], item[1]
        now = small(frame)
        quiet = (previous is not None and motion(previous, now) < motion_thr
                 and local_change(previous, now) < same_thr)
        run = run + 1 if quiet else 0
        previous = now
        if run < steady_n - 1:
            continue
        if stills and local_change(stills[-1].small, now) < same_thr:
            stills[-1] = Still(t, frame, now)
        else:
            stills.append(Still(t, frame, now))
    return stills


def thin(stills: list, limit: int = MAX_STILLS) -> list:
    """At most `limit`, spread evenly, the first and the last always kept."""
    if len(stills) <= limit:
        return list(stills)
    picks = sorted({round(i * (len(stills) - 1) / (limit - 1)) for i in range(limit)})
    return [stills[i] for i in picks]


# ---------------------------------------------------------------- parts
def clean_label(text: str) -> str:
    return LABEL_RE.sub("_", str(text).strip().lower()).strip("_")[:40]


def part_prompt() -> str:
    """Every part on the board, named with the coach's labels where one fits."""
    known = "\n".join(f"- {hint}" for hint in CLASS_HINTS.values())
    return (
        "Top-down photo of a breadboard with electronic parts plugged into it. Return JSON boxes "
        f"for the breadboard and for every part on it. Use label \"{BOARD_LABEL}\" for the whole "
        "board (both power rails, tight to the plastic). Use one of these labels when it fits:\n"
        f"{known}\n"
        "For any other part use a short lower_case name with _ (for example resistor, led, "
        "jumper_wire, push_button). One box per part. No holes, table, or fingers. "
        f'JSON only: [{{"bbox_2d":[x1,y1,x2,y2],"label":"{BOARD_LABEL}"}},...]. '
        "bbox_2d is 0-1000 of this image."
    )


def to_pixels(bbox, width: int, height: int) -> tuple[int, int, int, int]:
    """Qwen's 0-1000 box (or pixels, when any value is over 1000) -> clipped pixels."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if max(x1, y1, x2, y2) <= 1000.0:
        x1, x2 = x1 / 1000.0 * width, x2 / 1000.0 * width
        y1, y2 = y1 / 1000.0 * height, y2 / 1000.0 * height
    x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
    y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def split_board(boxes, width: int, height: int):
    """Qwen boxes -> (board box or None, parts on the board, no duplicates, no slivers)."""
    board, parts = None, []
    for box in boxes:
        label = clean_label(box.label)
        if not label or len(box.bbox_2d) != 4:
            continue
        px = to_pixels(box.bbox_2d, width, height)
        if px[2] - px[0] < 4 or px[3] - px[1] < 4:
            continue
        if label in (BOARD_LABEL, "board", "solderless_breadboard"):
            if board is None or (px[2] - px[0]) * (px[3] - px[1]) > (board[2] - board[0]) * (board[3] - board[1]):
                board = px
            continue
        parts.append(Part(label, px))
    if board is not None:
        def inside(p):
            cx, cy = (p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2
            return board[0] <= cx <= board[2] and board[1] <= cy <= board[3]
        parts = [p for p in parts if inside(p)]
    kept: list[Part] = []
    for part in parts:
        if any(iou(part.box, k.box) > DUPLICATE_IOU for k in kept):
            continue
        kept.append(part)
    return board, kept


def change_in(box, a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return motion(a[y1:y2, x1:x2], b[y1:y2, x1:x2])


def order_parts(parts: list[Part], clean: list[np.ndarray]) -> list[Part]:
    """Step order: the clean still (index) where each box first changed against clean[0]."""
    greys = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0) for f in clean]
    for part in parts:
        changes = [change_in(part.box, g, greys[0]) for g in greys]
        final = changes[-1]
        if final < PLACED_MIN:
            part.placed = 0                        # already on the board when recording began
            continue
        threshold = max(PLACED_MIN, PLACED_PART * final)
        part.placed = next((i for i, c in enumerate(changes) if i and c >= threshold), len(changes) - 1)
    # same still: bottom first, then left to right (the order the board is usually filled)
    return sorted(parts, key=lambda p: (p.placed, -p.box[3], p.box[0]))


def make_steps(parts: list[Part]) -> list[dict]:
    steps = []
    for n, part in enumerate(parts, start=1):
        hint = CLASS_HINTS.get(part.label) or f"{part.label}: {part.label.replace('_', ' ')}"
        steps.append({"step": n, "uid": f"C{n:02d}_{part.label}", "label": part.label,
                      "box": list(part.box), "hint": hint})
    return steps


def gold_meta(name: str, steps: list[dict], source: str, seconds: float) -> dict:
    return {"schema": SCHEMA, "name": name,
            "description": f"Made on the machine from {source} (gold still at t={seconds:.1f} s).",
            "source_video": source, "frame": FRAME, "annotated": ANNOTATED, "steps": steps}


def write_gold(folder: Path, meta: dict) -> None:
    """gold.json the way vms/apps/veriproc/gold.py writes it: one step per line."""
    meta = dict(meta)
    steps = meta.pop("steps")
    head = json.dumps(meta, indent=2, ensure_ascii=False)
    body = ",\n".join("    " + json.dumps(s, ensure_ascii=False) for s in steps)
    out = head[:-2] + ",\n" + f'  "steps": [\n{body}\n  ]\n}}\n'
    tmp = Path(folder) / (GOLD_FILE + ".tmp")
    tmp.write_text(out, encoding="utf-8")
    tmp.replace(Path(folder) / GOLD_FILE)


COLOURS = [(0, 140, 255), (255, 180, 0), (180, 0, 255), (0, 220, 220), (80, 200, 80),
           (40, 40, 220), (200, 120, 40), (120, 200, 255)]


def draw_annotated(frame: np.ndarray, steps: list[dict], board=None) -> np.ndarray:
    out = frame.copy()
    if board is not None:
        cv2.rectangle(out, board[:2], board[2:], (0, 200, 255), 2)
    for s in steps:
        x1, y1, x2, y2 = s["box"]
        colour = COLOURS[(s["step"] - 1) % len(COLOURS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 3)
        text = f"{s['step']}:{s['label']}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + 6), colour, -1)
        cv2.putText(out, text, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def save_jpeg(path: Path, image: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.jpg")
    if not cv2.imwrite(str(tmp), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise BuildError(f"cannot write {path.name}")
    tmp.replace(path)


# ---------------------------------------------------------------- the build
def build(folder: Path, client, model: str = "", video: Path | None = None,
          every_s: float = EVERY_S, status=write_status) -> dict:
    """Make the gold in `folder` from its recording. Returns the gold.json written.

    `client` is a Qwen client (make_qwen_client): infer() for boxes, infer_hand() for hands.
    Raises BuildError with what to tell the operator.
    """
    folder = Path(folder)
    video = Path(video) if video else find_video(folder)
    if video is None or not video.is_file():
        raise BuildError("the recording is missing - record this image again")

    status(folder, "building", 1, "Reading the recording")
    def frames():
        for t, frame, share in read_video(video, every_s):
            status_every(t, share)
            yield t, frame
    last = [0.0]
    def status_every(t, share):
        if t - last[0] >= 5.0:
            last[0] = t
            status(folder, "building", 1 + int(29 * share), "Reading the recording")
    stills = thin(steady_stills(frames()))
    if len(stills) < 2:
        raise BuildError("no still moments in the recording - hold still a moment after each part")

    clean: list[Still] = []
    for n, still in enumerate(stills, start=1):
        status(folder, "building", 30 + int(50 * (n - 1) / len(stills)),
               f"Checking for hands: {n} of {len(stills)}")
        try:
            answer = client.infer_hand(HandRequest.from_bgr(still.frame, conf=HAND_CONF))
        except Exception as exc:
            raise BuildError(f"Qwen API: {exc}") from exc
        if not answer.hand:
            clean.append(still)
    if len(clean) < 2:
        raise BuildError("a hand is in view in every still - keep hands off the board between parts")

    gold = clean[-1]
    height, width = gold.frame.shape[:2]
    status(folder, "building", 82, "Finding the parts")
    try:
        answer = client.infer(DetectRequest.from_bgr(gold.frame, model=model, prompt=part_prompt()))
    except Exception as exc:
        raise BuildError(f"Qwen API: {exc}") from exc
    board, parts = split_board(answer.detections, width, height)
    if not parts:
        raise BuildError("no parts found on the last still - is the board in view?")

    status(folder, "building", 92, "Putting the parts in order")
    steps = make_steps(order_parts(parts, [s.frame for s in clean]))
    save_jpeg(folder / FRAME, gold.frame)
    save_jpeg(folder / ANNOTATED, draw_annotated(gold.frame, steps, board))
    meta = gold_meta(folder.name, steps, video.name, gold.t)
    write_gold(folder, meta)
    status(folder, "ready", 100, f"{len(steps)} parts")
    return meta
