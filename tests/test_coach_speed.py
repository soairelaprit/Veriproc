"""The coach's speed changes: local motion gate, looser POSITION, crop around the STEP."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coach_assembly as c  # noqa: E402
from veriproc.clients.qwen_detect import detect_prompt  # noqa: E402
from veriproc.clients.schemas import DetectResponse, VlBox  # noqa: E402


def setup_function(_=None):
    c.use_gold(c.DEFAULT_GOLD)
    c.GOLD_LABELS = {uid: uid.split("_", 1)[1] for _, uid, _ in c.GOLD_STEPS}


def _board(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((1280, 720, 3), 200, np.uint8)
    img += rng.integers(0, 3, img.shape, dtype=np.uint8)          # sensor noise
    return img


# ---------------------------------------------------------------- POSITION
def test_iou_half_passes():
    assert c.placed_ok((100, 100, 200, 200), (110, 110, 210, 210))     # IoU 0.68
    assert not c.placed_ok((100, 100, 200, 200), (110, 110, 210, 210), iou_thr=0.8, center_tol=0)


def test_small_part_drift_passes_on_centre():
    gold = (300, 300, 340, 340)                                        # header pin, 40 px
    drift = (294, 295, 354, 355)                                       # loose box, a few px off
    assert c.iou(drift, gold) < 0.5
    assert c.placed_ok(drift, gold)


def test_one_row_off_fails():
    gold = (300, 300, 340, 340)
    assert not c.placed_ok((300, 330, 340, 370), gold)                 # 30 px down: next rows


def test_centre_needs_similar_size():
    gold = (300, 300, 340, 340)
    assert not c.placed_ok((260, 260, 380, 380), gold)                 # same centre, 9x the area


# ---------------------------------------------------------------- motion gate
def test_motion_gate_sequence():
    g = c.MotionGate()
    still = _board()
    assert g.check(still, 0.0, step=1) == "settling"                  # nothing to compare yet
    assert g.check(_board(1), 0.3, step=1) is None                    # still: ask
    g.asked(1, 0.3)
    assert g.check(_board(2), 0.6, step=1) == "unchanged"             # same picture: don't
    hand = _board(3)
    hand[400:800, 200:500] = 60
    assert g.check(hand, 0.9, step=1) == "moving"
    placed = _board(4)
    placed[600:640, 300:340] = 20                                     # a small part appeared
    assert g.check(placed, 1.2, step=1) == "moving"                   # the hand just left
    assert g.check(placed, 1.5, step=1) is None                       # still and changed: ask


def test_motion_gate_rechecks_and_new_step():
    g = c.MotionGate()
    g.check(_board(), 0.0, step=1)
    assert g.check(_board(), 0.3, step=1) is None
    g.asked(1, 0.3)
    assert g.check(_board(), 0.6, step=2) is None                     # next STEP: ask again
    g.asked(2, 0.6)
    assert g.check(_board(), 0.9, step=2) == "unchanged"
    assert g.check(_board(), 0.6 + c.RECHECK_S + 0.1, step=2) == "settling"   # gap too long
    assert g.check(_board(), 0.6 + c.RECHECK_S + 0.3, step=2) is None


def test_motion_outside_board_is_ignored():
    g = c.MotionGate()
    g.check(_board(), 0.0)
    hand = _board()
    hand[0:200, 0:300] = 50                                           # above the board
    assert g.check(hand, 0.3, region=(100, 400, 620, 1200)) is None


# ---------------------------------------------------------------- crop
def test_step_roi_pads_and_clips():
    assert c.step_roi((300, 300, 340, 340), (1280, 720, 3)) == (204, 204, 436, 436)
    assert c.step_roi((10, 10, 610, 110), (1280, 720, 3)) == (0, 0, 720, 710)


class _Client:
    def __init__(self, dets):
        self.dets = dets
        self.prompts = []
        self.shapes = []

    def infer(self, req):
        self.prompts.append(req.prompt)
        import base64
        import cv2
        buf = np.frombuffer(base64.b64decode(req.image_jpeg_b64), np.uint8)
        self.shapes.append(cv2.imdecode(buf, cv2.IMREAD_COLOR).shape)
        return DetectResponse(model="m", detections=[VlBox(**d) for d in self.dets])


def test_crop_detect_maps_boxes_back():
    setup_function()
    # crop (204,204)-(436,436) is 232 px, enlarged to 512 (k=2.207); Qwen answers in 0-1000
    client = _Client([{"label": "header_pin", "bbox_2d": [400, 400, 600, 600]}])
    det = c.Qwen3VLDetector(client, "m")
    hits, _, meta = det.detect(_board(), labels=["header_pin"], want_uids={"C08_header_pin"},
                               roi=(204, 204, 436, 436))
    assert client.shapes[0][:2] == (512, 512)
    assert "breadboard" not in client.prompts[0].split("\n")[1]
    assert meta["board_pose"] is None and meta["crop_scale"] > 2
    assert len(hits) == 1
    x1, y1, x2, y2 = hits[0].box
    assert abs(x1 - 297) <= 2 and abs(y1 - 297) <= 2 and abs(x2 - 343) <= 2 and abs(y2 - 343) <= 2


def test_prompt_without_board_does_not_ask_for_it():
    assert "breadboard box" not in detect_prompt(["header_pin"], include_board=False)
    assert "breadboard box" in detect_prompt(["header_pin"], include_board=True)


def test_crop_joins_split_part():
    setup_function()
    # Qwen boxed the two ends of a crystal module; in the crop they become one box
    client = _Client([{"label": "crystal_oscillator", "bbox_2d": [338, 406, 442, 556]},
                      {"label": "crystal_oscillator", "bbox_2d": [566, 406, 670, 556]}])
    det = c.Qwen3VLDetector(client, "m")
    hits, _, _ = det.detect(_board(), labels=["crystal_oscillator"],
                            want_uids={"C04_crystal_oscillator"}, roi=(176, 441, 551, 746))
    assert len(hits) == 1
    x1, y1, x2, y2 = hits[0].box
    assert c.placed_ok(hits[0].box, (301, 566, 426, 621))


def test_failed_crop_is_asked_again_whole():
    g = c.MotionGate()
    g.check(_board(), 0.0, step=4)
    assert g.check(_board(), 0.3, step=4) is None
    g.asked(4, 0.3)
    g.ask_again()                                                      # the crop did not pass
    assert g.check(_board(), 0.6, step=4) is None


# ---------------------------------------------------------------- board lock
def _pose(x1, y1, x2, y2):
    return c.pose_from_aabb(x1, y1, x2 - x1, y2 - y1)


def test_board_lock_ignores_a_bad_box():
    lock = c.BoardLock()
    assert lock.update(_pose(90, 75, 490, 1155)) == "first"
    assert lock.update(_pose(92, 74, 491, 1150)) == "kept"
    assert lock.update(_pose(90, 75, 490, 700)) == "ignored"          # an arm over the bottom
    assert lock.update(None) == "none"
    x1, y1, x2, y2 = c.aabb_to_xyxy(lock.pose.aabb)
    assert abs(y2 - 1153) <= 3                                        # the board did not move


def test_board_lock_follows_a_real_move():
    lock = c.BoardLock()
    lock.update(_pose(90, 75, 490, 1155))
    lock.update(_pose(90, 75, 490, 1155))
    moved = _pose(150, 75, 550, 1155)
    assert lock.update(moved) == "ignored"
    assert lock.update(moved) == "ignored"
    assert lock.update(moved) == "moved"                              # three in a row
    assert c.aabb_to_xyxy(lock.pose.aabb)[0] == 150


def test_board_lock_replaces_a_bad_first_box():
    lock = c.BoardLock()
    lock.update(_pose(90, 75, 490, 700))                              # first box was short
    assert lock.update(_pose(90, 75, 490, 1155)) == "first"           # not sure yet: replaced
    assert lock.update(_pose(91, 76, 489, 1154)) == "kept"
