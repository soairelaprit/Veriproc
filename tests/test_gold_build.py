"""gold_build: a made-up recording (empty board, a hand, two parts) -> gold.json in step order."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import coach_assembly as coach  # noqa: E402
from veriproc import gold_build as gb  # noqa: E402
from veriproc.clients.schemas import DetectResponse, HandResponse, VlBox  # noqa: E402

W, H = 180, 320                     # portrait, like the coach still
BOARD = (30, 20, 150, 300)
UART = (50, 220, 130, 280)          # placed first (bottom)
IMU = (60, 60, 120, 140)            # placed second
HAND = (0, 0, 255)                  # pure red blob = a hand


def scene(parts, hand_at=None):
    img = np.full((H, W, 3), 60, np.uint8)
    cv2.rectangle(img, BOARD[:2], BOARD[2:], (225, 230, 230), -1)
    for box, colour in parts:
        cv2.rectangle(img, box[:2], box[2:], colour, -1)
    if hand_at is not None:
        cv2.circle(img, hand_at, 30, HAND, -1)
    return img


def recording(fps=10):
    """Empty 2 s, hand moves 1.5 s, UART 2 s, hand still on board 2 s, hand moves, IMU 2 s."""
    uart = (UART, (40, 160, 40))
    imu = (IMU, (160, 40, 160))
    frames = [scene([])] * (2 * fps)
    frames += [scene([], (20 + 8 * i, 200)) for i in range(15)]
    frames += [scene([uart])] * (2 * fps)
    frames += [scene([uart], (90, 150))] * (2 * fps)          # still, but a hand is there
    frames += [scene([uart], (20 + 8 * i, 100)) for i in range(15)]
    frames += [scene([uart, imu])] * (2 * fps)
    return frames


def write_video(path: Path, frames, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()


def k(box):
    """Pixels -> Qwen 0-1000."""
    return [box[0] / W * 1000, box[1] / H * 1000, box[2] / W * 1000, box[3] / H * 1000]


class FakeQwen:
    def __init__(self):
        self.hand_calls = 0
        self.detect_calls = 0

    def infer_hand(self, request):
        self.hand_calls += 1
        frame = request.decode_bgr()
        red = (frame[:, :, 2] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 0] < 60)
        return HandResponse(hand=bool(red.sum() > 50), score=1.0, model="fake", boxes=[])

    def infer(self, request):
        self.detect_calls += 1
        return DetectResponse(detections=[
            VlBox(bbox_2d=k(BOARD), label="breadboard"),
            VlBox(bbox_2d=k(IMU), label="imu_breakout"),
            VlBox(bbox_2d=k(UART), label="USB UART"),
            VlBox(bbox_2d=k((UART[0] + 2, UART[1] + 2, UART[2], UART[3])), label="usb_uart"),  # duplicate
            VlBox(bbox_2d=k((2, 2, 20, 20)), label="resistor"),                              # off the board
        ], model="fake")


class GoldBuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "board_v2"
        self.folder.mkdir()

    def test_a_recording_becomes_a_gold_in_step_order(self):
        write_video(self.folder / "video.avi", recording())
        qwen = FakeQwen()
        seen = []
        meta = gb.build(self.folder, qwen, status=lambda f, s, p, m="": (seen.append((s, p)),
                                                                          gb.write_status(f, s, p, m)))
        self.assertEqual([s["uid"] for s in meta["steps"]], ["C01_usb_uart", "C02_imu_breakout"])
        self.assertEqual(qwen.detect_calls, 1)
        self.assertLessEqual(qwen.hand_calls, 6)                 # stills only, not every frame
        self.assertTrue((self.folder / "gold.jpg").is_file())
        self.assertTrue((self.folder / "gold_annotated.jpg").is_file())
        status = json.loads((self.folder / "build.json").read_text())
        self.assertEqual((status["state"], status["progress"]), ("ready", 100))
        progress = [p for _s, p in seen]
        self.assertEqual(progress, sorted(progress))             # the ring only goes forward
        # the coach reads what was written
        gold = coach.load_gold(self.folder)
        self.assertEqual([s["label"] for s in gold["steps"]], ["usb_uart", "imu_breakout"])
        self.assertEqual(gold["frame"], self.folder / "gold.jpg")
        self.assertEqual(cv2.imread(str(gold["frame"])).shape[:2], (H, W))

    def test_no_recording(self):
        with self.assertRaises(gb.BuildError) as err:
            gb.build(self.folder, FakeQwen(), status=lambda *a: None)
        self.assertIn("record this image again", str(err.exception))

    def test_hands_in_every_still(self):
        frames = [scene([], (90, 150))] * 30 + [scene([], (20 + 8 * i, 150)) for i in range(15)] \
            + [scene([], (60, 100))] * 30
        write_video(self.folder / "video.avi", frames)
        with self.assertRaises(gb.BuildError) as err:
            gb.build(self.folder, FakeQwen(), status=lambda *a: None)
        self.assertIn("hand", str(err.exception))

    def test_a_small_part_is_its_own_still(self):
        pin = ((140, 40, 146, 46), (20, 20, 20))                 # a few pixels, like a header pin
        a, b = scene([]), scene([pin])
        moving = [scene([], (20 + 8 * i, 200)) for i in range(6)]
        stills = gb.steady_stills([(i, f) for i, f in enumerate([a] * 5 + moving + [b] * 5)])
        self.assertEqual(len(stills), 2)
        self.assertLess(gb.motion(gb.small(a), gb.small(b)), gb.MOTION_THR)   # the mean misses it

    def test_steady_stills_and_thin(self):
        a, b = scene([]), scene([(UART, (40, 160, 40))])
        moving = [scene([], (20 + 8 * i, 200)) for i in range(6)]
        stills = gb.steady_stills([(i, f) for i, f in enumerate([a] * 5 + moving + [b] * 5 + [b] * 5)])
        self.assertEqual(len(stills), 2)
        self.assertEqual(stills[1].t, 20)                        # the same scene held: the newest kept
        self.assertEqual(gb.thin(list(range(100)), 5), [0, 25, 50, 74, 99])

    def test_labels_and_boxes(self):
        self.assertEqual(gb.clean_label(" Jumper Wire-2 "), "jumper_wire_2")
        self.assertEqual(gb.to_pixels([0, 500, 1000, 1000], 200, 100), (0, 50, 199, 99))
        self.assertEqual(gb.to_pixels([10, 20, 1500, 40], 2000, 100), (10, 20, 1500, 40))
        steps = gb.make_steps([gb.Part("resistor", (1, 2, 3, 4))])
        self.assertEqual(steps[0]["hint"], "resistor: resistor")


if __name__ == "__main__":
    unittest.main()
