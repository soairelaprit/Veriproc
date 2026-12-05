"""Scan-before-place: reel label codes, teach into gold.json, then check every run."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coach_assembly as c  # noqa: E402
from veriproc.utils import qr_label  # noqa: E402
from veriproc.utils.qr_label import label_key, parse_fields  # noqa: E402

GOLD_GLOBALS = ("GOLD_NAME", "GOLD_FRAME", "GOLD_ANNOT", "GOLD_ORIENT", "GOLD_NORM",
                "GOLD_STEPS", "GOLD_UIDS", "GOLD_STEP_BY_UID", "GOLD_TITLES", "GOLD_QR")

ECIA = "[)>\x1e06\x1dP497-6063-ND\x1d1PSTM32F103C8T6\x1dK\x1d1K75952381\x1d10D2425\x1d1TLOT88\x1dQ100\x1e\x04"
LCSC = "{pbn:PICK2412,on:SO2412,pc:C8734,pm:STM32F103C8T6,qty:100,mc:,cc:1,pdi:12,hp:0,wc:JS}"


class FakeReader:
    backend = "fake"

    def __init__(self):
        self.texts = []

    def read(self, frame):
        return list(self.texts)


class LabelKeyTest(unittest.TestCase):
    def test_ecia_label_gives_the_manufacturer_part_number(self):
        self.assertEqual(label_key(ECIA), "STM32F103C8T6")
        fields = parse_fields(ECIA)
        self.assertEqual(fields["P"], "497-6063-ND")
        self.assertEqual(fields["1T"], "LOT88")
        self.assertEqual(fields["Q"], "100")

    def test_zxing_control_pictures_and_angle_brackets_read_the_same(self):
        pictures = ECIA.replace("\x1d", "␝").replace("\x1e", "␞").replace("\x04", "␄")
        brackets = ECIA.replace("\x1d", "<GS>").replace("\x1e", "<RS>").replace("\x04", "<EOT>")
        self.assertEqual(label_key(pictures), "STM32F103C8T6")
        self.assertEqual(label_key(brackets), "STM32F103C8T6")

    def test_a_new_reel_of_the_same_part_has_the_same_key(self):
        other_reel = ECIA.replace("LOT88", "LOT91").replace("Q100", "Q2500").replace("10D2425", "10D2501")
        self.assertEqual(label_key(other_reel), label_key(ECIA))

    def test_lcsc_and_plain_labels(self):
        self.assertEqual(label_key(LCSC), "STM32F103C8T6")
        self.assertEqual(label_key("  img_2011-s3 \n"), "IMG_2011-S3")
        self.assertEqual(label_key(""), "")

    def test_without_1p_the_customer_part_number_is_used(self):
        self.assertEqual(label_key("[)>\x1e06\x1dPABC-123\x1dQ5\x1e\x04"), "ABC-123")


@unittest.skipUnless(qr_label._HAVE_ZXING, "zxing-cpp not importable (Libs/qr_lib not on sys.path)")
class ZxingTest(unittest.TestCase):
    def test_a_datamatrix_reel_label_decodes_to_its_key(self):
        import cv2
        import zxingcpp
        for fmt in (zxingcpp.BarcodeFormat.QRCode, zxingcpp.BarcodeFormat.DataMatrix):
            code = np.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(ECIA, fmt), scale=5))
            frame = np.full((600, 800, 3), 140, np.uint8)
            frame[100:100 + code.shape[0], 200:200 + code.shape[1]] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
            texts = qr_label.LabelReader().read(frame)
            with self.subTest(str(fmt)):
                self.assertEqual([label_key(t) for t in texts], ["STM32F103C8T6"])


    def test_a_1d_barcode_reads_level_and_tilted(self):
        import cv2
        import zxingcpp
        code = np.array(zxingcpp.write_barcode_to_image(
            zxingcpp.create_barcode("5201314255000", zxingcpp.BarcodeFormat.EAN13), scale=3))
        for angle in (0, 45):                     # 45: zxing alone misses it, OpenCV reads it
            frame = np.full((960, 1280), 170, np.uint8)
            y, x = (960 - code.shape[0]) // 2, (1280 - code.shape[1]) // 2
            frame[y:y + code.shape[0], x:x + code.shape[1]] = code
            frame = cv2.warpAffine(frame, cv2.getRotationMatrix2D((640, 480), angle, 1.0), (1280, 960),
                                   borderValue=170)
            with self.subTest(angle=angle):
                self.assertEqual(qr_label.LabelReader().read(frame), ["5201314255000"])

    def test_a_2d_code_wins_over_the_barcodes_beside_it(self):
        import zxingcpp
        frame = np.full((960, 1280), 150, np.uint8)
        dm = np.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(ECIA, zxingcpp.BarcodeFormat.DataMatrix), scale=5))
        lot = np.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode("LOT12345", zxingcpp.BarcodeFormat.Code128), scale=2))
        frame[100:100 + dm.shape[0], 100:100 + dm.shape[1]] = dm
        frame[600:600 + lot.shape[0], 300:300 + lot.shape[1]] = lot
        self.assertEqual([label_key(t) for t in qr_label.LabelReader().read(frame)], ["STM32F103C8T6"])


class GoldQrTest(unittest.TestCase):
    def setUp(self):
        saved = {name: getattr(c, name) for name in GOLD_GLOBALS}
        hints = dict(c.CLASS_HINTS)

        def restore():
            for name, value in saved.items():
                setattr(c, name, value)
            c.CLASS_HINTS.clear()
            c.CLASS_HINTS.update(hints)

        self.addCleanup(restore)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "pcb1"
        self.folder.mkdir()
        self.write([
            {"step": 1, "uid": "C01_r1", "box": [0, 0, 9, 9]},
            {"step": 2, "uid": "C02_u2", "box": [10, 0, 19, 9], "qr": True},
            {"step": 3, "uid": "C03_c1", "box": [20, 0, 29, 9]},
            {"step": 4, "uid": "C04_u2", "box": [30, 0, 39, 9], "qr": True},
        ])
        self.reader = FakeReader()
        self.frame = np.zeros((40, 60, 3), np.uint8)

    def write(self, steps):
        meta = {"schema": c.GOLD_SCHEMA, "name": "pcb1", "steps": steps}
        (self.folder / "gold.json").write_text(json.dumps(meta), encoding="utf-8")
        c.use_gold(self.folder)

    def gate(self):
        return c.QrGate(self.reader)

    def scan(self, gate, step, *texts, now=0.0):
        self.reader.texts = list(texts)
        return gate.check(step, self.frame, now)

    def teach(self, uid, key):
        """What the VMS QR setup writes when it reads a label."""
        meta = json.loads((self.folder / "gold.json").read_text())
        for item in meta["steps"]:
            if item["uid"] == uid:
                item["qr"] = {"key": key, "text": "...", "taught": "2026-12-03T10:00:00"}
        (self.folder / "gold.json").write_text(json.dumps(meta), encoding="utf-8")
        c.use_gold(self.folder)

    def test_qr_field_values(self):
        self.assertEqual(c.GOLD_QR, {"C02_u2": "", "C04_u2": ""})
        self.assertIsNone(c.gold_qr_key(None))
        self.assertIsNone(c.gold_qr_key(False))
        self.assertEqual(c.gold_qr_key(True), "")
        self.assertEqual(c.gold_qr_key("abc"), "ABC")
        self.assertEqual(c.gold_qr_key({"key": "stm32", "text": "..."}), "STM32")
        self.assertIsNone(c.gold_qr_key({"key": "stm32", "on": False}))     # QR OFF, code kept: no scan
        with self.assertRaises(ValueError):
            c.gold_qr_key(7)

    def test_only_steps_with_a_code_are_gated(self):
        self.assertEqual([s for s in range(0, 6) if self.gate().needs(s)], [])   # nothing scanned yet
        self.teach("C02_u2", "STM32F103C8T6")
        self.assertEqual([s for s in range(0, 6) if self.gate().needs(s)], [2])

    def test_the_label_is_checked(self):
        self.teach("C02_u2", "STM32F103C8T6")
        self.teach("C04_u2", "STM32F103RBT6")
        gate = self.gate()
        self.assertFalse(self.scan(gate, 2))
        self.assertIn("SCAN QR", gate.view(0.0)["title"])

        rbt6 = ECIA.replace("STM32F103C8T6", "STM32F103RBT6")
        self.assertFalse(self.scan(gate, 2, rbt6, now=1.0))
        popup = gate.view(1.0)
        self.assertIn("WRONG PART", popup["title"])
        self.assertIn("STEP 4 part", " ".join(popup["lines"]))
        self.assertFalse(self.scan(gate, 2, now=2.0))           # label gone: the warning stays a while
        self.assertIn("WRONG PART", gate.view(2.0)["title"])
        self.assertFalse(self.scan(gate, 2, now=1.0 + c.QR_BAD_HOLD_S + 0.1))
        self.assertIn("SCAN QR", gate.view(5.0)["title"])

        self.assertFalse(self.scan(gate, 2, "something else"))
        self.assertIn("Not the part", " ".join(gate.view(0.0)["lines"]))
        self.assertFalse(self.scan(gate, 2, ECIA, rbt6))         # two labels in view
        self.assertIn("show one label", gate.view(0.0)["lines"][0])

        other_reel = ECIA.replace("LOT88", "LOT99")
        self.assertTrue(self.scan(gate, 2, other_reel, now=10.0))  # same part, new reel
        self.assertFalse(gate.needs(2))
        self.assertIn("OK  STEP 2", gate.view(10.5)["title"])
        self.assertIsNone(gate.view(10.0 + c.QR_OK_HOLD_S + 0.1))
        self.assertEqual(gate.scans[0]["key"], "STM32F103C8T6")
        gate.reset()
        self.assertTrue(gate.needs(2))
        self.assertEqual(gate.scans, [])

    def test_popup_draws_in_place(self):
        img = np.zeros((300, 500, 3), np.uint8)
        out = c.draw_qr_popup(img, {"title": "SCAN QR  -  STEP 3: U2", "lines": ["a", "b"],
                                    "color": c.QR_WAIT_BGR})
        self.assertIs(out, img)
        self.assertGreater(int(img.sum()), 0)
        blank = np.zeros((10, 10, 3), np.uint8)
        c.draw_qr_popup(blank, None)
        self.assertEqual(int(blank.sum()), 0)


    # ---------------------------------------------------------------- the VMS scans it
    def test_on_the_vms_the_step_is_asked_and_the_answer_unlocks_it(self):
        self.teach("C02_u2", "STM32F103C8T6")
        self.teach("C04_u2", "STM32F103RBT6")
        folder = Path(self.folder)
        gate = c.QrGate(self.reader, folder / "qr_request.json", folder / "qr_result.json")
        self.assertTrue(gate.handoff)
        self.assertFalse(gate.check_handoff(2, 0.0))
        asked = json.loads((folder / "qr_request.json").read_text())
        self.assertEqual((asked["step"], asked["uid"], asked["key"]), (2, "C02_u2", "STM32F103C8T6"))
        self.assertEqual(asked["others"], {"STM32F103RBT6": 4})
        self.assertIn("VMS screen", " ".join(gate.view(0.0)["lines"]))
        (folder / "qr_result.json").write_text(json.dumps({"step": 4, "key": "STM32F103RBT6", "ok": True}))
        self.assertFalse(gate.check_handoff(2, 1.0))                  # another step's answer: no
        (folder / "qr_result.json").write_text(json.dumps({"step": 2, "key": "stm32f103c8t6", "ok": True,
                                                           "text": ECIA}))
        self.assertTrue(gate.check_handoff(2, 2.0))
        self.assertIn(2, gate.passed)
        self.assertEqual(gate.scans[-1]["key"], "STM32F103C8T6")
        self.assertFalse((folder / "qr_request.json").exists())       # taken: both files go
        self.assertFalse((folder / "qr_result.json").exists())
        self.assertFalse(gate.needs(2))

    def test_reset_withdraws_the_question(self):
        self.teach("C02_u2", "STM32F103C8T6")
        folder = Path(self.folder)
        gate = c.QrGate(self.reader, folder / "qr_request.json", folder / "qr_result.json")
        gate.check_handoff(2, 0.0)
        gate.reset()
        self.assertFalse((folder / "qr_request.json").exists())

    def test_the_answer_file_wakes_the_frame_poll(self):
        import threading
        import time as _time
        import cv2
        folder = Path(self.folder)
        still, answer = folder / "latest.jpeg", folder / "qr_result.json"
        cv2.imwrite(str(still), np.zeros((8, 8, 3), np.uint8))
        frames = c.poll_live_jpeg(still, 50.0, wake_path=answer)
        next(frames)                                                  # the first still
        got = []
        thread = threading.Thread(target=lambda: got.append(next(frames)), daemon=True)
        thread.start()
        _time.sleep(0.2)
        self.assertEqual(got, [])                                     # no new still: waits
        answer.write_text("{}")
        thread.join(2.0)
        self.assertEqual(len(got), 1)                                 # the answer wakes it


if __name__ == "__main__":
    unittest.main()
