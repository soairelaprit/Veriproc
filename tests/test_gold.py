"""golds/<name>/gold.json: the coach's gold comes from a folder, IMG_2011 is unchanged."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coach_assembly as c  # noqa: E402

GOLD_GLOBALS = ("GOLD_NAME", "GOLD_FRAME", "GOLD_ANNOT", "GOLD_ORIENT", "GOLD_NORM",
                "GOLD_STEPS", "GOLD_UIDS", "GOLD_STEP_BY_UID", "GOLD_TITLES", "GOLD_QR")


def write_gold(folder: Path, steps, **extra) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"schema": c.GOLD_SCHEMA, "name": folder.name, "steps": steps, **extra}
    (folder / "gold.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


class GoldTest(unittest.TestCase):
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
        self.tmp = Path(tmp.name)

    def test_the_first_board_folder_matches_the_old_constants(self):
        old_steps = list(c.GOLD_STEPS)
        gold = c.use_gold(c.DEFAULT_GOLD)
        self.assertEqual(gold["name"], "IMG_2011")
        self.assertEqual(c.GOLD_STEPS, old_steps)           # same uids, same boxes
        # the parts were renamed in gold.json (2026-12-04): same uids, new labels, hints and titles
        self.assertEqual(c.vl_class("C01_usb_uart"), "hx711_module")
        self.assertEqual(c.vl_class("C04_crystal_oscillator"), "lc_filter_module")
        self.assertIn("lc_filter_module", c.CLASS_HINTS)
        self.assertEqual(c.CLASS_MIN["10_uf_25v_capacitor"], c.CLASS_MIN["header_pin"])
        self.assertEqual(c.pretty_class("C02_ic_dip8"), "LOGIC LEVEL CONVERTER")
        self.assertEqual(c.pretty_class("C04_crystal_oscillator"), "LC FILTER MODULE")

    def test_a_new_gold_replaces_steps_names_and_hints(self):
        folder = write_gold(self.tmp / "board_v2", [
            {"step": 2, "uid": "C02_relay", "box": [50, 60, 70, 80], "hint": "relay: blue cube"},
            {"step": 1, "uid": "C01_buzzer", "box": [10, 20, 30, 40], "title": "BEEPER"},
        ])
        c.use_gold(folder)
        self.assertEqual(c.GOLD_NAME, "board_v2")
        self.assertEqual(c.GOLD_STEPS, [(1, "C01_buzzer", (10, 20, 30, 40)), (2, "C02_relay", (50, 60, 70, 80))])
        self.assertEqual(c.GOLD_STEP_BY_UID, {"C01_buzzer": 1, "C02_relay": 2})
        self.assertEqual(c.pretty_class("C01_buzzer"), "BEEPER")
        self.assertEqual(c.pretty_class("C02_relay"), "RELAY")
        self.assertEqual(c.CLASS_HINTS["relay"], "relay: blue cube")
        self.assertIn("relay: blue cube", c.detect_prompt(["relay"]))
        self.assertEqual(c.GOLD_FRAME, folder / "gold.jpg")
        self.assertEqual(c.GOLD_NORM, folder / "gold_board_norm.json")

    def test_photos_fall_back_to_the_legacy_paths_only_if_those_exist(self):
        legacy = "data/processed/NO_HAND/nowhere.jpg"
        folder = write_gold(self.tmp / "g", [{"step": 1, "uid": "C01_x", "box": [0, 0, 9, 9]}],
                            legacy={"frame": legacy})
        self.assertEqual(c.load_gold(folder)["frame"], folder / "gold.jpg")
        real = Path(__file__).relative_to(ROOT)             # any file that exists under ROOT
        write_gold(folder, [{"step": 1, "uid": "C01_x", "box": [0, 0, 9, 9]}], legacy={"frame": str(real)})
        self.assertEqual(c.load_gold(folder)["frame"], ROOT / real)

    def test_an_unusable_gold_is_refused(self):
        bad = {
            "no file": None,
            "no steps": [],
            "no label in uid": [{"step": 1, "uid": "C01", "box": [0, 0, 1, 1]}],
            "short box": [{"step": 1, "uid": "C01_a", "box": [0, 0, 1]}],
            "same uid twice": [{"step": 1, "uid": "C01_a", "box": [0, 0, 1, 1]},
                               {"step": 2, "uid": "C01_a", "box": [0, 0, 1, 1]}],
        }
        for why, steps in bad.items():
            folder = self.tmp / why.replace(" ", "_")
            if steps is not None:
                write_gold(folder, steps)
            with self.subTest(why), self.assertRaises(ValueError):
                c.load_gold(folder)

    def test_the_default_gold_is_the_first_board(self):
        with patch.object(sys, "argv", ["coach_assembly.py", "--live"]):
            self.assertEqual(c.parse_args().gold, ROOT / "golds" / "IMG_2011")
        with patch.object(sys, "argv", ["coach_assembly.py", "--live", "--gold", "golds/board_v2"]):
            self.assertEqual(c.parse_args().gold, Path("golds/board_v2"))


if __name__ == "__main__":
    unittest.main()
