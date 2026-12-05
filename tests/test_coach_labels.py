"""Gold labels drive the matching: any part name works, a renamed label keeps its uid."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coach_assembly as c  # noqa: E402


def _uids(labeled, want=None):
    return {h.uid: h.box for h in c.assign_uids(labeled, want_uids=want)}


def _gold(steps):
    d = Path(tempfile.mkdtemp())
    (d / "gold.json").write_text(json.dumps({"schema": c.GOLD_SCHEMA, "name": "t", "steps": steps}))
    return d


def setup_function(_=None):
    """IMG_2011's uids and boxes with the names in their uids (the labels before the rename)."""
    c.use_gold(c.DEFAULT_GOLD)
    c.GOLD_LABELS = {uid: uid.split("_", 1)[1] for _, uid, _ in c.GOLD_STEPS}


def test_img2011_single_parts_take_largest():
    setup_function()
    small, big = (10, 10, 30, 30), (10, 10, 90, 60)
    assert _uids([("usb_uart", small), ("usb_uart", big)])["C01_usb_uart"] == big
    assert _uids([("logic level converter", big)])["C02_ic_dip8"] == big     # alias still works


def test_img2011_crystals_top_to_bottom_caps_left_to_right():
    setup_function()
    upper, lower = (300, 480, 420, 540), (300, 560, 420, 620)
    got = _uids([("crystal_oscillator", lower), ("crystal_oscillator", upper)])
    assert got["C05_crystal_oscillator"] == upper and got["C04_crystal_oscillator"] == lower
    assert _uids([("crystal_oscillator", upper), ("crystal_oscillator", lower)],
                 {"C04_crystal_oscillator"}) == {"C04_crystal_oscillator": lower}
    assert _uids([("crystal_oscillator", upper)]) == {"C04_crystal_oscillator": upper}   # earlier STEP
    left, right = (240, 280, 320, 370), (360, 300, 430, 380)
    got = _uids([("electrolytic_capacitor", right), ("electrolytic_capacitor", left)])
    assert got["C06_electrolytic_capacitor"] == left and got["C07_electrolytic_capacitor"] == right
    assert _uids([("electrolytic_capacitor", left), ("electrolytic_capacitor", right)],
                 {"C07_electrolytic_capacitor"}) == {"C07_electrolytic_capacitor": right}
    assert _uids([("electrolytic_capacitor", right)]) == {"C06_electrolytic_capacitor": right}


def test_new_part_names_are_matched():
    c.use_gold(_gold([
        {"step": 1, "uid": "C01_relay", "box": [10, 10, 60, 60], "hint": "relay: blue cube"},
        {"step": 2, "uid": "C02_led", "box": [100, 10, 120, 30]},
        {"step": 3, "uid": "C03_led", "box": [100, 200, 120, 220]},
    ]))
    try:
        assert _uids([("relay", (5, 5, 70, 70))]) == {"C01_relay": (5, 5, 70, 70)}
        got = _uids([("LED", (90, 190, 130, 230)), ("led", (90, 0, 130, 40))])
        assert got == {"C02_led": (90, 0, 130, 40), "C03_led": (90, 190, 130, 230)}
        assert "led: led" in c.detect_prompt(["led"])               # no hint: asked by its name
    finally:
        setup_function()


def test_a_renamed_label_keeps_its_uid():
    c.use_gold(_gold([
        {"step": 1, "uid": "C02_ic_dip8", "label": "level shifter", "box": [10, 10, 60, 60],
         "hint": "level_shifter: blue module"},
    ]))
    try:
        assert c.vl_class("C02_ic_dip8") == "level_shifter"
        assert _uids([("level_shifter", (5, 5, 70, 70))]) == {"C02_ic_dip8": (5, 5, 70, 70)}
        assert _uids([("ic_dip8", (5, 5, 70, 70))]) == {}             # the old name no longer
    finally:
        setup_function()
