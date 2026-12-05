import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coach_assembly as c  # noqa: E402

BB = (0, 0, 720, 1280)
FRAME = np.zeros((1280, 720, 3), np.uint8)


def _advance(hits, current=1, frozen=None, appear=None):
    frozen = set() if frozen is None else set(frozen)
    appear = {} if appear is None else dict(appear)
    verdict: dict[int, str] = {}
    order_st: dict[int, str] = {}
    pos_st: dict[int, str] = {}
    ori_st: dict[int, str] = {}
    with patch.object(c, "placed_ok", return_value=True), patch.object(
        c, "orient_ok", return_value=True
    ):
        current, _ = c.advance(
            current,
            verdict,
            hits,
            BB,
            BB,
            0.22,
            frozen,
            order_st,
            pos_st,
            ori_st,
            appear,
            FRAME,
        )
    return current, frozen, order_st, appear


def test_step_verdict():
    assert c.step_verdict(1, {}, {}, {}) == "pending"
    assert c.step_verdict(1, {1: "ok"}, {1: "ok"}, {1: "ok"}) == "ok"
    assert c.step_verdict(1, {1: "ok"}, {1: "ok"}, {1: "wrong"}) == "wrong"
    assert c.step_verdict(1, {1: "wrong"}, {1: "ok"}, {1: "ok"}) == "ok"


def test_dialog_place_line_starts_with_first():
    assert c.dialog_place_line(None) == c.FIRST_PLACE
    assert c.dialog_place_line("ok") == c.NEXT_PLACE
    assert c.dialog_place_line("wrong") is None
    assert c.prompt_blink_on(0.0) is True
    assert c.prompt_blink_on(0.6) is False


def test_letterbox_matches_target_size():
    src = np.zeros((100, 200, 3), np.uint8)
    out = c.letterbox_bgr(src, (80, 40))
    assert out.shape == (40, 80, 3)


def test_place_step_follows_now_place():
    assert c.place_step(1, {}) == 1
    assert c.place_step(1, {1: "ok"}) == 2
    assert c.place_step(1, {1: "wrong"}) == 1
    assert c.place_step(2, {1: "ok", 2: "ok"}) == 3
    assert c.place_step(8, {8: "ok"}) == 8


def test_fresh_hits_drops_already_placed():
    hits = [
        c.Hit("C01_usb_uart", (0, 0, 10, 10)),
        c.Hit("C02_ic_dip8", (0, 0, 10, 10)),
    ]
    assert [h.uid for h in c.fresh_hits(hits, {1})] == ["C02_ic_dip8"]


def test_appear_order_uses_gold_step_not_vl_list():
    appear = {"C01_usb_uart": 1}
    hits = [
        c.Hit("C03_imu_breakout", (0, 0, 10, 10)),
        c.Hit("C02_ic_dip8", (0, 0, 10, 10)),
    ]
    c.note_appear_order(hits, appear)
    assert appear["C02_ic_dip8"] == 2
    assert appear["C03_imu_breakout"] == 3


def test_advance_scores_next_even_if_old_part_missing():
    hits = [c.Hit("C02_ic_dip8", c.GOLD_STEPS[1][2])]
    appear = {"C01_usb_uart": 1, "C02_ic_dip8": 2}
    current, frozen, order_st, _ = _advance(hits, current=1, frozen={1}, appear=appear)
    assert 2 in frozen
    assert order_st[2] == "ok"
    assert current == 2


def test_same_frame_holds_chip_on_first_new_step():
    hits = [
        c.Hit("C03_imu_breakout", c.GOLD_STEPS[2][2]),
        c.Hit("C02_ic_dip8", c.GOLD_STEPS[1][2]),
    ]
    appear = {"C01_usb_uart": 1}
    c.note_appear_order(c.fresh_hits(hits, {1}), appear)
    current, frozen, order_st, appear = _advance(
        hits, current=1, frozen={1}, appear=appear
    )
    assert order_st[2] == "ok"
    assert 3 not in frozen
    assert appear["C02_ic_dip8"] == 2
    assert appear["C03_imu_breakout"] == 3
    assert current == 2
    current, frozen, order_st, appear = _advance(
        hits, current=current, frozen=frozen, appear=appear
    )
    assert order_st[3] == "ok"
    assert current == 3
