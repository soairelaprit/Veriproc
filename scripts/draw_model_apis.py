#!/usr/bin/env python3
"""Draw docs/spec/model_apis.png — YOLO and Qwen as separate one-image JSON APIs."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "docs/spec/model_apis.png"

BG = (18, 18, 20)
INK = (240, 240, 236)
MUTED = (168, 168, 162)
GOLD = (255, 214, 10)
COACH = (36, 120, 72)
YOLO = (180, 90, 30)
QWEN = (70, 78, 170)
JSON = (48, 48, 52)
SKIP = (110, 50, 50)

W, H = 1680, 1120


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def rbox(draw, xy, fill, title, lines, tw, title_fill=INK):
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=14, fill=fill, outline=(255, 255, 255, 40), width=2)
    draw.text((x0 + 16, y0 + 12), title, font=tw, fill=title_fill)
    body = font(17)
    y = y0 + 48
    for line in lines:
        draw.text((x0 + 16, y), line, font=body, fill=INK)
        y += 23


def arrow(draw, a, b):
    draw.line([a, b], fill=GOLD, width=4)
    x, y = b
    dx, dy = x - a[0], y - a[1]
    if abs(dy) >= abs(dx):
        draw.polygon([(x, y), (x - 8, y - 14), (x + 8, y - 14)], fill=GOLD)
    else:
        draw.polygon([(x, y), (x - 14, y - 8), (x - 14, y + 8)], fill=GOLD)


def main() -> None:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    t_xl = font(34, True)
    t_md = font(19, True)
    t_sm = font(16)
    t_xs = font(14)

    d.text((48, 24), "VERIPROC MODEL APIS", font=t_xl, fill=GOLD)
    d.text(
        (48, 72),
        "Coach sends one JPEG per call and continues from JSON. YOLO-World and Qwen3-VL-32B are separate services.",
        font=t_sm,
        fill=MUTED,
    )

    rbox(
        d,
        (48, 120, 520, 280),
        (40, 40, 44),
        "1. LIVE FRAME",
        [
            "Sample video at --fps (hands kept)",
            "Portrait 720×1280 BGR → JPEG",
            "Coach does not run the weights itself",
        ],
        t_md,
    )
    arrow(d, (284, 280), (284, 318))

    rbox(
        d,
        (48, 322, 520, 560),
        COACH,
        "2. COACH ORCHESTRATOR",
        [
            "scripts/coach_assembly.py",
            "encode JPEG  →  POST JSON",
            "map labels → C01–C08 (local)",
            "freeze on POSITION OK (local)",
            "overlay, ribbon, summary.jpg",
        ],
        t_md,
    )

    d.line([(520, 390), (620, 390)], fill=GOLD, width=4)
    arrow(d, (620, 390), (660, 390))
    d.text((528, 352), "POST /v1/hand", font=t_xs, fill=GOLD)
    d.text((528, 398), '{image_jpeg_b64, conf}', font=t_xs, fill=MUTED)

    rbox(
        d,
        (660, 322, 1630, 500),
        YOLO,
        "YOLO-WORLD HAND API",
        [
            "Separate process / GPU later. Default today: LocalYoloHandClient (same JSON in-process).",
            "POST /v1/hand   one JPEG. Classes: hand / finger / wrist / arm / glove / person. conf ≥ 0.05.",
            "Returns  {hand: bool, score: float, boxes: [{xyxy, label, conf}]}",
            "HTTP: --yolo-url http://host:8101",
        ],
        t_md,
    )

    d.line([(1145, 500), (1145, 545)], fill=GOLD, width=4)
    d.text((1160, 508), "JSON  {hand, score, boxes}", font=t_xs, fill=GOLD)

    rbox(
        d,
        (660, 548, 1108, 730),
        SKIP,
        "IF HAND ON LAST BOARD",
        [
            "Keep the frame in the MP4",
            "No Qwen if box hits last board AABB",
            "Frozen STEP scores stay frozen",
        ],
        t_md,
    )
    rbox(
        d,
        (1140, 548, 1630, 730),
        QWEN,
        "ELSE  →  QWEN API",
        [
            "POST /v1/detect  (hand off board OK)",
            "prompt: breadboard + current class",
            "Qwen3-VL-32B  (never 8B/7B)",
        ],
        t_md,
    )

    d.line([(1370, 730), (1370, 768)], fill=GOLD, width=4)
    d.text((1160, 736), "POST /v1/detect  {image_jpeg_b64}", font=t_xs, fill=GOLD)
    arrow(d, (1370, 768), (1370, 798))

    rbox(
        d,
        (660, 800, 1630, 980),
        QWEN,
        "QWEN3-VL-32B DETECT API",
        [
            "Separate process / GPU later. Default today: LocalQwenDetectClient (same JSON in-process).",
            "Returns  {detections: [{bbox_2d, label}, ...]}  including label \"breadboard\".",
            "bbox_2d 0–1000. Prompt: breadboard + current STEP class. Empty board → [] or board only.",
            "HTTP: --qwen-url http://host:8102     Coach maps JSON → gold uids + board pose.",
        ],
        t_md,
    )

    arrow(d, (660, 890), (520, 890))
    d.line([(520, 890), (520, 560)], fill=GOLD, width=4)
    d.text((528, 860), "JSON detections", font=t_xs, fill=GOLD)
    d.text((528, 880), "continue overlay", font=t_xs, fill=MUTED)

    d.text(
        (48, 1008),
        "Contracts: veriproc.yolo.hand.v1  and  veriproc.qwen.detect.v1    ·    src/veriproc/clients/",
        font=t_sm,
        fill=MUTED,
    )
    d.text(
        (48, 1040),
        "Local*Client = in-process, same JPEG/JSON. Http*Client = POST to --yolo-url / --qwen-url. Never YOLO for components.",
        font=t_sm,
        fill=MUTED,
    )
    d.text((48, 1072), "ADR-0014 / 0016 / 0018   HF_HOME=/home/jl_fs/hf   conda env qwen2_5_vl", font=t_sm, fill=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    im.save(OUT, "PNG")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
