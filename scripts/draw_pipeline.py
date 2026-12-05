#!/usr/bin/env python3
"""Draw docs/spec/pipeline.png — Veriproc assembly pipeline."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "docs/spec/pipeline.png"

BG = (18, 18, 20)
INK = (240, 240, 236)
MUTED = (168, 168, 162)
GOLD = (255, 214, 10)
LINE = (90, 90, 88)
OFFLINE = (42, 92, 140)
COACH = (36, 120, 72)
MANUAL = (140, 88, 36)
YOLO = (180, 90, 30)
QWEN = (70, 78, 170)

W, H = 1600, 1180


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def box(draw, xy, fill, title, lines, tw, title_fill=INK):
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=14, fill=fill, outline=(255, 255, 255, 40), width=2)
    draw.text((x0 + 16, y0 + 12), title, font=tw, fill=title_fill)
    body = font(18)
    y = y0 + 48
    for line in lines:
        draw.text((x0 + 16, y), line, font=body, fill=INK)
        y += 24


def arrow_right(draw, a, b):
    draw.line([a, b], fill=GOLD, width=4)
    x, y = b
    draw.polygon([(x, y), (x - 14, y - 8), (x - 14, y + 8)], fill=GOLD)


def arrow_down(draw, a, b):
    draw.line([a, b], fill=GOLD, width=4)
    x, y = b
    draw.polygon([(x, y), (x - 8, y - 14), (x + 8, y - 14)], fill=GOLD)


def main() -> None:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    t_xl = font(36, True)
    t_lg = font(22, True)
    t_md = font(20, True)
    t_sm = font(16)

    d.text((48, 28), "VERIPROC ASSEMBLY PIPELINE", font=t_xl, fill=GOLD)
    d.text((48, 78), "Phone video or Pi JPEG  →  gold log  +  live coach   ·  MP4 or output.jpeg at 0.5 scale", font=t_sm, fill=MUTED)

    # shared source
    box(d, (48, 130, 280, 250), (40, 40, 44), "1. RAW VIDEO", ["data/raw/<stem>.MOV", "portrait 720×1280", "30 fps phone take"], t_md)

    # fork: offline log vs live coach
    arrow_right(d, (280, 210), (360, 210))
    d.line([(164, 130), (164, 108), (1155, 108)], fill=GOLD, width=4)
    arrow_down(d, (1155, 108), (1155, 150))

    # offline column
    d.text((360, 120), "OFFLINE LOG", font=t_lg, fill=OFFLINE)
    box(d, (360, 150, 700, 270), OFFLINE, "2. EXTRACT @ 1 fps", ["scripts/extract_frames.py", "data/processed/frames/<stem>/"], t_md)
    arrow_down(d, (530, 270), (530, 310))
    box(d, (360, 310, 700, 450), YOLO, "3. HAND FILTER (YOLO)", ["YOLOv8s-Worldv2  conf ≥ 0.05", "hand / finger / arm / glove", "--annotate first, then NO_HAND/"], t_md)
    arrow_down(d, (530, 450), (530, 490))
    box(d, (360, 490, 700, 630), MANUAL, "4. GOLD (MANUAL)", ["boxes + 830-point hole map", "assembly_steps_orient.md", "C01–C08 never renumbered"], t_md)
    arrow_down(d, (530, 630), (530, 670))
    box(d, (360, 670, 700, 810), MANUAL, "5. COMPARE (if not gold)", ["wrong-step + wrong-part counts", "juxtaposed overlay JPEG", "STEP N + unique id labels"], t_md)

    # coach column
    d.text((780, 120), "LIVE COACH", font=t_lg, fill=COACH)
    box(d, (760, 150, 1550, 250), COACH, "2. SAMPLE VIDEO  or  --source rpi", ["--source video FILE --fps 3 --iou 0.35  (hands kept)", "--source rpi polls from_pi/latest.jpeg  →  reports/output.jpeg"], t_md)
    arrow_down(d, (1155, 250), (1155, 290))

    box(d, (760, 290, 1550, 430), YOLO, "3. HAND GATE FIRST", ["Every frame: one JPEG → YOLO-World API (full still).", "Skip Qwen only if a hand box hits the last breadboard AABB.", "Hand off the board → still call Qwen. No last board → any hand skips."], t_md)
    arrow_down(d, (1155, 430), (1155, 470))

    box(d, (760, 470, 1550, 630), QWEN, "4. QWEN ONLY IF NO HAND", ["Qwen3-VL-32B  breadboard + current class  {bbox_2d, label}", "mask seated parts; freeze STEP when POSITION OK (ROT shown)", "green chrome iff ORDER + POSITION + ROTATION all OK"], t_md)
    arrow_down(d, (1155, 630), (1155, 670))

    box(d, (760, 670, 1550, 850), (48, 48, 52), "5. OUTPUT", ["video: reports/<stem>_coach_<timestamp>.mp4  H.264, half size", "live: reports/output.jpeg  (GET /overlay on :8088)", "header + chip + dialog POS/ROT + ribbon; summary after STEP 8"], t_md)

    d.text((48, 880), "LIVE PI  (Pi always starts HTTP)", font=t_lg, fill=GOLD)
    box(
        d,
        (48, 910, 1550, 1060),
        (40, 40, 44),
        "PI CAMERA  →  JARVIS  →  COACH  →  PI DISPLAY",
        [
            "rpi_sender.py  POST :8088/frame  →  from_pi/latest.jpeg  (90° CW)",
            "coach --live  YOLO then Qwen  →  output.jpeg  (Qwen board uv; summary after STEP 8)",
            "receive_from_jarvis.py  GET :8088/overlay  →  ~/from_jarvis/latest.jpeg",
            "Do not send_to_rpi.py unless home router forwards 8089 (inbound times out).",
        ],
        t_md,
    )

    d.text((48, 1088), "Hands: YOLO-World  ·  Components: Qwen3-VL-32B  ·  Gold holes/ids: manual  ·  Never 8B/7B", font=t_sm, fill=MUTED)
    d.text((48, 1118), "HF_HOME=/home/jl_fs/hf   conda env qwen2_5_vl   Jarvis 151.185.34.101:8088", font=t_sm, fill=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    im.save(OUT, "PNG")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
