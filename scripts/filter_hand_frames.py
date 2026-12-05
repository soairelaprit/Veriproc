#!/usr/bin/env python3
"""Remove frames that show any human hand or body part.

Default gate is YOLOv8s-Worldv2 (see scripts/hand_yolo.py). `--backend qwen`
uses Qwen3-VL-32B yes/no logits (the old path).

Frames judged to contain hands are moved to a separate folder (or deleted with
--delete). A CSV report with the score for every frame is always written.

With --annotate, nothing is moved: labeled copies (HAND / NO HAND + score) are
written to a separate folder for visual inspection.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from veriproc.clients.schemas import HandRequest
from veriproc.clients.yolo_hand import HAND_YOLO_CONF, make_yolo_client

DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PROMPT = (
    "Look carefully at the whole image, including the edges and corners. "
    "Is any part of a human body visible, such as a hand, finger, palm, wrist, arm, "
    "or skin, even if it is only partially visible, blurred, or gloved? "
    "Answer with a single word: yes or no."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter out frames containing human hands/body parts.")
    p.add_argument("frames_dir", type=Path, help="Folder with extracted frames")
    p.add_argument("--backend",
        choices=("yolo", "qwen"),
        default="yolo",
        help="Hand gate: YOLO-World (default) or Qwen3-VL-32B yes/no logits",
    )
    p.add_argument(
        "--yolo-url",
        default=None,
        help="YOLO hand API base URL (POST /v1/hand). Local YOLO-World if omitted.",
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Qwen model id if --backend qwen (default: {DEFAULT_MODEL})")
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Flag hand if score >= threshold (YOLO default 0.05, Qwen default 0.5)",
    )
    p.add_argument("--batch-size", type=int, default=8, help="Images per Qwen forward pass (default: 8)")
    p.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="Max pixels per image fed to Qwen")
    p.add_argument(
        "--rejected-dir",
        type=Path,
        default=None,
        help="Where to move frames with hands (default: <frames_dir>_with_hands)",
    )
    p.add_argument("--report", type=Path, default=None, help="CSV report path (default: <frames_dir>_hand_report.csv)")
    p.add_argument(
        "--annotate",
        action="store_true",
        help="Write labeled copies for inspection instead of moving/deleting (implies --dry-run)",
    )
    p.add_argument(
        "--annotate-dir",
        type=Path,
        default=None,
        help="Where to write labeled copies (default: <frames_dir>_labeled)",
    )
    p.add_argument("--dry-run", action="store_true", help="Only score and write the report; do not move/delete files")
    p.add_argument("--delete", action="store_true", help="Permanently delete frames with hands instead of moving them")
    return p.parse_args()


def load_model(model_id: str, max_pixels: int):
    import os

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cache = Path("/home/jl_fs/hf")
    os.environ.setdefault("HF_HOME", str(cache))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        cache_dir=str(cache),
    ).eval()
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=256 * 28 * 28, max_pixels=max_pixels, cache_dir=str(cache)
    )
    processor.tokenizer.padding_side = "left"
    return model, processor


def answer_token_ids(tokenizer, words):
    ids = set()
    for w in words:
        for variant in (w, w.capitalize(), " " + w, " " + w.capitalize()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
    return sorted(ids)


def score_batch(model, processor, paths, yes_ids, no_ids):
    """Return P(yes) for each image in the batch."""
    import torch
    from PIL import Image

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [Image.open(p).convert("RGB") for p in paths]

    inputs = processor(text=[text] * len(images), images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**inputs).logits[:, -1, :].float()

    yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
    no = torch.logsumexp(logits[:, no_ids], dim=-1)
    return torch.sigmoid(yes - no).tolist()


def annotate(src: Path, dst: Path, p_yes: float, has_hand: bool) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, size=max(24, img.width // 9))
    label = f"{'HAND' if has_hand else 'NO HAND'}  {p_yes:.2f}"
    color = (220, 20, 20) if has_hand else (20, 170, 40)

    pad = img.width // 40
    x0, y0, x1, y1 = draw.textbbox((pad, pad), label, font=font, stroke_width=3)
    draw.rectangle((0, 0, img.width, y1 + pad), fill=color)
    draw.text((pad, pad), label, font=font, fill="white", stroke_width=3, stroke_fill="black")
    img.save(dst, quality=95)


def main() -> int:
    args = parse_args()
    frames_dir = args.frames_dir.resolve()
    if not frames_dir.is_dir():
        print(f"Folder not found: {frames_dir}", file=sys.stderr)
        return 1

    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        print(f"No images in {frames_dir}", file=sys.stderr)
        return 1

    rejected_dir = args.rejected_dir or frames_dir.with_name(frames_dir.name + "_with_hands")
    report_path = args.report or frames_dir.with_name(frames_dir.name + "_hand_report.csv")

    print(f"Loading {args.backend} hand gate ...")
    results = []
    if args.backend == "yolo":
        if args.threshold is None:
            args.threshold = HAND_YOLO_CONF
        gate = make_yolo_client(url=args.yolo_url, conf=args.threshold)
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"Could not read {path}", file=sys.stderr)
                return 1
            resp = gate.infer(HandRequest.from_bgr(frame, conf=args.threshold))
            p_yes = resp.score
            has_hand = resp.hand
            results.append((path, p_yes, has_hand))
            print(
                f"[{len(results):>4}/{len(paths)}] {path.name}  P(hand)={p_yes:.3f}  "
                f"{'REMOVE' if has_hand else 'keep'}"
            )
    else:
        if args.threshold is None:
            args.threshold = 0.5
        model, processor = load_model(args.model, args.max_pixels)
        yes_ids = answer_token_ids(processor.tokenizer, ["yes"])
        no_ids = answer_token_ids(processor.tokenizer, ["no"])
        for i in range(0, len(paths), args.batch_size):
            batch = paths[i : i + args.batch_size]
            for path, p_yes in zip(batch, score_batch(model, processor, batch, yes_ids, no_ids)):
                has_hand = p_yes >= args.threshold
                results.append((path, p_yes, has_hand))
                print(
                    f"[{len(results):>4}/{len(paths)}] {path.name}  P(hand)={p_yes:.3f}  "
                    f"{'REMOVE' if has_hand else 'keep'}"
                )

    with open(report_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "p_hand", "has_hand"])
        for path, p_yes, has_hand in results:
            writer.writerow([path.name, f"{p_yes:.4f}", int(has_hand)])

    flagged = [path for path, _, has_hand in results if has_hand]
    if args.annotate:
        args.dry_run = True
        annotate_dir = args.annotate_dir or frames_dir.with_name(frames_dir.name + "_labeled")
        annotate_dir.mkdir(parents=True, exist_ok=True)
        for path, p_yes, has_hand in results:
            name = f"HAND_{path.name}" if has_hand else path.name
            annotate(path, annotate_dir / name, p_yes, has_hand)
        print(f"Labeled copies: {annotate_dir}")

    if not args.dry_run:
        if not args.delete:
            rejected_dir.mkdir(parents=True, exist_ok=True)
        for path in flagged:
            if args.delete:
                path.unlink()
            else:
                shutil.move(str(path), rejected_dir / path.name)

    action = "would remove" if args.dry_run else ("deleted" if args.delete else f"moved to {rejected_dir}")
    print(f"\n{len(flagged)}/{len(paths)} frames with hands ({action}); {len(paths) - len(flagged)} kept.")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
