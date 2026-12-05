#!/usr/bin/env python3
"""Extract frames from a video at a fixed sampling rate."""

import argparse
import sys
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from a video at a given FPS.")
    parser.add_argument("video", type=Path, help="Path to the input video")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames to extract per second of video (default: 1)")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: data/processed/frames/<video_stem>)",
    )
    parser.add_argument("--ext", default="jpg", choices=["jpg", "png"], help="Output image format (default: jpg)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality 0-100 (default: 95)")
    return parser.parse_args()


def extract_frames(video: Path, out_dir: Path, fps: float, ext: str = "jpg", quality: int = 95) -> int:
    if fps <= 0:
        raise ValueError("--fps must be > 0")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if src_fps <= 0:
        raise RuntimeError(f"Could not read FPS from video: {video}")

    out_dir.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == "jpg" else []

    print(f"Source: {video.name} | {src_fps:.2f} fps | {total} frames | {total / src_fps:.1f}s")
    print(f"Sampling at {fps} fps -> {out_dir}")

    interval = 1.0 / fps
    next_t = 0.0
    idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / src_fps
        if t + 1e-6 >= next_t:
            name = f"{video.stem}_{saved:05d}_t{t:08.2f}s.{ext}"
            cv2.imwrite(str(out_dir / name), frame, params)
            saved += 1
            next_t += interval
        idx += 1

    cap.release()
    print(f"Saved {saved} frames")
    return saved


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 1
    out_dir = args.out or Path(__file__).resolve().parents[1] / "data" / "processed" / "frames" / args.video.stem
    extract_frames(args.video, out_dir, args.fps, args.ext, args.quality)
    return 0


if __name__ == "__main__":
    sys.exit(main())
