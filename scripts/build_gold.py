#!/usr/bin/env python3
"""Make golds/<name>/ from its recording (src/veriproc/gold_build.py has the how).

    python scripts/build_gold.py --gold golds/board_v2 --qwen-api http://217.18.55.127:8091

The VMS Images screen starts this for every new image (vms/apps/veriproc/builds.py) and
again on a retry. It writes build.json as it goes; exit 0 = ready, 1 = failed (the reason
is in build.json and on stderr).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from veriproc import gold_build  # noqa: E402
from veriproc.clients.qwen_detect import DEFAULT_MODEL, make_qwen_client  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gold", required=True, help="golds/<name> folder with video.mp4 in it")
    ap.add_argument("--video", default="", help="another recording (default: video.mp4 in --gold)")
    ap.add_argument("--qwen-api", default="", help="the team's Qwen API (as the coach's --qwen-api)")
    ap.add_argument("--qwen-api-style", default="upload", choices=("upload", "chat"))
    ap.add_argument("--qwen-url", default="", help="a /v1/detect server instead")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--every", type=float, default=gold_build.EVERY_S, help="seconds between frames looked at")
    args = ap.parse_args(argv)

    folder = Path(args.gold).resolve()
    if not folder.is_dir():
        print(f"no such folder: {folder}", file=sys.stderr, flush=True)
        return 2
    try:
        gold_build.write_status(folder, "building", 0, "Starting")
        client = make_qwen_client(url=args.qwen_url or None, model_id=args.model,
                                  api_url=args.qwen_api or None, api_style=args.qwen_api_style)
        meta = gold_build.build(folder, client, model=args.model,
                                video=Path(args.video) if args.video else None, every_s=args.every)
    except gold_build.BuildError as exc:
        gold_build.write_status(folder, "failed", 0, str(exc))
        print(f"gold {folder.name} failed: {exc}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:  # anything else is still a failed build, never a stuck "building"
        gold_build.write_status(folder, "failed", 0, f"{type(exc).__name__}: {exc}")
        print(f"gold {folder.name} failed: {exc!r}", file=sys.stderr, flush=True)
        raise
    print(f"gold {folder.name}: {len(meta['steps'])} steps -> {folder / gold_build.GOLD_FILE}", flush=True)
    for s in meta["steps"]:
        print(f"  STEP {s['step']}  {s['uid']}  box={s['box']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
