# ADR-0020: Coach CLI (source, IoU, reset, models)

- **Status:** Accepted
- **Date:** 2026-10-01
- **Deciders:** Veriproc team
- **Related:** [ADR-0014](0014-model-json-apis.md),
  [ADR-0018](0018-position-gate-mask-placed.md),
  [ADR-0019](0019-hand-on-board-skip-qwen.md)
- **CLI table:** [docs/spec/coach_cli.md](../spec/coach_cli.md)

## Context

The same overlay and scoring must run on Pi stills or a `.MOV`. POSITION is
IoU of the gold component box vs the Qwen box. Operators need to change
`--iou` and `--model` without editing code, and restart STEP 1 without
reloading 32B/8B.

## Decision

1. **`--source rpi` | `--source video <file>`.** Same YOLO → Qwen → overlay.
   `--live` is an alias of `--source rpi`. Video writes
   `reports/<stem>_coach_<timestamp>/` (MP4 + stills). RPi writes
   `reports/output.jpeg` (no MP4).
2. **`--iou` (default 0.8)** is the only POSITION gate. Pass **0.35** for a
   practical hole match (0.05 was too loose; 0.8 is often too tight).
3. **`--model`** defaults to `Qwen/Qwen3-VL-32B-Instruct`. 8B is allowed
   only when the user passes `--model Qwen/Qwen3-VL-8B-Instruct` (now
   cached under `HF_HOME=/home/jl_fs/hf`).
4. **Reset without reload (RPi / `--live`):** press **`r`** in the coach
   terminal, or POST the web button on `--reset-port` (default 8090). If
   that port is in use, skip the web server and keep going. `--reset-port 0`
   disables it.

## Alternatives considered

- **Separate scripts for Pi vs video** — doubles overlay/scoring drift.
- **Hard-code IoU** — operators could not tune gold vs Qwen box tightness.
- **Kill the process to reset STEPs** — reloads 32B/8B.

## Consequences

- `scripts/coach_assembly.py` `resolve_frame_source()`, `placed_ok()`,
  `start_reset_key_listener()`.
- Full flag list: [docs/spec/coach_cli.md](../spec/coach_cli.md).
