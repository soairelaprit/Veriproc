# ADR-0017: Live coach shows the summary when STEP 8 is done

- **Status:** Accepted
- **Date:** 2026-09-30
- **Deciders:** Veriproc team
- **Related:** [ADR-0013](0013-assembly-summary-image.md) (summary still +
  MP4 trailer)

## Context

ADR-0013 writes `assembly_summary.jpg` after a video coach run and holds
it as the last ~2.5 s of the MP4. `--live` never ends a take on its own:
it polls `latest.jpeg` until Ctrl-C. When all eight gold STEPs were
already frozen, the overlay stayed on the STEP-8 coach frame and the
report still was only written in `finally` after interrupt.

## Decision

1. In `--live`, when `len(frozen) >= 8`, compose the **same**
   `compose_summary()` still as the video path.
2. Write it to the run dump dir as `assembly_summary.jpg` and to
   `data/processed/reports/live_assembly_summary.jpg`.
3. Letterbox that still onto `output.jpeg` (same size as the coach
   overlay) so the Pi GET `/overlay` shows the report.
4. Later polls **skip YOLO and Qwen** and keep writing that still until
   Ctrl-C.

Video mode is unchanged: summary after the loop, plus ~2.5 s on the MP4.

## Alternatives considered

- **Only write the JPEG on Ctrl-C** — the Pi never sees the report while
  the session is still up.
- **Stop the process when STEP 8 freezes** — loses a held overlay for
  the display.

## Consequences

- `scripts/coach_assembly.py` `--live` holds the report after the last
  gold STEP is scored.
- Restart `--live` after code pull so the running process has this
  branch.
