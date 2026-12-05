# ADR-0004: Chronological assembly step log

- **Status:** Accepted
- **Date:** 2026-09-26
- **Deciders:** Veriproc team

## Context

After hands are removed, we still need a human- and agent-readable story of
the build: on each clean frame, what was new, what stayed, and which holes
were used.

## Decision

Write one markdown log, `data/processed/assembly_steps.md` (not `.txt`).

- Frames are the `NO_HAND` set, sorted by time in the filename (`tXXXXX.XXs`).
- Each step records: frame index, timestamp, file name, action, **new**
  unique component + class, holes used, components still in place, board state.
- Hole names use the 830-point map (rows 1–63 top to bottom, columns A–J and rails).
- Hold frames (no new part) are still listed so the timeline has no gaps.

## Alternatives considered

- **Per-frame text files** — harder to read as one story.
- **JSON only** — better for code, worse for review; markdown is the source
  of truth for humans. A machine format can be added later.

## Consequences

- Agents should update the `.md` log when the class map or hole assignments change.
- Keep `assembly_steps.txt` out of the repo; markdown is the spec format.
