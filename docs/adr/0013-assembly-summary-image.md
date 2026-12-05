# ADR-0013: End-of-run assembly summary image

- **Status:** Accepted
- **Date:** 2026-09-29
- **Deciders:** Veriproc team
- **Related:** [ADR-0005](0005-gold-log-and-compare-reports.md) (offline log
  compare), [ADR-0010](0010-coach-bar-chrome.md) (live chrome),
  [ADR-0017](0017-live-assembly-summary.md) (`--live` holds this still on
  `output.jpeg` after STEP 8)

## Context

The live coach MP4 shows one STEP at a time. After a take the builder needs
a single still that says whether the process passed, which axes failed
(POSITION / ROTATION), and which gold steps were never seen.

ADR-0005 already requires N-of-8 counts plus a gold | candidate overlay for
**manual** log compare. That image is not produced by the coach run.

## Decision

1. At the end of every `coach_assembly.py` run, write an **assembly summary**
   JPEG using the frozen POSITION / ROTATION maps.
2. Chrome matches the coach bar: Aliment logo left, yellow **VERIPROC
   ASSEMBLY ASSIST** centered, no aliment.co. Class names only (no `Cxx`).
3. **Overall:** green **ALL 8 STEPS OK** if every gold STEP is POS+ORI
   OK; red **ISSUES FOUND** if any scored POSITION or ROTATION is wrong;
   otherwise **INCOMPLETE**. Counts: fully OK / with errors / not seen.
4. **One row per gold STEP 1–8:** gold crop, two-line class name, two pills
   **POSITION** | **ROTATION** (green OK, red BAD, grey pending), and
   OK / FAIL / `--`. ORDER is not shown.
5. Paths: `reports/<stem>_coach_<stamp>/assembly_summary.jpg` and
   `reports/<stem>_coach_<stamp>_summary.jpg`.
6. The same still is **appended to the coach MP4** for about 2.5 s at the
   end (letterboxed to the video frame size) so the report is the last
   thing on screen.

## Alternatives considered

- **Reuse ADR-0005 juxtaposed gold | live board** — shows holes, not
  POSITION / ROTATION.
- **Markdown table only** — harder to scan red vs green.

## Consequences

- `scripts/coach_assembly.py` `compose_summary()` draws the still.
- Sample (IMG_2014): `data/processed/reports/IMG_2014_assembly_summary.jpg`.
- Offline IMG_2012 overlay remains ADR-0005.
