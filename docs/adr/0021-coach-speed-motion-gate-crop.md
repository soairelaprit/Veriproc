# ADR-0021: Faster coach - motion gate, looser POSITION, crop around the STEP

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** Veriproc team
- **Related:** [ADR-0018](0018-position-gate-mask-placed.md),
  [ADR-0019](0019-hand-on-board-skip-qwen.md),
  [ADR-0020](0020-coach-cli-source-iou-reset.md)
- **CLI table:** [docs/spec/coach_cli.md](../spec/coach_cli.md)

## Context

On the VMS (Pi, remote Qwen3-VL-8B-FP8 API) a STEP took many seconds to pass. Measured
2026-12-04: about 8-9 s per frame. Each frame made a Qwen hand yes/no call (0.9-3.3 s) and then a
detect call (6-9 s; the server decodes about 10 tokens/s). In live run `135810`, 190 of 364
frames found the part but failed POSITION at IoU 0.8: Qwen's box drifts a few pixels, which is
most of a small part's box. Every wasted frame cost another 8 s. The network is not the problem
(well under 0.1 s).

## Decision

1. **`--hand-backend motion`** (the VMS default). There is no hand call. Two stills about
   0.3 s apart are compared on the board: a 1/4-size grey copy, blurred, with specks removed.
   - A lot of change means a hand is moving, so the coach waits.
   - Qwen is asked only when the board is still **and** differs from the still it was last
     asked about. An unchanged board is asked again after 8 s.
   - So the coach is free the moment the hand leaves, instead of busy with a call on an old
     picture.
2. **POSITION** passes on either test:
   - IoU of at least `--iou`, whose default is now **0.5**, not 0.8.
   - The centre within `--center-tol` (0.3) × the gold box's **short** side, with an area
     ratio of 0.4-2.5. A part one breadboard row off still fails.
3. **`--crop`** (default on). Once the board pose is known, only the area around the current
   STEP's gold box is sent: the box plus its long side on every side, at least 96 px.
   - The crop is enlarged to 512 px if smaller, and the prompt asks for no breadboard.
   - Boxes with the same label in a crop are joined into one. Qwen splits a crystal module
     into its two ends.
   - A crop that does not pass the STEP makes the next call use the whole frame, as does a
     board pose older than 30 s.

## Alternatives considered

- **Keep the Qwen hand call.** It costs 1-3 s on every frame, for a question the stills
  answer locally.
- **IoU 0.35 only.** That is loose on big parts and still strict on small ones; the centre
  test scales with the part.
- **Always crop.** If the board moves or the part is further off, the crop never sees it. The
  whole-frame fallback fixes both.

## Consequences

- Crop calls averaged about 6.0 s against 7.4 s for the whole frame on the same gold photo.
  The server is still the biggest cost; serving it with vLLM/SGLang (`--qwen-api-style chat`)
  is the next step.
- A hand that rests still on the board passes the motion gate. Qwen then usually finds
  nothing and is asked again.
- Gold boxes must fit the visible part as Qwen boxes it. IMG_2011 steps 2, 6 and 7 were
  re-boxed from Qwen's boxes on the gold photo, and the step 2 hint now says "blue
  logic-level converter module". Before that, STEP 6 failed POSITION even on the gold photo
  itself.
