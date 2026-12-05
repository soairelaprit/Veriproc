# ADR-0005: Gold assembly log and visual compare reports

- **Status:** Accepted
- **Date:** 2026-09-26
- **Deciders:** Veriproc team

## Context

`IMG_2011.MOV` produced the first complete hole-level log. A second take,
`IMG_2012.MOV`, used the same eight parts but not the same order or holes.
We need a fixed reference and a report format that states *how many steps*
and *how many components* failed, and that shows the correction on the
candidate’s final frame.

Qwen2.5-VL-7B-Instruct is already used for the hand filter. It is **not**
used to name parts, assign holes, or write the compare report.

## Decision

1. **`data/processed/assembly_steps.md` is gold** (IMG_2011). Unique ids
   `C01`…`C08` and their gold holes are the spec for later videos.
2. Each new video gets its own log (`assembly_steps_<stem>.md`) using the
   **same** `Cxx` ids so parts can be compared by identity, not by
   appearance order.
3. Compare reports live in `data/processed/reports/`. A report must state:
   - N of 8 **placement-sequence** steps wrong
   - N of 8 **final-board** components wrong
   - a juxtaposed image: gold annotated board (left) next to the candidate
     final frame (right)
4. On that image, every part is labeled **`STEP N` + `Cxx_class`**. Wrong
   candidate parts are marked in red. Gold crops are watermarked onto the
   candidate in the **gold holes**, tagged `GOLD STEP N Cxx_class`.
5. Component boxes and hole lists stay **manual** until a detector exists.
   Qwen remains hand-filter only ([ADR-0002](0002-qwen-hand-frame-filter.md)).

## Alternatives considered

- **Reuse Qwen to name parts and holes** — no stable hole grid in the model;
  we would mix two sources of truth.
- **Compare only with text tables** — harder to see that the UART and DIP
  swapped regions.

## Consequences

- IMG_2012 is the first fail: **2 of 8 steps** (DIP before UART) and
  **2 of 8 components** (`C01_usb_uart`, `C02_ic_dip8`).
- Agents must not renumber `C01`–`C08` to match a candidate’s insert order.
- New videos follow the same report pattern rather than inventing a format.
