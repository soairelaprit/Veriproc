# ADR-0003: Breadboard component class codes

- **Status:** Accepted
- **Date:** 2026-09-26
- **Deciders:** Veriproc team

## Context

Placement logs and YOLO boxes need a stable class list. The first labeled
frame (`NO_HAND/IMG_2011_00042_t00042.00s.jpg`) shows eight physical parts
of six types.

## Decision

Use these integer class codes (YOLO `class_id` in the label file):

| ID | Name |
| --- | --- |
| 0 | `electrolytic_capacitor` |
| 1 | `crystal_oscillator` |
| 2 | `imu_breakout` |
| 3 | `ic_dip8` |
| 4 | `usb_uart` |
| 5 | `header_pin` |

Canonical files:

- `data/processed/annotations/classes.txt`
- `data/processed/annotations/data.yaml`

Each physical instance also gets a unique id at first appearance:
`C01_usb_uart`, `C02_ic_dip8`, … so two capacitors do not share an identity.

The breadboard itself is not a class. Power-rail columns are `+L`, `-L`, `-R`, `+R`.

## Alternatives considered

- **One generic `component` class** — too coarse for the assembly log.
- **Vendor part numbers (e.g. MPU-6050, CH340)** — the photos do not prove
  the exact ICs; class names stay visual/functional until we confirm.

## Consequences

- New part types get the next integer and a new unique `Cxx_` prefix.
- Do not renumber existing ids; add and, if needed, supersede this ADR.
