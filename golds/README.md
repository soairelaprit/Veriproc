# Golden images

One folder per golden image (one board, one assembly). The coach is started with
`--gold golds/<name>`; the VMS Veriproc cycle passes it for you.

```
golds/<name>/
  gold.json               name + the steps, in assembly order (the only required file)
  gold.jpg                the finished board, no hand in view - boxes and step photos come from it
  gold_annotated.jpg      the same photo with boxes drawn, shown on the left of the coach screen
  gold_board_norm.json    written by the coach on every run (board-relative boxes)
  assembly_steps_orient.md  optional notes: order and orientation
  video.mp4               the recording the gold was made from (New image; *.mp4 is not committed)
  build.json              how far making it got: building / ready / failed (not committed)
```

`gold.json`:

```json
{
  "schema": "veriproc.gold.v1",
  "name": "board_v2",
  "frame": "gold.jpg",
  "annotated": "gold_annotated.jpg",
  "steps": [
    {"step": 1, "uid": "C01_usb_uart", "label": "usb_uart", "box": [258, 1062, 468, 1182],
     "hint": "usb_uart: wide green UART PCB", "title": "USB UART"}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `step` | 1, 2, 3 ... in the order the parts go on |
| `uid` | `Cnn_<label>`, unique in this gold |
| `label` | the class name Qwen answers with (lower case, `_` for spaces) |
| `box` | `[x1, y1, x2, y2]` in pixels on `gold.jpg` |
| `hint` | `label: what it looks like` - added to the Qwen detect prompt |
| `title` | optional on-screen name; default is the label in capitals |
| `qr` | optional: the part must be scanned before it is placed (see below) |

## Parts that look the same: `qr`

Two parts can look identical to the camera (two U2s that differ only in the suffix).
They are told apart by their reel / bag label. The QR or DataMatrix is decoded on the
Pi, so nothing goes to the Qwen API for it.

**Setting it up (on the machine, nobody edits this file):**
1. Press **START**. The **QR setup** screen shows the gold image and every component,
   each with **QR ON/OFF**.
2. Tap **SCAN** (or **QR OFF** on a part never scanned) on a look-alike part. The scan
   popup opens with the camera. Hold that part's reel label under the camera: QR,
   DataMatrix or a 1D barcode, also held at an angle. Once the same code has been read
   twice it is saved here, QR is ON and the row shows it. **CANCEL** saves nothing.
   A code another step already has asks first: **Use same** saves it for this part too,
   **Scan again** goes back to scanning (that code is not offered again).
3. Do the same for the other look-alike, then press **START ASSEMBLY**.

**QR ON / QR OFF** only switches the check: OFF keeps the saved code (`"on": false`), ON
uses it again without scanning. The code changes only when a new label is scanned with
**SCAN**.

**During the assembly:** after the step before it is OK, the coach shows **SCAN QR -
STEP n**. The right label turns green and unlocks the step. Another step's label shows
"WRONG PART - that is the STEP 7 part". Any other label shows "Not the part for this step".
The scanned codes go into `qr_scans.json` in the run's report folder.

What the setup screen writes:

```json
{"step": 3, "uid": "C03_u2", ..., "qr": {"key": "STM32F103C8T6", "text": "...", "taught": "..."}}
{"step": 4, "uid": "C04_u3", ..., "qr": {"key": "STM32F103RBT6", "text": "...", "taught": "...", "on": false}}
```

**Which part of the label is compared.** Only what names the part, so a new reel of
the same part still passes. Lot, quantity and date change with every reel:
- ECIA / Digi-Key / Mouser labels (`[)>...1P<part>...`): the `1P` manufacturer part number,
  else `P`
- LCSC labels (`{...pm:<part>...}`): `pm`, else `pc`
- anything else (your own sticker, a plain code): the whole text

`"qr": true` with no code is not checked; the coach says so when it starts.

## Making a gold on the machine: New image

Nobody draws boxes or writes `gold.json` by hand for a new board. On the VMS Veriproc
home screen press **New image**:

1. The plain camera shows. Put the **empty board** in view, press **START RECORDING**.
2. Add the parts **one by one, in the order they go on**. After each part take your hand
   away and hold still for about 2 seconds - those still moments are what the gold is made
   from. Press **COMPLETE** (at least 3 s; it completes by itself after 15 minutes).
3. Type a name (letters, digits, `_`, `-`) and press **Save**. Cancel / Discard throw the
   recording away (it asks first).

The Images screen then shows the new card in blue with its progress while
`scripts/build_gold.py` makes the gold (`src/veriproc/gold_build.py`):

- the still moments are found in `video.mp4` (no motion, no spot changing)
- Qwen is asked, for each one, whether a hand is in view; those are dropped
- the last clean still becomes `gold.jpg`; Qwen boxes every part on it, with the coach's
  labels where one fits (else a short name such as `resistor`, with a plain hint)
- the step order is the still on which each part's box first changed against the empty board
- `gold.json` and `gold_annotated.jpg` are written, `build.json` says `ready`: the card turns
  green (100 %) and can be used like any other gold

If it fails the card turns red with the reason (for example "a hand is in view in every
still"); tap it to make it again from the same recording, or record it again.
`build.json` and `video.mp4` stay on the machine (not committed); commit the folder's
`gold.json`, `gold.jpg` and `gold_annotated.jpg` to share the gold. Check the order on
the QR setup screen before the first assembly - parts that went on together on one still
are ordered bottom to top.

By hand, on any machine with the Qwen API:

```bash
python scripts/build_gold.py --gold golds/board_v2 --qwen-api http://217.18.55.127:8091 \
  --model Qwen/Qwen3-VL-8B-Instruct-FP8
```

`legacy` (IMG_2011 only): where the photos sit in the original Jarvis layout. If
`gold.jpg` is not in the folder the coach falls back to those paths, so Jarvis keeps
working without copying anything.

Never delete a gold folder that is in use - the assemblies checked against it refer to it.
