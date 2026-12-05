# ADR-0023: VMS uploads (gold video, assembly recording, result photo), MAKE AGAIN and the automatic end

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** Veriproc team
- **Related:** [ADR-0013](0013-assembly-summary-image.md), [ADR-0017](0017-live-assembly-summary.md)

## Context

The VMS already uploads photos and videos to GCS (`vms/services/upload.py`):

| Folder | Files | GCS path | Turned on by |
| --- | --- | --- | --- |
| Images | `.jpg` / `.jpeg`, ≥ 50 KB | `WMS_V3/<mac>/<YYYYMMDD>/<file>` | `upload_cycles.image_cycle` |
| Video | `.mp4` | `WMS/<mac>/Video/<YYYY>/<MM>/<YYYYMMDD>/<file>` | `upload_cycles.video_cycle` |

Each file uploads, then is deleted from the device; GCS keeps it. File names come from
`naming.capture_name`: `DT<date>_TM<time>_MC<mac>_WT0_TC<temp>_TX0_RN<random>_DW0<addons><ext>`.

Veriproc made three files that should go to GCS: the New PCB recording a gold is built from, the
screen recording of an assembly (REC), and a photo of the finished board. Each needs to be
found by its PCB. The upload service and its paths were to stay unchanged.

## Decision

1. **Same names and folders, PCB added.** `vms/apps/veriproc/cloud.py` builds the usual
   capture name with `_<pcb>_<kind>` as the addons. The file is written as `<name>.part` and
   renamed, so the uploader never takes half of one.

   | File | Name ends | Folder |
   | --- | --- | --- |
   | Gold video | `_<pcb>_GOLD_VIDEO.mp4` | Video |
   | Assembly recording (REC) | `_<pcb>_ASSEMBLY_RECORDING.mp4` | Video |
   | Finished board | `_<pcb>_RESULT.jpg` | Images |

   `<pcb>` is the gold's `name` from gold.json (else its folder), kept to letters, digits,
   `-` and `_`.
2. **Gold video lifecycle.**
   - The New PCB recording stays in `golds/<pcb>/video.mp4` while the gold is built.
   - **When the build ends ready**, it is moved to Video (`GoldBuilds.on_ready` →
     `cloud.send_gold_video`). The uploader sends it and deletes it.
   - The gold keeps `cloud.json` = `{"video": <file name>, "gcs": <GCS path>}`. The GCS path is
     the uploader's own rule (`gcs_video_path`).
   - **A failed build keeps the video** on the device, so the red card's retry uses it directly.
   - **Building again** (`GoldBuilds.fetch` → `cloud.fetch_gold_video`):
     - The video is copied back from Video if it has not uploaded yet, otherwise downloaded
       from GCS.
     - When that build ends ready, the copy is deleted. It is not uploaded again.
     - GCS is never written to or deleted from by a rebuild.
   - A `.avi` recording is not moved, because the Video upload takes `.mp4` only.
3. **MAKE AGAIN on a green card.** The QR setup screen shows MAKE AGAIN when the gold has its
   recording here or in GCS (`golds.has_recording`).
   - It asks first.
   - It copies the current `gold.json` to `gold_previous.json`, because a rebuild makes new
     parts, names and QR codes.
   - Then it builds the gold again, as a retry does.
4. **Result photo.** New coach flag `--result-jpeg` (VMS default
   `data/processed/reports/result.jpeg`). When every STEP is scored, the coach writes the
   camera frame of the finished board there once, without the overlay. The VMS moves it to
   Images as `_<pcb>_RESULT.jpg`. An old one is removed at START and at RESTART.
5. **The assembly ends by itself.** The result photo is the signal that every STEP is scored.
   - The summary shows for `DONE_S` = 5 s, with "All steps done - back to the PCB list in N s".
   - Then a REC in progress is saved, the coach and the frame writer stop (no more Qwen calls,
     the camera is free), and the screen goes to the PCB list with "<pcb> complete".
   - RESTART during those 5 s cancels the automatic end.
6. **REC is optional and has no time limit.**
   - START REC / STOP REC is the operator's button; nothing records by itself.
   - `camer_value.video_recorde_time` (60 s on the test machine) is not used for the assembly
     recorder.
   - Recording stops on STOP REC, or when the assembly ends by itself.

## Alternatives considered

- **A Veriproc upload service with its own GCS paths.** It would duplicate the retry, the
  internet wait and the delete-after-upload of the existing service. Rejected: the files go to
  the folders that already upload.
- **Keep the gold video on the device for ever.** That is about 3 MB a gold, and nothing reads
  it after a ready build except a rebuild. GCS keeps it instead.
- **Upload the video after a failed build too.** A retry would then download it every time,
  and a failed recording is often recorded again anyway.
- **Use the composed coach screen or the summary as the result photo.** The plain camera frame
  is what a person needs to judge the board. The summary stays in
  `reports/live_assembly_summary.jpg`.

## Consequences

- Videos reach GCS only with `upload_cycles.video_cycle` on (the test machine's
  `local_config.py` was `False` until 2026-12-04). Until then they wait in Video, and a rebuild
  copies the gold video back from there.
- The GCS key must be allowed to read for a rebuild. It was checked on the test machine
  (downloading an uptime CSV worked).
- A rebuild replaces the gold's parts and QR codes. The old ones are only in
  `gold_previous.json`; they are not carried over.
- IMG_2011 has no recording, so it shows no MAKE AGAIN.
- Tests: `tests/test_veriproc_cloud.py`, plus the MAKE AGAIN flow in
  `tests/test_veriproc_images.py`.
