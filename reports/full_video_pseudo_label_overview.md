# Full-video pseudo-label overview

## Purpose and limits

This is a user-requested, rough visual survey of all 13 self-recorded videos. The outputs are unverified annotation suggestions, not ground truth. They must not be used to train or fine-tune the research model, select its checkpoint, tune its thresholds, or report benchmark scores. The active CVAT job was not changed by this run.

The survey covers the full timeline at **1 frame per second** (2,673 sampled frames total), selected by taking every tenth row from the existing candidate 10 FPS PTS maps. It does not label every native video frame or create a Gold sequence. Inference used `yolo11n.pt`, confidence floor `0.10`, and image size `640`; small/distant motorcycles can be missed at this resolution.

## Directions run

All three directions use the **same YOLO boxes from one detector pass per sampled frame**:

1. **YOLO only** — class and box suggestions, with no track IDs.
2. **YOLO + BoT-SORT** — the same boxes with proposed IDs. Global motion compensation is disabled because the source cameras are fixed; the track buffer is three sampled frames (about three seconds).
3. **YOLO + ByteTrack** — the same boxes with a second set of proposed IDs and a three-frame buffer.

The two tracker columns differ in ID association, not detector coverage. These sparse 1 FPS IDs are for visual inspection and are not suitable for MOT scoring. SAM2 was not run.

## Output

- [Open the interactive review viewer](../review/full_video_proposal_previews/draft-yolo11n-all13-review-1fps-640-20261116/index.html). It shows the original sampled frame with boxes drawn in source-image coordinates, lets the reviewer switch among YOLO-only, BoT-SORT, and ByteTrack, zoom in, filter by confidence, and click a box to inspect its class, confidence, ID, and coordinates. The viewer covers eight frames spread across each video's timeline; use the JSONL files for all 1 FPS samples.
- [Open a full-resolution annotated example](../review/full_video_proposal_previews/draft-yolo11n-all13-review-1fps-640-20261116/examples/hust_001_frame0_botsort.jpg) with BoT-SORT IDs.
- Rebuild the viewer with `scripts/build_proposal_review_gallery.py`.
- Full per-frame JSONL proposals and configuration: `predictions/draft_full_video_methods/draft-yolo11n-all13-review-1fps-640-20261116/`.
- Machine-readable run metadata: `predictions/draft_full_video_methods/draft-yolo11n-all13-review-1fps-640-20261116/run.json`.

Two initial 10 FPS timing attempts were stopped before completing a video; their metadata is marked `interrupted`. Use only the complete 1 FPS run linked above.

The run contains 73,338 YOLO boxes across 2,673 sampled frames. They break down by raw model class as follows: person 36,150; motorcycle 25,369; car 9,235; truck 1,312; bicycle 710; bus 562. Bicycle remains an out-of-scope candidate class; these counts are proposal counts, not verified object counts.

| Video | Sampled frames | YOLO boxes | BoT-SORT IDs | ByteTrack IDs |
|---|---:|---:|---:|---:|
| `hust_001` | 183 | 3,818 | 70 | 71 |
| `hust_002` | 188 | 2,801 | 44 | 45 |
| `hust_003` | 186 | 3,575 | 75 | 76 |
| `neu_001` | 181 | 6,597 | 68 | 68 |
| `neu_002` | 181 | 9,224 | 90 | 89 |
| `neu_003` | 181 | 7,902 | 79 | 81 |
| `huce_001` | 183 | 3,602 | 67 | 67 |
| `huce_002` | 181 | 6,623 | 158 | 160 |
| `huce_003` | 181 | 5,094 | 125 | 125 |
| `vutm_001` | 301 | 9,910 | 101 | 100 |
| `vutm_002` | 252 | 9,047 | 71 | 74 |
| `ptit_001` | 263 | 3,235 | 65 | 65 |
| `ptit_002` | 212 | 1,910 | 74 | 78 |

## Initial visual observations

The contact sheets show useful coarse coverage, but also many low-confidence detections and class confusion, especially in busy night footage. Some people riding motorcycles are proposed as pedestrians, and bicycle/motorcycle boundaries need human review. The 640-pixel overview can miss small distant objects; the selected short Gold segment should still be reviewed at 10 FPS and higher resolution.

No output from this run has been imported into CVAT. The existing 10-second PTIT draft remains separate and still requires the user's frame-by-frame review.
