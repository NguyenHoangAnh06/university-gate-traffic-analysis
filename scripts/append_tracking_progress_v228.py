"""Append V228 progress with byte-safe preservation of the legacy progress log."""
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PROGRESS = PROJECT / "review" / "tracker_all13" / "tracking_progress.md"
data = PROGRESS.read_bytes()
old_total = b"Confirmed row removals across V216-V227 total 369. Outputs remain cleaned pseudo-labels, not ground truth."
new_total = b"Confirmed row removals across V216-V228 total 371. Outputs remain cleaned pseudo-labels, not ground truth."
if data.count(old_total) != 1:
    raise SystemExit(f"Expected one cumulative V227 total line; found {data.count(old_total)}")
data = data.replace(old_total, new_total, 1)
heading = b"## V228 long-gap merge; V228 sparse-track review"
if heading in data:
    raise SystemExit("V228 progress section already exists; refusing to append twice")
section = """

## V228 long-gap merge; V228 sparse-track review
- Refreshed V227's broad 1-5-box audit: 8,988 tracklets / 24,235 boxes, with zero invalid boxes and zero high-IoU duplicate candidates. The risk-ranked V228 batch covered 50 new tracklets across all 13 videos. After raw-neighbor and nearby-detection cross-checks, all 50 remain HOLD; six initially proposed background deletions were not supported by the surrounding detections. No short-track rows were removed in this batch. [V228 short audit](gap_redetection_review/short_track_audit_v227.json); [V228 outcomes](gap_redetection_review/short_track_noise_review_v228_batch1/review_outcomes.json).
- V227 long-gap audit had 16,613 same-ID gaps and 23,295 possible different-ID reacquisitions (9,973 involving a 1-5-box tracklet). R25 visually screened 20 candidates from 4,105 after exclusions: 7 pairs were different objects, 12 remained HOLD, and VUTM001 person IDs 41676/37662 were confirmed as one person across the 19-frame gap. Full-lifetime checks found only two same-frame duplicate rows for that person at f883-f884. [R25 contact sheets](gap_redetection_review/internal_gap_visual_review_v227_round25/); [R25 decision](gap_redetection_review/gap_bridge_decision_v228.json).
- V228 remapped 121 observations from VUTM001 person ID37662 to ID41676 and removed only the two overlapping duplicate rows at f883-f884. All other 19 candidate pairs were preserved. Integrity passed across 13 videos / 26,667 frames: 2,162,223 -> 2,162,221 detections; independent reconstruction verified all untouched rows and metadata. [V228 integrity](botsort_by_class_60_repaired_v228/integrity_audit.json).
- Refreshed V228 long-gap audit: 16,609 same-ID gaps, 23,293 possible different-ID candidates, and 9,973 involving a 1-5-box tracklet. V228 short-track audit remains 8,988 tracks / 24,235 boxes, with no geometry or high-IoU flags. Continue visual review in new risk-ranked batches; do not infer false detections from duration/confidence alone. All outputs remain pseudo-labels pending human approval, not ground truth.
- Confirmed exact-row removals across V216-V228 total 371.
"""
with PROGRESS.open("wb") as stream:
    stream.write(data)
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(PROGRESS)
