"""Append V223/V224 containment status without decoding legacy invalid bytes."""
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PROGRESS = PROJECT / "review" / "tracker_all13" / "tracking_progress.md"
data = PROGRESS.read_bytes()
heading = b"## V223/V224 sparse-containment cleanup"
if heading in data:
    raise SystemExit("V223/V224 progress section already exists; refusing to append twice")
section = """

## V223/V224 sparse-containment cleanup
- V223 reviewed 48 nested 1-5-box tracklets, removed 59 exact duplicate sub-box rows (22 full-track and 1 partial-track decision), and held 25 candidates. Integrity passed: 2,162,383 -> 2,162,324 detections.
- V224 reviewed 39 nested 1-5-box tracklets across six videos. Visual review plus root cross-check confirmed 21 duplicate sub-box tracks; 53 exact rows were removed. The other 18 ambiguous candidates remain HOLD. Integrity passed across 13 videos / 26,667 frames: 2,162,324 -> 2,162,271 detections. [V224 integrity](botsort_by_class_60_repaired_v224/integrity_audit.json); [V224 outcomes](gap_redetection_review/short_track_containment_review_v224_batch1/review_outcomes.json); [V224 decision](gap_redetection_review/short_track_containment_decision_v224.json).
- The next containment scan found 40 unreviewed candidate tracklets; V225 rendered 28 across NEU001/002/003 and HUCE002. Twelve candidates remain outside that batch and will stay in the next queue. [V225 batch](gap_redetection_review/short_track_containment_review_v225_batch1/).
- V224 long-gap audit found 16,613 same-ID gap candidates and 23,306 possible different-ID reacquisitions (9,985 involve 1-5-box tracklets). This is a triage report only; no ID merges were applied. Full-lifetime review rejected two plausible-looking local bridges because the IDs were simultaneously tracking different objects, and left one crowded-bike case on HOLD. Only two person bridges remain plausible pending the refreshed V225 review.
- Confirmed row removals across V216-V224 total 321. Outputs remain cleaned pseudo-labels, not ground truth.
"""
with PROGRESS.open("ab") as stream:
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(PROGRESS)
