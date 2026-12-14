"""Append V221/V222 review progress without decoding legacy invalid bytes."""
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PROGRESS = PROJECT / "review" / "tracker_all13" / "tracking_progress.md"
data = PROGRESS.read_bytes()
old = (
    b"- V221 is being prepared from V220; the next visual batch will keep all 13 videos in scope "
    b"and slightly relax the per-video review cap to fill the 60-track batch where eligible candidates allow. "
    b"No V221 labels have changed. [V220 review batch](gap_redetection_review/short_track_noise_review_v220_batch1/)."
)
new = (
    b"- V221 was later completed from V220: 18 exact rows were removed (10 full-track and 1 partial-track decision), "
    b"and V221 integrity passed at 2,162,467 -> 2,162,449 detections. Its refreshed sparse inventory is "
    b"9,079 tracks / 24,461 boxes. [V221 integrity](botsort_by_class_60_repaired_v221/integrity_audit.json); "
    b"[V221 outcomes](gap_redetection_review/short_track_noise_review_v221_batch1/review_outcomes.json)."
)
if data.count(old) != 1:
    raise SystemExit(f"Expected one stale V221 status paragraph, found {data.count(old)}")
data = data.replace(old, new, 1)
heading = b"## V221 sparse-track cleanup / V222 containment review"
if heading in data:
    raise SystemExit("V221/V222 progress section already exists; refusing to append twice")
section = """

## V221 sparse-track cleanup / V222 containment review
- V221 reviewed 50 new 1-5-box tracklets across all 13 videos. It removed 18 exact rows from 10 full-track and 1 partial-track decisions; 39 candidates stayed HOLD. Integrity passed across 13 videos / 26,667 frames: 2,162,467 -> 2,162,449 detections. [V221 integrity](botsort_by_class_60_repaired_v221/integrity_audit.json); [outcomes](gap_redetection_review/short_track_noise_review_v221_batch1/review_outcomes.json); [decision](gap_redetection_review/short_track_sparse_noise_decision_v221.json); [apply script](../../scripts/apply_short_track_noise_repairs_v221.py).
- A new containment scan found 187 unreviewed 1-5-box tracks whose same-class boxes were nested inside longer tracks; this is only a review queue, never an automatic deletion rule. V222 rendered 60 candidates (30 motorcycle, 30 person) across 11 eligible videos, with 404 source-context frames and candidate/keeper focus sheets.
- Three independent read-only reviewers and root cross-check reviewed all 60 candidates. V222 removed 66 exact rows from 23 full-track and 1 partial-track decision; 36 candidates stayed HOLD. For HUCE001 candidate ID3865, only f348-f351 were removed where keeper ID3217 was present and visually matched; the unmatched f352 candidate row was preserved. [V222 outcomes](gap_redetection_review/short_track_containment_review_v222_batch1/review_outcomes.json); [decision](gap_redetection_review/short_track_containment_decision_v222.json); [apply script](../../scripts/apply_short_track_containment_repairs_v222.py).
- V222 integrity passed across 13 videos / 26,667 frames: 2,162,449 -> 2,162,383 detections; all untouched boxes and frame metadata reconstruct exactly from V221. The V222 short-track inventory is 9,056 tracks / 24,395 boxes. The existing high-IoU and geometry screens still report zero flags; containment review found duplicates the older IoU threshold missed. [V222 integrity](botsort_by_class_60_repaired_v222/integrity_audit.json); [V222 sparse audit](gap_redetection_review/short_track_audit_v222.json).
- Confirmed exact-row removals across V216-V222 total 209. All results remain cleaned pseudo-labels pending human approval, not ground truth.
"""
with PROGRESS.open("wb") as stream:
    stream.write(data)
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(PROGRESS)
