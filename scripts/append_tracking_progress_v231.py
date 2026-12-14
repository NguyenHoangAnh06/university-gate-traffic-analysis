"""Append V229-V231 tracking review and repair progress without rewriting legacy bytes."""

from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PROGRESS = PROJECT / "review" / "tracker_all13" / "tracking_progress.md"
data = PROGRESS.read_bytes()
old_total = b"Confirmed exact-row removals across V216-V228 total 371."
new_total = b"Confirmed exact-row removals across V216-V231 total 400."
if data.count(old_total) != 1:
    raise SystemExit(f"Expected one V228 cumulative total; found {data.count(old_total)}")
data = data.replace(old_total, new_total, 1)
heading = b"## V229-V231 sparse-track and reacquisition review"
if heading in data:
    raise SystemExit("V229-V231 progress section already exists; refusing to append twice")
section = """

## V229-V231 sparse-track and reacquisition review
- V229 screened 50 new 1-5-box tracklets. Root cross-check confirmed a fixed sign-support false person detection in hust_001 f1080-f1082: one tracked row (ID41040) plus two adjacent untracked rows were removed. The other 49 reviewed tracklets remain HOLD. Integrity passed across 13 videos / 26,667 frames: 2,162,221 -> 2,162,218 detections. V229 inventory: 8,987 short tracks / 24,234 tracked boxes. [V229 outcomes](gap_redetection_review/short_track_noise_review_v229_batch1/review_outcomes.json); [V229 integrity](botsort_by_class_60_repaired_v229/integrity_audit.json).
- V228 R26 reviewed 20 long-gap pairs. After full-lifetime cross-checks, 17 were DIFFERENT, 2 HOLD, and one HUST002 motorcycle pair (ID6073/7645) was confirmed as the same parked motorcycle. Three initial SAME suggestions were rejected because the IDs co-occurred on distinct pedestrians or motorcycles. V230 remapped 32 alternate-only observations to ID6073 and suppressed 23 partial alternate rows only when the broader original box existed. Integrity passed: 2,162,218 -> 2,162,195 detections; all 26,667 frames were independently reconstructed. [R26 results](gap_redetection_review/internal_gap_visual_review_v228_round26/); [V229 decision](gap_redetection_review/gap_bridge_decision_v229.json); [V230 integrity](botsort_by_class_60_repaired_v230/integrity_audit.json).
- The V230 sparse-track batch screened 50 candidates from the V229 source snapshot; this was unaffected by the separate long-track HUST002 merge. One HUCE002 motorcycle-class track (ID32953) was confirmed as boxes on a pedestrian's arm/torso at f1774-f1775, with the same untracked false class hit at f1773. Only those three exact rows were removed; 49 candidates remain HOLD. V231 integrity passed: 2,162,195 -> 2,162,192 detections. [V230 outcomes](gap_redetection_review/short_track_noise_review_v230_batch1/review_outcomes.json); [V231 integrity](botsort_by_class_60_repaired_v231/integrity_audit.json).
- V231 inventory has 8,986 tracklets / 24,232 boxes. Its refreshed long-gap audit records 16,607 same-ID gaps, 23,293 possible different-ID reacquisitions, and 9,973 candidates involving 1-5-box tracks. R27 rendered 20 fresh pairs from 4,059 remaining candidates after exclusions. V231 sparse-track review rendered 47 new candidates across all 13 videos; both reviews are now underway. [V231 short audit](gap_redetection_review/short_track_audit_v231.json); [V231 gap audit](gap_redetection_review/long_gap_reacquisition_all_classes_v231.json); [R27 review](gap_redetection_review/internal_gap_visual_review_v231_round27/); [V231 short review](gap_redetection_review/short_track_noise_review_v231_batch1/).
- Confirmed exact-row removals across V216-V231 total 400. These are cleaned pseudo-labels, not ground truth; ambiguity continues to default to HOLD.
"""
with PROGRESS.open("wb") as stream:
    stream.write(data)
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(PROGRESS)
