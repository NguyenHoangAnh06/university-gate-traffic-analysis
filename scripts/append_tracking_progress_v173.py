"""Append the completed V173 review/audit summary without rewriting prior history."""
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "tracking_progress.md"
HEADER = "## V172 short-track and recurring-error review / V173 data"
ENTRY = """

## V172 short-track and recurring-error review / V173 data
- Reviewed 20 new 1–5-box tracklets from V171 using source frames, enlarged crops and temporal context. Confirmed three sampled tracks as false positives; retained ambiguous road users.
- A recurrence sweep found the same car box repeatedly hitting the fixed white gate/pillar panel in HUST003 (19 rows), person boxes on one fixed foliage/vehicle-edge strip in HUST002 (5 rows), and truck boxes on the fixed blue information board in NEU001 (40 rows). Two independent visual reviews confirmed these exact rows; people, cars and unrelated truck detections nearby were preserved.
- Cross-class review removed five exact duplicate hypotheses: two one-frame truck boxes duplicating the continuing sedan in HUCE002, one truck duplicating a moving bus in HUST002, and bus/truck duplicates of car ID1568 at HUST002 f317. The long car/bus tracks remain.
- Retained VUTM001 bus ID21 after temporal review showed a real bus moving behind the columns; retained the inconclusive edge-clipped VUTM002 car and other uncertain tracklets.
- V173 integrity passed: 13 videos, 26,667 canonical frames; 2,164,222 → 2,164,153 boxes, exactly 69 reviewed rows removed in 66 video-frame pairs. All other rows and metadata match V171. [V173 audit](botsort_by_class_60_repaired_v173/integrity_audit.json); [decision](gap_redetection_review/short_track_noise_decision_v173.json); [review notes](gap_redetection_review/short_track_noise_review_v172_batch1/review_notes.md).
- Refreshed short-track inventory: 9,351 tracks / 25,063 boxes at lengths 1–5; no invalid boxes or duplicate candidates under the existing same-class audit rule. This is a ranked review, not a complete manual clearance. [V173 short-track audit](gap_redetection_review/short_track_audit_v173.json).
- Fresh candidate-only audits on V173 report 16,628 same-ID gaps, 23,434 possible alternate-ID reacquisitions (10,131 involve a 1–5-box tracklet), 84 nested-box pairs, and 221 low-confidence stationary-track candidates. These are not confirmed errors. [Gap audit](gap_redetection_review/long_gap_reacquisition_all_classes_v173.json); [nested audit](gap_redetection_review/nested_same_class_track_pairs_v173.json); [stationary audit](gap_redetection_review/static_object_review_v173.json). Fresh reviews are being prepared with prior cases excluded.
"""


def main():
    text = PATH.read_text(encoding="utf-8")
    if HEADER in text:
        raise FileExistsError("V173 progress entry already exists")
    with PATH.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(ENTRY)
    print(f"Appended V173 progress to {PATH}")


if __name__ == "__main__":
    main()
