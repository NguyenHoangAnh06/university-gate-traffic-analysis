"""Append the completed V175 candidate-only audits to progress history."""
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "tracking_progress.md"
HEADER = "## V175 follow-up audits"
ENTRY = """

## V175 follow-up audits
- The 1–5-box inventory is 9,343 tracks / 25,040 boxes. The existing same-class duplicate and geometry checks found zero duplicates or invalid boxes; the risk-ranked review is still sampling, not exhaustive clearance. [V175 short-track audit](gap_redetection_review/short_track_audit_v175.json).
- Candidate-only ID-gap audit: 16,623 same-ID gaps, 23,434 possible alternate-ID reacquisitions (10,131 involve a 1–5-box tracklet), and 3,736 near-stationary diagnostics. These are review candidates, not confirmed identity errors. [V175 gap audit](gap_redetection_review/long_gap_reacquisition_all_classes_v175.json).
- Nested-box audit still has 84 geometry candidates; stationary-object audit has 221 low-confidence stationary candidates across videos. Neither set is treated as confirmed errors without source-frame review. [Nested audit](gap_redetection_review/nested_same_class_track_pairs_v175.json); [stationary audit](gap_redetection_review/static_object_review_v175.json).
- A 20-track V176 review batch is rendering from V175 with prior short-track review IDs excluded. In parallel, fresh cross-class, fixed-background and long-gap reviews are underway.
"""


def main():
    text = PATH.read_text(encoding="utf-8")
    if HEADER in text:
        raise FileExistsError("V175 audit progress entry already exists")
    with PATH.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(ENTRY)
    print(f"Appended V175 audit summary to {PATH}")


if __name__ == "__main__":
    main()
