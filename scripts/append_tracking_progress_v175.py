"""Append the completed V175 recurring-error review summary."""
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "tracking_progress.md"
HEADER = "## V175 recurring-error review / V175 data"
ENTRY = """

## V175 recurring-error review / V175 data
- Reviewed 20 new 1–5-box candidates. One person box on a printed portrait in HUCE003 (ID37284, f1274) was confirmed false; a one-frame VUTM002 bicycle row (ID2579, f1760) was an exact duplicate of the continuing motorcycle ID54853 (IoU≈0.974). The other ambiguous candidates, including person/rider overlaps, were retained.
- Two independent reviews confirmed a recurring NEU001 false-positive cluster on one fixed blue kiosk panel. Removed an exact whitelist of 164 truck/bus rows over 152 frame pairs from f303–543. The whitelist excludes real car ID56, ambiguous truck ID322, edge clips with low overlap, and all other classes.
- V175 integrity passed across 13 videos / 26,667 canonical frames: 2,164,129 → 2,163,963 boxes, exactly 166 reviewed rows removed in 154 video-frame pairs. All remaining detections, IDs, classes, confidence values, coordinates and metadata match V174. [V175 audit](botsort_by_class_60_repaired_v175/integrity_audit.json); [decision](gap_redetection_review/short_track_noise_decision_v175.json); [review batch and ROI evidence](gap_redetection_review/short_track_noise_review_v175_batch1/).
- Refreshed all-video gap/nested/stationary and 1–5-box audits are running on V175. The next short-track batch is being selected from V175 with prior review IDs excluded in `gap_redetection_review/short_track_noise_review_v176_batch1/`.
"""


def main():
    text = PATH.read_text(encoding="utf-8")
    if HEADER in text:
        raise FileExistsError("V175 progress entry already exists")
    with PATH.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(ENTRY)
    print(f"Appended V175 progress to {PATH}")


if __name__ == "__main__":
    main()
