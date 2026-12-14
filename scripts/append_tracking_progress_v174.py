"""Append the completed short-track and duplicate review for V174."""
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "tracking_progress.md"
HEADER = "## V174 short-track and duplicate review / V174 data"
ENTRY = """

## V174 short-track and duplicate review / V174 data
- Reviewed 20 new risk-ranked 1–5-box tracklets with full frames, enlarged crops and temporal context. Confirmed two fixed-background false tracks: HUST003 truck ID214 on the gatehouse roof/panel and VUTM001 truck ID238 on a stationary roadside refuse/cart pile. Removed only their eight exact rows. Ambiguous edge-clipped VUTM002 bicycle ID665 and other uncertain road users were retained.
- A cross-class scan surfaced 86 car/truck/bus pairs with IoU ≥0.85 and at least one short tracklet before prior exclusions. Source-frame review confirmed 16 exact duplicate/wrong-class rows for removal across NEU001, NEU003, HUST003, VUTM002 and HUST002; the established bus/car tracks and all nearby pedestrian rows were preserved.
- V174 integrity passed across 13 videos / 26,667 canonical frames: 2,164,153 → 2,164,129 boxes, exactly 24 reviewed rows removed in 22 video-frame pairs. All remaining detections, IDs, classes, confidence values, coordinates and metadata match V173. [V174 audit](botsort_by_class_60_repaired_v174/integrity_audit.json); [decision](gap_redetection_review/short_track_noise_decision_v174.json); [review batch](gap_redetection_review/short_track_noise_review_v174_batch1/).
- Refreshed short-track inventory: 9,344 tracks / 25,043 boxes at lengths 1–5, with zero same-class duplicate candidates or invalid boxes under the existing audit rules. This remains risk-ranked sampling, not exhaustive clearance. [V174 short-track audit](gap_redetection_review/short_track_audit_v174.json).
- Next 20 new short-track candidates are being rendered from V174 with all earlier review IDs excluded in `gap_redetection_review/short_track_noise_review_v175_batch1/`.
"""


def main():
    text = PATH.read_text(encoding="utf-8")
    if HEADER in text:
        raise FileExistsError("V174 progress entry already exists")
    with PATH.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(ENTRY)
    print(f"Appended V174 progress to {PATH}")


if __name__ == "__main__":
    main()
