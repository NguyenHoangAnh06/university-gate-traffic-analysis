"""Record source-frame visual review of the V154 short-track batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v154_batch1"
SOURCE = BATCH / "review_candidates.json"
OUT = BATCH / "review_outcomes.json"

VERDICTS = {
    1: ("UNCERTAIN_KEEP", "Tiny distant road user plausibly a motorcycle; retain because the silhouette is not clear enough to rule out."),
    2: ("UNCERTAIN_KEEP", "Tiny motorcycle-class object on the road/curb area; image is too small to prove it is fixed background."),
    3: ("PARTIALLY_CLIPPED_PERSON_KEEP", "Person-class box is clipped by the left image edge in both frames; retain the plausible partially visible pedestrian."),
    4: ("REAL_KEEP", "Small motorcycle silhouette among moving traffic in both frames; retain."),
    5: ("UNCERTAIN_KEEP", "Extremely small 5-by-8-pixel motorcycle box on the roadway; likely distant traffic, but visual confirmation is weak, retain."),
    6: ("UNCERTAIN_KEEP", "Low-light person-shaped target near the gate; a pedestrian is plausible and no clear fixed-background evidence supports deletion."),
    7: ("VEHICLE_PRESENT_KEEP", "A two-wheeler is visible beside the tree/roadside person; retain despite partial occlusion."),
    8: ("REAL_KEEP", "Box covers a motorcycle in the traffic stream; retain."),
    9: ("REAL_KEEP", "A motorcycle/rider is visible between vehicles in the nighttime roadway; retain."),
    10: ("BOX_LOCALIZATION_REVIEW_KEEP", "A car is present, but this tiny box appears offset above/near the vehicle. Retain the object and flag localization for later review rather than deleting it."),
    11: ("VEHICLE_PRESENT_KEEP", "A vehicle is present in the nighttime traffic; retain."),
    12: ("REAL_KEEP", "Person silhouette is visible by the stairs and motorcycles; retain."),
    13: ("REAL_KEEP", "The small person box follows a person within the stationary crowd across three frames; retain."),
    14: ("VEHICLE_PRESENT_KEEP", "Box overlaps a real parked/moving two-wheeler; retain."),
    15: ("VEHICLE_PRESENT_KEEP", "High-resolution crop shows a rider/two-wheeler behind the roadside sign/tree structure; keep the partially occluded vehicle."),
    16: ("UNCERTAIN_KEEP", "Bicycle-class box stays near the guard-booth base for three frames; a parked bicycle or fixed patch is possible, but the crop cannot distinguish them. Retain."),
    17: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box encloses a person-shaped road user beside the gate; likely a class issue, not proven background noise, retain."),
    18: ("VEHICLE_PRESENT_KEEP", "Box covers a white commercial vehicle in the roadway; retain and flag truck-versus-car class uncertainty."),
    19: ("VEHICLE_PRESENT_KEEP", "A dark vehicle is present at the right frame edge; retain and flag truck-versus-car class uncertainty."),
    20: ("PARTIALLY_CLIPPED_VEHICLE_KEEP", "The bus-class box is clipped at the right image edge and shifts consistently over three frames; retain the plausible moving vehicle."),
}


def main():
    candidates = json.loads(SOURCE.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 candidates, got {len(candidates)}")
    outcomes = []
    for item in candidates:
        index = int(item["review_index"])
        verdict, evidence = VERDICTS[index]
        outcomes.append({
            "review_index": index,
            "video": item["video"],
            "track_id": item["track_id"],
            "class": item["class"],
            "frames": item["frames"],
            "boxes": item["boxes"],
            "verdict": verdict,
            "evidence": evidence,
            "recommended_action": "keep",
        })
        item["verdict"] = verdict
        item["evidence"] = evidence
    OUT.write_text(json.dumps({
        "version": 154,
        "current_source_version_checked": 154,
        "outcomes": outcomes,
        "summary": {
            "reviewed_tracks": 20,
            "clear_false_positive_tracks": 0,
            "removed_track_count": 0,
            "all_candidates_kept": True,
            "flagged_for_followup": [
                {"video": "ptit_001", "track_id": 3740, "issue": "possible box localization offset; car object remains visible"},
                {"video": "ptit_002", "track_id": 395, "issue": "bicycle versus fixed object at guard-booth base is unresolved"},
            ],
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# Short-track visual review batch V154\n\n"
        "- Reviewed 20 new 1-5-box tracks on original source frames and enlarged crops across all 13 videos.\n"
        "- No track met the high-confidence threshold for deletion in this sample. Most low-count tracks are plausible distant/occluded vehicles or pedestrians.\n"
        "- PTIT001 car ID 3740 has a plausible car nearby but a box that may be offset; retained and flagged.\n"
        "- PTIT002 bicycle ID 395 may be a parked bicycle or a fixed patch at the guard-booth base; retained because the evidence is ambiguous.\n"
        "- The class/scope candidates were kept; bicycle detections were not silently relabeled.\n\n"
        "This is a 20-track risk-ranked sample, not a claim that all 9,371 short tracks have been visually inspected.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
