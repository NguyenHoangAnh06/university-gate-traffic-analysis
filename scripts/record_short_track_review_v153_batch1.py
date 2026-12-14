"""Store the visual verdicts for the V153 short-track review batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v153_batch1"
SOURCE = BATCH / "review_candidates.json"
OUT = BATCH / "review_outcomes.json"

VERDICTS = {
    1: ("REAL_KEEP", "Tiny but plausible motorcycle on the distant roadway; the box covers a moving road user, retain."),
    2: ("REAL_KEEP", "Small upright pedestrian silhouette on the sidewalk in both adjacent frames, retain."),
    3: ("REAL_KEEP", "A small road user is visible inside the box in both frames; low confidence alone is not a deletion reason."),
    4: ("REAL_KEEP", "A pedestrian silhouette is visible beside the white car, retain."),
    5: ("UNCERTAIN_KEEP", "Low-light distant upright shape; a person is plausible and the crop is not clear enough to prove background noise."),
    6: ("REAL_KEEP", "Box covers a person among the traffic in the source image, retain."),
    7: ("UNCERTAIN_KEEP", "Very small box against a bright facade/sign area. It may be a fixed facade feature, but the available view does not prove that; retain pending clearer evidence."),
    8: ("VEHICLE_PRESENT_KEEP", "Small car-class box on the roadway; a vehicle is plausible and no fixed-background evidence supports removal."),
    9: ("UNCERTAIN_KEEP", "Tiny distant upright target beside the building/road; could be a pedestrian, retain."),
    10: ("REAL_KEEP", "Box covers a visible rider/person in the nighttime traffic, retain."),
    11: ("VEHICLE_PRESENT_KEEP", "Partly clipped car-like vehicle at the image edge; retain the plausible vehicle."),
    12: ("UNCERTAIN_KEEP", "Tiny person-class box in a building window. The appearance is ambiguous and not enough to conclude a false positive."),
    13: ("UNCERTAIN_KEEP", "Distant person-shaped target near a sign/fence; retain because a pedestrian is plausible."),
    14: ("VEHICLE_PRESENT_KEEP", "The box overlaps a real two-wheeler in traffic; retain the object despite possible class ambiguity."),
    15: ("UNCERTAIN_KEEP", "Low-light narrow upright target near roadside structures; may be a pedestrian partly occluded, retain."),
    16: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a small road user/two-wheeler-shaped target. Keep the detection; do not silently relabel it."),
    17: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a visible person/two-wheeler-shaped target near the booth; keep pending class review."),
    18: ("VEHICLE_PRESENT_KEEP", "A white vehicle is clipped by the right frame edge; retain despite truck-versus-car uncertainty."),
    19: ("CLEAR_FALSE_POSITIVE", "The two truck boxes span a fixed building facade, stairs, and foreground car; they do not outline a single truck. Remove only these two reviewed rows."),
    20: ("VEHICLE_PRESENT_KEEP", "A bus-like vehicle is visible through foliage in both frames; retain."),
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
            "recommended_action": "remove" if verdict == "CLEAR_FALSE_POSITIVE" else "keep",
        })
        item["verdict"] = verdict
        item["evidence"] = evidence
    OUT.write_text(json.dumps({
        "version": 153,
        "current_source_version_checked": 153,
        "outcomes": outcomes,
        "summary": {
            "reviewed_tracks": 20,
            "clear_false_positive_tracks": 1,
            "clear_false_positive_rows": 2,
            "removed_track": {"video": "huce_003", "track_id": 64},
            "all_ambiguous_candidates_kept": True,
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
