"""Record source-frame visual review of the V155 short-track batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v155_batch1"
SOURCE = BATCH / "review_candidates.json"

VERDICTS = {
    1: ("UNCERTAIN_KEEP", "Person-class box covers a small road user amid motorcycles; plausible rider/pedestrian, retain."),
    2: ("REAL_KEEP", "Small upright pedestrian is visible walking along the roadway, retain."),
    3: ("PARTIALLY_CLIPPED_VEHICLE_KEEP", "Motorcycle-class target is partly clipped at the image edge; retain."),
    4: ("REAL_KEEP", "Person silhouette is visible among pedestrians and riders, retain."),
    5: ("UNCERTAIN_KEEP", "Low-light person box falls on a bright roadside/storefront area; a person is possible, but the crop does not prove a fixed-background false positive."),
    6: ("UNCERTAIN_KEEP", "Two adjacent tiny person boxes on the roadway could be a distant pedestrian; retain."),
    7: ("UNCERTAIN_KEEP", "Small person-shaped target against a bright facade/entrance; retain because a pedestrian is plausible and not disproven."),
    8: ("PARTIALLY_OCCLUDED_PERSON_KEEP", "Person-shaped target is visible beside the tree and parked motorcycle in both frames; retain."),
    9: ("UNCERTAIN_KEEP", "A person-shaped road user is plausible in the nighttime traffic; retain."),
    10: ("VEHICLE_PRESENT_KEEP", "A car is visible at the intersection and the box overlaps the vehicle region; retain."),
    11: ("REAL_KEEP", "Person silhouette is visible by the curb near the motorcycles, retain."),
    12: ("VEHICLE_PRESENT_KEEP", "Car is present at the roadside; retain the object."),
    13: ("UNCERTAIN_KEEP", "Low-confidence person boxes at the frame edge/tree may be an occluded pedestrian; retain."),
    14: ("REAL_KEEP", "Motorcycle is visible among the crossing traffic, retain."),
    15: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box stays at the guard-booth base; a parked two-wheeler is possible, so retain pending a clearer frame."),
    16: ("REAL_KEEP", "A standing person is clearly visible in the enlarged crop next to the scooter and sign; retain."),
    17: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a small roadside object that may be a parked bicycle or a person; retain without relabeling."),
    18: ("VEHICLE_PRESENT_KEEP", "Large white commercial vehicle is present behind the tree; retain and flag truck-versus-van class uncertainty."),
    19: ("VEHICLE_PRESENT_KEEP", "Dark commercial/passenger vehicle is present at the right edge; retain and flag class uncertainty."),
    20: ("VEHICLE_PRESENT_KEEP", "The box encloses a white commercial vehicle in the roadway; retain and flag bus-versus-van class uncertainty."),
}


def main():
    candidates = json.loads(SOURCE.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 candidates, got {len(candidates)}")
    outcomes = []
    for item in candidates:
        verdict, evidence = VERDICTS[int(item["review_index"])]
        outcomes.append({
            "review_index": item["review_index"], "video": item["video"],
            "track_id": item["track_id"], "class": item["class"],
            "frames": item["frames"], "boxes": item["boxes"],
            "verdict": verdict, "evidence": evidence, "recommended_action": "keep",
        })
        item["verdict"] = verdict
        item["evidence"] = evidence
    (BATCH / "review_outcomes.json").write_text(json.dumps({
        "version": 155, "current_source_version_checked": 154,
        "outcomes": outcomes,
        "summary": {"reviewed_tracks": 20, "clear_false_positive_tracks": 0,
                    "removed_track_count": 0, "all_candidates_kept": True},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# Short-track visual review batch V155\n\n"
        "- Reviewed 20 non-overlapping 1-5-box tracks on the original frames and enlarged crops.\n"
        "- No candidate was a clearly proven fixed-background false positive. Plausible clipped or partially occluded road users were kept.\n"
        "- PTIT002 bicycle ID 1193 stays at the guard-booth base; it may be a parked two-wheeler, so it was retained as ambiguous.\n"
        "- Several vehicle-class labels (truck/bus versus van/car) remain object-present class questions, not deletion candidates.\n\n"
        "This is a ranked sample, not a visual review of all short tracks in V154.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
