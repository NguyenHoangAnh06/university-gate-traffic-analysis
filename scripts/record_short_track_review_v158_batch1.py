"""Record source-frame visual review of the V158 short-track batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v158_batch1"
SOURCE = BATCH / "review_candidates.json"

VERDICTS = {
    1: ("UNCERTAIN_KEEP", "Person-class box covers a small road user among parked and moving motorcycles; retain."),
    2: ("UNCERTAIN_KEEP", "Tiny motorcycle-class target on the roadway; image does not prove it is a fixed object."),
    3: ("UNCERTAIN_KEEP", "Low-light person-shaped target beside tree/road traffic; retain because a pedestrian is plausible."),
    4: ("REAL_KEEP", "Small motorcycle-shaped road user is visible in the traffic lane, retain."),
    5: ("REAL_KEEP", "Person is visible among the intersection traffic, retain."),
    6: ("VEHICLE_PRESENT_KEEP", "A two-wheeler is parked beside the red platform; retain the real object despite motorcycle-versus-bicycle ambiguity."),
    7: ("REAL_KEEP", "A person is visible in the sidewalk/traffic group in both frames, retain."),
    8: ("VEHICLE_PRESENT_KEEP", "A two-wheeler is visible near the roadside canopy in both frames, retain."),
    9: ("REAL_KEEP", "Motorcycle/rider is visible in the nighttime traffic in both frames, retain."),
    10: ("UNCERTAIN_KEEP", "Tiny car-class box overlaps a plausible road vehicle; retain pending localization review."),
    11: ("VEHICLE_PRESENT_KEEP", "Car is visible among traffic; retain."),
    12: ("REAL_KEEP", "A person's head and upper body are visible behind the white car roof, retain."),
    13: ("REAL_KEEP", "Motorcycle is visible at the crosswalk/road edge in both frames, retain."),
    14: ("CLEAR_FALSE_POSITIVE", "Two person boxes fall on the red rear lamp/reflector at the back of a black van; no person silhouette occupies them. Remove these two rows."),
    15: ("UNCERTAIN_KEEP", "Motorcycle-class box is partly occluded by roadside tree/sign structures; a two-wheeler remains plausible, retain."),
    16: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box overlaps a small road user in the nighttime traffic; retain without relabeling."),
    17: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box overlaps a small road user near the crossing; class/scope is uncertain, retain."),
    18: ("VEHICLE_PRESENT_KEEP", "High-resolution crop shows the rear of a real vehicle behind the overpass columns; retain despite truck-versus-van uncertainty."),
    19: ("VEHICLE_PRESENT_KEEP", "A road vehicle is visible inside the truck-class box; retain and flag class uncertainty."),
    20: ("VEHICLE_PRESENT_KEEP", "A bus/van is visible behind the tree in both frames, retain."),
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
            "verdict": verdict, "evidence": evidence,
            "recommended_action": "remove" if verdict == "CLEAR_FALSE_POSITIVE" else "keep",
        })
        item["verdict"] = verdict
        item["evidence"] = evidence
    removed = [item for item in outcomes if item["verdict"] == "CLEAR_FALSE_POSITIVE"]
    (BATCH / "review_outcomes.json").write_text(json.dumps({
        "version": 158, "current_source_version_checked": 157,
        "outcomes": outcomes,
        "summary": {"reviewed_tracks": 20, "clear_false_positive_tracks": len(removed),
                    "clear_false_positive_rows": sum(len(item["frames"]) for item in removed),
                    "removed_tracks": [{"video": item["video"], "track_id": item["track_id"]} for item in removed]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# Short-track visual review batch V158\n\n"
        "- Reviewed 20 non-overlapping 1-5-box tracks using source frames and enlarged crops.\n"
        "- One clear false positive: HUST002 person ID5106 (two boxes on the red rear lamp/reflector of a black van).\n"
        "- Proposed removal is limited to those two rows in V159.\n"
        "- VUTM001 truck ID706 was initially suspicious, but the crop shows the rear of a real vehicle behind an overpass pillar; it was kept.\n"
        "- Other candidates were kept as plausible road users, clipped/occluded objects, or class/scope questions.\n\n"
        "This risk-ranked sample does not mean all short tracks in V157 have been visually reviewed.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
