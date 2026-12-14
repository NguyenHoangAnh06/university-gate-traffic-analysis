"""Record source-frame visual review of the V160 short-track batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v160_batch1"
SOURCE = BATCH / "review_candidates.json"

VERDICTS = {
    1: ("UNCERTAIN_KEEP", "Person-class target is among roadway traffic; a rider/pedestrian is plausible, retain."),
    2: ("REAL_KEEP", "A pedestrian-sized silhouette is visible near the traffic stream, retain."),
    3: ("UNCERTAIN_KEEP", "Low-light person boxes are plausible pedestrians/riders; no fixed-object evidence, retain."),
    4: ("UNCERTAIN_KEEP", "Small person boxes by the roadway may be pedestrians, retain."),
    5: ("REAL_KEEP", "A person is visible between the tree and parked vehicle, retain."),
    6: ("REAL_KEEP", "A person is visible by the curb in both frames, retain."),
    7: ("REAL_KEEP", "A person is visible among vehicles near the sidewalk, retain."),
    8: ("VEHICLE_PRESENT_KEEP", "Motorcycle is visible near the gate/tree; retain."),
    9: ("REAL_KEEP", "Motorcycle/rider is visible in nighttime traffic, retain."),
    10: ("VEHICLE_PRESENT_KEEP", "Car is visible at the roadside; retain."),
    11: ("VEHICLE_PRESENT_KEEP", "A real two-wheeler is visible behind the white car; retain."),
    12: ("VEHICLE_PRESENT_KEEP", "A car is present at the roadside; retain."),
    13: ("REAL_KEEP", "Motorcycle and rider are visible in the sidewalk crowd, retain."),
    14: ("VEHICLE_PRESENT_KEEP", "A two-wheeler is visible by the right-side structure, retain."),
    15: ("REAL_KEEP", "A person is visible beside the scooter and sign structure in both frames, retain."),
    16: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a small road user; class/scope uncertain, retain without relabeling."),
    17: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a small road user in traffic, retain pending class review."),
    18: ("UNCERTAIN_KEEP", "Tiny truck-class target is partly clipped at the frame edge; a vehicle is plausible, retain."),
    19: ("VEHICLE_PRESENT_KEEP", "A commercial vehicle is visible on the road, retain."),
    20: ("CLEAR_FALSE_POSITIVE", "All three bus boxes sit on the same stationary blue information board; no bus is inside the box. Remove these three rows."),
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
        "version": 160, "current_source_version_checked": 159,
        "outcomes": outcomes,
        "summary": {"reviewed_tracks": 20, "clear_false_positive_tracks": len(removed),
                    "clear_false_positive_rows": sum(len(item["frames"]) for item in removed),
                    "removed_tracks": [{"video": item["video"], "track_id": item["track_id"]} for item in removed]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# Short-track visual review batch V160\n\n"
        "- Reviewed 20 non-overlapping 1-5-box tracks on source frames and enlarged crops.\n"
        "- One clear fixed-background false positive: NEU001 bus ID51, three boxes on the same blue information board.\n"
        "- The three exact rows are proposed for removal in V161. Other candidates were kept as plausible road users, clipped/occluded vehicles, or class/scope questions.\n\n"
        "This is a risk-ranked sample, not a visual review of every short track in V159.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
