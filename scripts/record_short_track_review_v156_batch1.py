"""Record source-frame visual review of the V156 short-track batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v156_batch1"
SOURCE = BATCH / "review_candidates.json"

VERDICTS = {
    1: ("UNCERTAIN_KEEP", "Person-class box covers a small road user amid motorcycles; plausible rider/pedestrian, retain."),
    2: ("REAL_KEEP", "Small upright pedestrian is visible on the road edge in both frames, retain."),
    3: ("PARTIALLY_CLIPPED_VEHICLE_KEEP", "Motorcycle-class target is partly clipped at the frame edge, retain."),
    4: ("REAL_KEEP", "Person silhouette is visible among pedestrians and riders, retain."),
    5: ("REAL_KEEP", "Motorcycle is visible in traffic in both frames, retain."),
    6: ("UNCERTAIN_KEEP", "Low-light person-shaped target by the gate; no clear proof it is fixed background, retain."),
    7: ("REAL_KEEP", "Nighttime motorcycle is visible among traffic, retain."),
    8: ("PARTIALLY_CLIPPED_PERSON_KEEP", "Person is visible beside a parked motorcycle/tree in both frames, retain."),
    9: ("UNCERTAIN_KEEP", "Small person-class box at the roadside may be a distant pedestrian; retain."),
    10: ("VEHICLE_PRESENT_KEEP", "Car is present in the roadway and the box covers a plausible vehicle region, retain."),
    11: ("CLEAR_FALSE_POSITIVE", "Two nearly identical car boxes sit on the fixed white market umbrella at the left frame edge, not on a car; remove these two rows."),
    12: ("PARTIALLY_CLIPPED_PERSON_KEEP", "Person-class box is partly clipped at the image edge beside motorcycles; retain."),
    13: ("REAL_KEEP", "Person silhouette is visible in the sidewalk crowd across both frames, retain."),
    14: ("VEHICLE_PRESENT_KEEP", "Box overlaps a real motorcycle in the traffic stream, retain."),
    15: ("REAL_KEEP", "Person is visible beside a scooter in the source crop, retain."),
    16: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a small road user; likely class/scope question, not proven background noise."),
    17: ("CLASS_SCOPE_REVIEW_KEEP", "Bicycle-class box covers a small roadside object/two-wheeler-shaped target; retain without relabeling."),
    18: ("CLEAR_FALSE_POSITIVE", "Three consecutive truck boxes outline the same fixed blue information board and overlap pedestrians; no truck occupies the board. Remove these three rows."),
    19: ("VEHICLE_PRESENT_KEEP", "A red commercial/passenger vehicle is present in the road; retain and flag truck-versus-car class uncertainty."),
    20: ("VEHICLE_PRESENT_KEEP", "The box covers a white commercial vehicle; retain and flag bus-versus-van class uncertainty."),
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
    removals = [x for x in outcomes if x["verdict"] == "CLEAR_FALSE_POSITIVE"]
    (BATCH / "review_outcomes.json").write_text(json.dumps({
        "version": 156, "current_source_version_checked": 154,
        "outcomes": outcomes,
        "summary": {"reviewed_tracks": 20, "clear_false_positive_tracks": len(removals),
                    "clear_false_positive_rows": sum(len(x["frames"]) for x in removals),
                    "removed_tracks": [{"video": x["video"], "track_id": x["track_id"]} for x in removals]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# Short-track visual review batch V156\n\n"
        "- Reviewed 20 non-overlapping 1-5-box tracks on original frames and enlarged crops.\n"
        "- Two clear fixed-background false positives were found: VUTM001 car ID3326 (two boxes on a fixed white market umbrella) and NEU002 truck ID136 (three boxes on a fixed blue information board).\n"
        "- The five exact rows are proposed for removal in V157; all other 18 tracks are kept as real, clipped, uncertain, or class/scope review cases.\n"
        "- Large or low-confidence vehicle boxes were checked against the image; vehicles at the edge of frame were kept where an object is visible.\n\n"
        "This is a risk-ranked sample, not a visual review of every short track in V154.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
