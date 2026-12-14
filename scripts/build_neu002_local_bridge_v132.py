"""Preflight the independently reviewed NEU002 local scooter bridge."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v131" / "neu_002.jsonl"
OUTPUT = ROOT / "gap_redetection_review" / "gap_bridge_decision_v132.json"
OLD_ID, KEEP_ID = 43777, 49225
FRAMES = list(range(1438, 1456))


def main():
    found = {}
    with SOURCE.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            if frame in FRAMES or frame in (1437, 1456):
                found[frame] = json.loads(line)["detections"]
            if frame > 1456:
                break
    if len(FRAMES) != 18 or any(frame not in found for frame in [1437, *FRAMES, 1456]):
        raise AssertionError("Missing expected source frames")
    left = [row for row in found[1437] if row.get("track_id") == OLD_ID and row.get("class") == "motorcycle"]
    right = [row for row in found[1456] if row.get("track_id") == KEEP_ID and row.get("class") == "motorcycle"]
    if len(left) != 1 or len(right) != 1:
        raise AssertionError("Expected old ID before and keeper ID after the local bridge")
    for frame in FRAMES:
        rows = found[frame]
        alt = [row for row in rows if row.get("track_id") == OLD_ID and row.get("class") == "motorcycle"]
        if len(alt) != 1 or any(row.get("track_id") == KEEP_ID for row in rows):
            raise AssertionError(f"Invalid or colliding source IDs at NEU002:{frame}")

    decision = {
        "source_version": 131,
        "target_version": 132,
        "reviewed_bridges": [{
            "video": "neu_002",
            "class": "motorcycle",
            "from_track_id": OLD_ID,
            "to_track_id": KEEP_ID,
            "left_frame": 1437,
            "frames": FRAMES,
            "right_frame": 1456,
            "expected_observations": len(FRAMES),
            "visual_review_status": "accepted_local_bridge_after_two_visual_reviews",
            "reviewers": ["round7 second review", "round7 independent follow-up"],
            "reason": "Same stationary dark scooter beside the red sign, with matching rider/scooter composition across the exact 18 frames. Nearby tracked IDs 47755 and 48655 belong to separate motorcycles. Remap only f1438–1455; do not merge ID 43777's earlier trajectory, whose identity was not reviewed.",
        }],
        "reviewed_suppressions": [],
        "association_remaps": [],
        "expected_remapped_observations": len(FRAMES),
        "expected_removed_rows": 0,
        "expected_remapped_associations": 0,
        "expected_changed_video_frame_pairs": len(FRAMES),
        "preflight": {
            "visual_reviews": 2,
            "source_observations": len(FRAMES),
            "same_frame_target_collisions": 0,
            "synthetic_boxes": 0,
            "older_track_history_merged": False,
        },
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "preflight_passed", "observations": len(FRAMES),
                      "changed_frames": len(FRAMES), "decision": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
