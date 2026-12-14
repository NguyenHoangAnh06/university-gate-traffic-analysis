"""Create a visually reviewed four-frame ID reacquisition decision for V124."""

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v123" / "neu_001.jsonl"
OUTPUT = GAP / "neu001_gap_alias_decision_v124.json"
VIDEO = "neu_001"
OLD_ID = 14437
KEEP_ID = 8149
FRAMES = [387, 388, 389, 390]


def center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    rows_by_frame = {}
    old_observations, keeper_observations = [], []
    old_links = []
    frame_count = 0
    with SOURCE.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame_index:
                raise AssertionError(f"Noncanonical frame {frame_index}")
            frame_count += 1
            rows = record["detections"]
            old = [row for row in rows if row.get("track_id") == OLD_ID]
            keeper = [row for row in rows if row.get("track_id") == KEEP_ID]
            if old:
                if len(old) != 1 or old[0].get("class") != "motorcycle":
                    raise AssertionError(f"Unexpected old-ID row at {frame_index}")
                old_observations.append({"frame": frame_index, "box": old[0]["xyxy"], "conf": old[0]["conf"]})
            if keeper:
                if len(keeper) != 1 or keeper[0].get("class") != "motorcycle":
                    raise AssertionError(f"Unexpected keeper row at {frame_index}")
                keeper_observations.append({"frame": frame_index, "box": keeper[0]["xyxy"], "conf": keeper[0]["conf"]})
            if frame_index in {386, *FRAMES, 391}:
                rows_by_frame[frame_index] = rows
            for row in rows:
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == OLD_ID:
                        old_links.append({"frame": frame_index, "track_id": row.get("track_id"), "field": field})
    if frame_count != 1809:
        raise AssertionError(f"Unexpected NEU_001 frame count: {frame_count}")
    if [item["frame"] for item in old_observations] != FRAMES:
        raise AssertionError(f"ID {OLD_ID} observations differ from reviewed frames")
    if old_links:
        raise AssertionError(f"Unexpected rider links to old ID: {old_links}")
    if not any(item["frame"] == 391 for item in keeper_observations):
        raise AssertionError("Keeper ID is missing at the observed continuation boundary")
    for frame_index in FRAMES:
        rows = rows_by_frame[frame_index]
        if any(row.get("track_id") == KEEP_ID for row in rows):
            raise AssertionError(f"Old and keeper IDs co-occur at {frame_index}")
    old_box = next(item["box"] for item in old_observations if item["frame"] == 390)
    right_box = next(row["xyxy"] for row in rows_by_frame[391] if row.get("track_id") == KEEP_ID)
    endpoint_distances = {
        "old_last_to_keeper_first_px": round(math.dist(center(old_box), center(right_box)), 2),
    }
    decision = {
        "source_version": 123, "target_version": 124,
        "video": VIDEO, "class": "motorcycle",
        "from_track_id": OLD_ID, "to_track_id": KEEP_ID,
        "frames": FRAMES,
        "observations": len(FRAMES),
        "evidence": [
            "gap_redetection_review/newly_short_tracks_v123_review/newly_short_tracklets.jpg",
            "gap_redetection_review/nested_same_class_followup_v122/page_03.jpg",
        ],
        "review_status": "medium_high_confidence_same_object",
        "reason": "The four-frame ID 14437 fragment immediately precedes the persistent ID 8149 detections on the same stationary curbside motorcycle/rider. The yellow-green backpack, curb position and neighboring pedestrian persist; the boxes transition without an ID collision.",
        "endpoint_center_distances_px": endpoint_distances,
        "rider_link_remaps": [],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "frames": FRAMES,
        "old_observations": len(old_observations), "keeper_observations": len(keeper_observations),
        "endpoint_center_distances_px": endpoint_distances,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
