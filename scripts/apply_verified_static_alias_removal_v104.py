"""Remove a visually confirmed static umbrella misclassified as a car."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v103"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v104"
VIDEO = "vutm_002"
TRACK_ID = 350
CLASS = "car"
EXPECTED_COUNT = 97
EXPECTED_FIRST = 144
EXPECTED_LAST = 297


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise RuntimeError(f"Expected 13 source videos, got {len(paths)}")
    OUTPUT.mkdir(parents=True)

    videos = frames = boxes = removed = 0
    removed_frames = []
    for source_path in paths:
        output_path = OUTPUT / source_path.name
        videos += 1
        with source_path.open(encoding="utf-8") as src, output_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise RuntimeError(f"Noncanonical frame: {source_path.name}:{frame_index}")
                rows = record["detections"]
                boxes += len(rows)
                kept = []
                for row in rows:
                    if source_path.stem == VIDEO and row.get("track_id") == TRACK_ID:
                        if row.get("class") != CLASS:
                            raise RuntimeError(f"Unexpected class for {VIDEO} ID {TRACK_ID}: {row}")
                        if row.get("rider_vehicle_track_id") is not None or row.get("bicycle_rider_track_id") is not None:
                            raise RuntimeError(f"Refusing to remove linked object track at {frame_index}")
                        removed_frames.append(frame_index)
                        removed += 1
                    else:
                        kept.append(row)
                record["detections"] = kept
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if videos != 13 or frames != 26667 or boxes != 2174335:
        raise RuntimeError(f"Unexpected source totals: videos={videos}, frames={frames}, boxes={boxes}")
    if removed != EXPECTED_COUNT or removed_frames[0] != EXPECTED_FIRST or removed_frames[-1] != EXPECTED_LAST:
        raise RuntimeError(f"Unexpected track lifetime: n={removed}, frames={removed_frames[:1]}..{removed_frames[-1:]}")
    if removed_frames != sorted(set(removed_frames)):
        raise RuntimeError("Repeated same-ID detections occur in a frame")

    audit = {
        "status": "created_pending_integrity_audit",
        "version": 104,
        "parent_version": 103,
        "video": VIDEO,
        "track_id": TRACK_ID,
        "class": CLASS,
        "observations_removed": removed,
        "first_frame": EXPECTED_FIRST,
        "last_frame": EXPECTED_LAST,
        "removed_frames": removed_frames,
        "evidence": {
            "review": "gap_redetection_review/static_object_review_v103_top_people_cars/review_notes.md",
            "visual_context": "gap_redetection_review/static_object_review_v103_top_people_cars/vutm_002_id350_detail.jpg",
            "notes": "Four source-frame crops across the full lifetime all show the same fixed market umbrella and pennant inside the car box; no car is present. The track has 97 observations, 4 audit samples, and no rider link.",
        },
        "counts": {"videos": videos, "frames": frames, "input_boxes": boxes, "output_boxes": boxes - removed},
        "notes": "Only the 97 detections of VUTM_002 car ID 350 were removed; all other rows were copied unchanged.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"videos": videos, "frames": frames, "input_boxes": boxes,
                      "output_boxes": boxes - removed, "removed": removed}, ensure_ascii=False))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
