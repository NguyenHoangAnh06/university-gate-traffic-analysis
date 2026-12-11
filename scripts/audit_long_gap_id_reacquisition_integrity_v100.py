"""Verify V100 differs from V99 only by the reviewed track-ID merge."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v99"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v100"
VIDEO = "hust_002"
FROM_ID = 15361
TO_ID = 14413


def main():
    videos = frames = boxes = changed = 0
    per_video = {}
    for parent_path in sorted(PARENT.glob("*.jsonl")):
        child_path = OUTPUT / parent_path.name
        if not child_path.is_file():
            raise FileNotFoundError(child_path)
        videos += 1
        video_changed = 0
        with parent_path.open(encoding="utf-8") as parent_stream, child_path.open(encoding="utf-8") as child_stream:
            for frame_index, (parent_line, child_line) in enumerate(zip(parent_stream, child_stream)):
                parent = json.loads(parent_line)
                child = json.loads(child_line)
                if parent.get("canonical_frame_index") != child.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {parent_path.stem}:{frame_index}")
                p_rows = parent["detections"]
                expected_rows = [dict(row) for row in p_rows]
                if parent_path.stem == VIDEO:
                    keeper_count = sum(r.get("track_id") == TO_ID for r in expected_rows)
                    fragment_count = sum(r.get("track_id") == FROM_ID for r in expected_rows)
                    if keeper_count and fragment_count:
                        raise AssertionError(f"Same-frame ID collision before merge at {frame_index}")
                    if keeper_count > 1 or fragment_count > 1:
                        raise AssertionError(f"Repeated target ID boxes before merge at {frame_index}")
                    for row in expected_rows:
                        if row.get("track_id") == FROM_ID:
                            if row.get("class") != "motorcycle":
                                raise AssertionError(f"Unexpected source class at {frame_index}")
                            row["track_id"] = TO_ID
                            video_changed += 1
                if child["detections"] != expected_rows:
                    raise AssertionError(f"Unexpected annotation change at {parent_path.stem}:{frame_index}")
                if parent_path.stem == VIDEO and sum(r.get("track_id") == TO_ID for r in child["detections"]) > 1:
                    raise AssertionError(f"Repeated keeper ID boxes after merge at {frame_index}")
                if parent["detections"] != child["detections"]:
                    changed += video_changed - per_video.get(parent_path.stem, 0)
                boxes += len(p_rows)
                frames += 1
                per_video[parent_path.stem] = video_changed
            if parent_stream.readline() or child_stream.readline():
                raise AssertionError(f"Frame count changed in {parent_path.stem}")
        if parent_path.stem == VIDEO:
            if any(row.get("track_id") == FROM_ID for line in child_path.open(encoding="utf-8") for row in json.loads(line)["detections"]):
                raise AssertionError(f"Source ID {FROM_ID} remains in V100 {VIDEO}")
    if videos != 13 or frames != 26667 or boxes != 2174343 or changed != 71:
        raise AssertionError(f"Unexpected totals: videos={videos}, frames={frames}, boxes={boxes}, changed={changed}")
    report = {
        "status": "passed",
        "source_version": 99,
        "version": 100,
        "videos": videos,
        "frames": frames,
        "boxes": boxes,
        "changed_track_ids": changed,
        "changed_video": VIDEO,
        "from_track_id": FROM_ID,
        "to_track_id": TO_ID,
        "checks": [
            "all V99 annotations are unchanged except track_id 15361 remapped to 14413 in HUST_002",
            "no same-frame collision with keeper ID 14413 before the merge",
            "no ID 15361 observations remain in HUST_002 V100",
            "box, class, confidence, order, and frame mapping remain unchanged",
        ],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
