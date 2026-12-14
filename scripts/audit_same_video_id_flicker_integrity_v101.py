"""Verify V101 differs from V100 only by the reviewed VUTM_002 track-ID merge."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v100"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v101"
VIDEO = "vutm_002"
FROM_ID = 118
TO_ID = 1124
EXPECTED_FRAMES = list(range(931, 941)) + list(range(943, 953))


def main():
    videos = frames = boxes = changed = 0
    changed_frames = []
    for parent_path in sorted(PARENT.glob("*.jsonl")):
        child_path = OUTPUT / parent_path.name
        if not child_path.is_file():
            raise FileNotFoundError(child_path)
        videos += 1
        with parent_path.open(encoding="utf-8") as parent_stream, child_path.open(encoding="utf-8") as child_stream:
            for frame_index, (parent_line, child_line) in enumerate(zip(parent_stream, child_stream)):
                parent = json.loads(parent_line)
                child = json.loads(child_line)
                if parent.get("canonical_frame_index") != child.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {parent_path.stem}:{frame_index}")
                expected_rows = [dict(row) for row in parent["detections"]]
                frame_changed = 0
                if parent_path.stem == VIDEO:
                    keeper_count = sum(r.get("track_id") == TO_ID for r in expected_rows)
                    fragment_rows = [r for r in expected_rows if r.get("track_id") == FROM_ID]
                    if keeper_count and fragment_rows:
                        raise AssertionError(f"Same-frame ID collision before merge at {frame_index}")
                    if keeper_count > 1 or len(fragment_rows) > 1:
                        raise AssertionError(f"Repeated ID box before merge at {frame_index}")
                    for row in fragment_rows:
                        if row.get("class") != "car":
                            raise AssertionError(f"Unexpected source class at {frame_index}")
                        row["track_id"] = TO_ID
                        frame_changed += 1
                    if frame_changed:
                        changed_frames.append(frame_index)
                if child["detections"] != expected_rows:
                    raise AssertionError(f"Unexpected annotation change at {parent_path.stem}:{frame_index}")
                if parent_path.stem == VIDEO and sum(r.get("track_id") == TO_ID for r in child["detections"]) > 1:
                    raise AssertionError(f"Repeated keeper ID boxes after merge at {frame_index}")
                changed += frame_changed
                boxes += len(parent["detections"])
                frames += 1
            if parent_stream.readline() or child_stream.readline():
                raise AssertionError(f"Frame count changed in {parent_path.stem}")
        if parent_path.stem == VIDEO:
            with child_path.open(encoding="utf-8") as child_stream:
                if any(row.get("track_id") == FROM_ID for line in child_stream for row in json.loads(line)["detections"]):
                    raise AssertionError(f"Source ID {FROM_ID} remains in V101 {VIDEO}")

    if videos != 13 or frames != 26667 or boxes != 2174343 or changed != len(EXPECTED_FRAMES):
        raise AssertionError(f"Unexpected totals: videos={videos}, frames={frames}, boxes={boxes}, changed={changed}")
    if changed_frames != EXPECTED_FRAMES:
        raise AssertionError(f"Changed frames differ: {changed_frames}")

    report = {
        "status": "passed",
        "source_version": 100,
        "version": 101,
        "videos": videos,
        "frames": frames,
        "boxes": boxes,
        "changed_track_ids": changed,
        "changed_video": VIDEO,
        "from_track_id": FROM_ID,
        "to_track_id": TO_ID,
        "changed_frames": changed_frames,
        "checks": [
            "all V100 annotations are unchanged except track_id 118 remapped to 1124 in VUTM_002",
            "no same-frame collision with keeper ID 1124 before or after merge",
            "no ID 118 observations remain in VUTM_002 V101",
            "box, class, confidence, order, and frame mapping remain unchanged",
        ],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
