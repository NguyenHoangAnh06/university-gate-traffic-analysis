"""Verify V104 differs from V103 only by removal of one false-positive track."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v103"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v104"
VIDEO = "vutm_002"
TRACK_ID = 350
CLASS = "car"


def main():
    videos = frames = input_boxes = output_boxes = removed = 0
    removed_frames = []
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
                expected = []
                for row in parent["detections"]:
                    if parent_path.stem == VIDEO and row.get("track_id") == TRACK_ID:
                        if row.get("class") != CLASS:
                            raise AssertionError(f"Unexpected class for removed row at {frame_index}")
                        removed_frames.append(frame_index)
                        removed += 1
                        continue
                    expected.append(row)
                if child["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation change at {parent_path.stem}:{frame_index}")
                input_boxes += len(parent["detections"])
                output_boxes += len(child["detections"])
                frames += 1
            if parent_stream.readline() or child_stream.readline():
                raise AssertionError(f"Frame count changed in {parent_path.stem}")
        if parent_path.stem == VIDEO:
            with child_path.open(encoding="utf-8") as child_stream:
                if any(row.get("track_id") == TRACK_ID for line in child_stream for row in json.loads(line)["detections"]):
                    raise AssertionError(f"ID {TRACK_ID} remains in V104")

    if videos != 13 or frames != 26667 or input_boxes != 2174335 or output_boxes != 2174238 or removed != 97:
        raise AssertionError(f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=} {removed=}")
    if not removed_frames or removed_frames[0] != 144 or removed_frames[-1] != 297 or len(set(removed_frames)) != 97:
        raise AssertionError("Removed frame list does not match the reviewed ID lifetime")

    report = {
        "status": "passed",
        "source_version": 103,
        "version": 104,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_false_positive_observations": removed,
        "removed_video": VIDEO,
        "removed_track_id": TRACK_ID,
        "removed_class": CLASS,
        "removed_frames": removed_frames,
        "checks": [
            "V104 differs from V103 only by removing car ID 350 from VUTM_002",
            "all other detection rows, boxes, classes, confidence, order, and frame mapping are unchanged",
            "all 97 removed observations belong to the visually reviewed lifetime of ID 350",
            "no ID 350 detections remain in VUTM_002 V104",
        ],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
