"""Verify V98 differs from V97 by exactly one confirmed duplicate removal."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v97"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v98"
TARGET_VIDEO = "vutm_001"
TARGET_FRAME = 1526
DROP_ID = 526


def main():
    videos = 0
    frames = 0
    boxes_before = boxes_after = 0
    differences = []
    for parent_path in sorted(PARENT.glob("*.jsonl")):
        child_path = OUTPUT / parent_path.name
        if not child_path.exists():
            raise FileNotFoundError(child_path)
        videos += 1
        with parent_path.open(encoding="utf-8") as pstream, child_path.open(encoding="utf-8") as cstream:
            for frame_index, (pline, cline) in enumerate(zip(pstream, cstream)):
                parent = json.loads(pline)
                child = json.loads(cline)
                if parent.get("canonical_frame_index") != child.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed: {parent_path.name}:{frame_index}")
                p_rows, c_rows = parent["detections"], child["detections"]
                boxes_before += len(p_rows)
                boxes_after += len(c_rows)
                if parent_path.stem == TARGET_VIDEO and frame_index == TARGET_FRAME:
                    expected = [row for row in p_rows if not (
                        row.get("track_id") == DROP_ID and row.get("class") == "truck"
                        and row["xyxy"] == [1494.0, 230.8, 1614.0, 313.2]
                    )]
                    if len(expected) != len(p_rows) - 1 or c_rows != expected:
                        raise AssertionError("V98 target frame does not contain exactly the reviewed deletion")
                    differences.append({"video": TARGET_VIDEO, "frame": TARGET_FRAME,
                                        "removed_track_id": DROP_ID})
                elif p_rows != c_rows:
                    raise AssertionError(f"Unexpected annotation change: {parent_path.stem}:{frame_index}")
                frames += 1
            if pstream.readline() or cstream.readline():
                raise AssertionError(f"Frame count changed: {parent_path.stem}")
    if videos != 13 or frames != 26667 or boxes_before != 2174347 or boxes_after != 2174346 or len(differences) != 1:
        raise AssertionError(f"Unexpected totals: videos={videos}, frames={frames}, boxes={boxes_before}->{boxes_after}, diffs={len(differences)}")
    report = {
        "status": "passed",
        "source_version": 97,
        "version": 98,
        "videos": videos,
        "frames": frames,
        "boxes_before": boxes_before,
        "boxes_after": boxes_after,
        "removed_boxes": 1,
        "checks": [
            "all V97 frames and detection order are unchanged except the target detection",
            "exactly the reviewed one-frame truck duplicate ID 526 was removed at VUTM_001 frame 1526",
            "all other videos and frames match V97 byte-for-byte at the parsed annotation level",
        ],
        "differences": differences,
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
