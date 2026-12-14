"""Verify V99 differs from V98 only by the three approved untracked-box removals."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v98"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v99"
ACTIONS = [
    ("hust_003", 1728, "car", 0.2598, [698.0, 411.5, 877.0, 490.0]),
    ("hust_003", 1758, "car", 0.3259, [966.0, 409.0, 1062.0, 495.0]),
    ("neu_001", 10, "motorcycle", 0.2268, [678.0, 625.5, 740.0, 682.5]),
]
EXPECTED = {(v, f): (c, conf, xyxy) for v, f, c, conf, xyxy in ACTIONS}


def main():
    videos = frames = boxes_before = boxes_after = 0
    differences = []
    for parent_path in sorted(PARENT.glob("*.jsonl")):
        child_path = OUTPUT / parent_path.name
        if not child_path.exists():
            raise FileNotFoundError(child_path)
        videos += 1
        with parent_path.open(encoding="utf-8") as pstream, child_path.open(encoding="utf-8") as cstream:
            for frame_index, (pline, cline) in enumerate(zip(pstream, cstream)):
                parent, child = json.loads(pline), json.loads(cline)
                if parent.get("canonical_frame_index") != child.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed: {parent_path.name}:{frame_index}")
                p_rows, c_rows = parent["detections"], child["detections"]
                boxes_before += len(p_rows)
                boxes_after += len(c_rows)
                key = (parent_path.stem, frame_index)
                if key in EXPECTED:
                    cls, conf, xyxy = EXPECTED[key]
                    expected = [row for row in p_rows if not (
                        row.get("track_id") is None and row.get("class") == cls
                        and row.get("conf") == conf and row.get("xyxy") == xyxy
                    )]
                    if len(expected) != len(p_rows) - 1 or c_rows != expected:
                        raise AssertionError(f"Unexpected edit at {key}")
                    differences.append({"video": key[0], "frame": key[1]})
                elif p_rows != c_rows:
                    raise AssertionError(f"Unexpected annotation change: {key}")
                frames += 1
            if pstream.readline() or cstream.readline():
                raise AssertionError(f"Frame count changed: {parent_path.stem}")
    if videos != 13 or frames != 26667 or boxes_before != 2174346 or boxes_after != 2174343 or len(differences) != 3:
        raise AssertionError(f"Unexpected totals: videos={videos}, frames={frames}, boxes={boxes_before}->{boxes_after}, diffs={len(differences)}")
    report = {
        "status": "passed",
        "source_version": 98,
        "version": 99,
        "videos": videos,
        "frames": frames,
        "boxes_before": boxes_before,
        "boxes_after": boxes_after,
        "removed_boxes": 3,
        "checks": [
            "all V98 annotations are unchanged except the three approved untracked duplicates",
            "two car duplicates removed at HUST_003 frames 1728 and 1758",
            "one motorcycle duplicate removed at NEU_001 frame 10",
        ],
        "differences": differences,
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
