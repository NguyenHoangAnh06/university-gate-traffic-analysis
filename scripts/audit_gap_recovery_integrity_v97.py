"""Verify V97 differs from V96 only by the reviewed HUCE_003 car box."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review/tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v96"
DEST = ROOT / "botsort_by_class_60_repaired_v97"
EXPECTED = [1594.5, 695.5, 1614.5, 728.0]


def main():
    if len(list(SOURCE.glob("*.jsonl"))) != 13 or len(list(DEST.glob("*.jsonl"))) != 13:
        raise AssertionError("V96/V97 must each contain 13 videos")
    totals = Counter()
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        video = source_path.stem
        with source_path.open(encoding="utf-8") as old, (DEST / source_path.name).open(encoding="utf-8") as new:
            for frame_index, (old_line, new_line) in enumerate(zip(old, new, strict=True)):
                before, after = json.loads(old_line), json.loads(new_line)
                if before["canonical_frame_index"] != after["canonical_frame_index"]:
                    raise AssertionError(f"Frame order changed: {video}:{frame_index}")
                old_rows, new_rows = before["detections"], after["detections"]
                target = video == "huce_003" and frame_index == 155
                if len(new_rows) != len(old_rows) + int(target):
                    raise AssertionError(f"Unexpected box count: {video}:{frame_index}")
                if target:
                    if new_rows[:-1] != old_rows:
                        raise AssertionError("Existing HUCE_003 frame 155 annotations changed")
                    row = new_rows[-1]
                    if (row.get("class"), row.get("track_id"), row.get("xyxy"), row.get("track_repair")) != (
                            "car", 140, EXPECTED, "reviewed_bidirectional_template"):
                        raise AssertionError(f"Unexpected recovered car box: {row}")
                    if any(r.get("track_id") == 140 for r in old_rows):
                        raise AssertionError("Track 140 already existed at target frame")
                    totals["recovered_boxes"] += 1
                elif new_rows != old_rows:
                    raise AssertionError(f"Unexpected annotation changes: {video}:{frame_index}")
                totals["frames"] += 1
                totals["boxes"] += len(new_rows)
    if (totals["frames"], totals["boxes"], totals["recovered_boxes"]) != (26_667, 2_174_347, 1):
        raise AssertionError(f"Unexpected V97 totals: {dict(totals)}")
    report = {
        "status": "passed", "videos": 13, "frames": totals["frames"],
        "boxes": totals["boxes"], "recovered_boxes": totals["recovered_boxes"],
        "checks": [
            "all V96 annotations are unchanged",
            "exactly one car box with track ID 140 was added at HUCE_003 frame 155",
            "all other frames and videos match V96",
        ],
    }
    (DEST / "gap_integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
