"""Verify V96 differs from V95 only by the two reviewed gap boxes."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review/tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v95"
DEST = ROOT / "botsort_by_class_60_repaired_v96"
EXPECTED = {
    469: [221.9, 451.62, 258.94, 504.79],
    470: [221.9, 452.0, 258.15, 504.5],
}


def main():
    if len(list(SOURCE.glob("*.jsonl"))) != 13 or len(list(DEST.glob("*.jsonl"))) != 13:
        raise AssertionError("V95/V96 must each contain 13 videos")
    totals = Counter()
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        video = source_path.stem
        with source_path.open(encoding="utf-8") as old, (DEST / source_path.name).open(encoding="utf-8") as new:
            for frame_index, (old_line, new_line) in enumerate(zip(old, new, strict=True)):
                before, after = json.loads(old_line), json.loads(new_line)
                if before["canonical_frame_index"] != after["canonical_frame_index"]:
                    raise AssertionError(f"Frame order changed: {video}:{frame_index}")
                old_rows, new_rows = before["detections"], after["detections"]
                expected_addition = video == "huce_001" and frame_index in EXPECTED
                if len(new_rows) != len(old_rows) + int(expected_addition):
                    raise AssertionError(f"Unexpected box count change: {video}:{frame_index}")
                if expected_addition:
                    if new_rows[:-1] != old_rows:
                        raise AssertionError(f"Existing detections changed: {video}:{frame_index}")
                    row = new_rows[-1]
                    method = ("reviewed_bidirectional_optical_flow" if frame_index == 469
                              else "reviewed_bidirectional_template")
                    if (row.get("class"), row.get("track_id"), row.get("xyxy"), row.get("track_repair")) != (
                            "motorcycle", 73, EXPECTED[frame_index], method):
                        raise AssertionError(f"Unexpected recovered row: {video}:{frame_index}:{row}")
                    if any(r.get("track_id") == 73 for r in old_rows):
                        raise AssertionError(f"Track 73 already existed in target frame {frame_index}")
                    totals["recovered_boxes"] += 1
                elif new_rows != old_rows:
                    raise AssertionError(f"Unexpected annotation changes: {video}:{frame_index}")
                totals["frames"] += 1
                totals["boxes"] += len(new_rows)

    if (totals["frames"], totals["boxes"], totals["recovered_boxes"]) != (26_667, 2_174_346, 2):
        raise AssertionError(f"Unexpected V96 totals: {dict(totals)}")
    report = {
        "status": "passed",
        "videos": 13,
        "frames": totals["frames"],
        "boxes": totals["boxes"],
        "recovered_boxes": totals["recovered_boxes"],
        "checks": [
            "all existing annotations in V95 are unchanged",
            "exactly two motorcycle boxes with track ID 73 were added at HUCE_001 frames 469 and 470",
            "all other frames and videos match V95",
        ],
    }
    (DEST / "gap_integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
