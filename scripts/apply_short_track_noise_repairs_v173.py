"""Apply only the exact, cross-reviewed row suppressions from V171 to V173."""
import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v171"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v173"
STAGING = ROOT / "botsort_by_class_60_repaired_v173.partial"
DECISION_FILE = ROOT / "gap_redetection_review" / "short_track_noise_decision_v173.json"


def apply(record, video, frame, operations):
    rows = record["detections"]
    drop = set()
    for op in operations.get((video, frame), []):
        matched = [
            i for i, row in enumerate(rows)
            if row.get("track_id") == op["track_id"]
            and row.get("class") == op["class"]
            and row.get("xyxy") == op["exact_xyxy"]
            and row.get("conf") == op["exact_conf"]
        ]
        if len(matched) != 1:
            raise AssertionError(f"Exact reviewed source missing/ambiguous at {video}:{frame}: {op}")
        if matched[0] in drop:
            raise AssertionError(f"Duplicate suppression operation at {video}:{frame}: {op}")
        drop.add(matched[0])
    if drop:
        record["detections"] = [row for i, row in enumerate(rows) if i not in drop]
    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
    return record, len(drop)


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V173 output or staging")
    decision = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (171, 173):
        raise AssertionError("Decision source/target version mismatch")
    if len(decision["reviewed_suppressions"]) != decision["expected_removed_rows"]:
        raise AssertionError("Decision row count mismatch")

    operations = defaultdict(list)
    for op in decision["reviewed_suppressions"]:
        operations[(op["video"], int(op["frame"]))].append(op)
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(files)}")

    STAGING.mkdir()
    frames = before_boxes = after_boxes = removed = 0
    changed = set()
    try:
        for source_path in files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(
                "w", encoding="utf-8", newline="\n"
            ) as dst:
                for frame, line in enumerate(src):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {video}:{frame}")
                    before_boxes += len(record["detections"])
                    record, removed_now = apply(record, video, frame, operations)
                    removed += removed_now
                    if removed_now:
                        changed.add((video, frame))
                    after_boxes += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        expected = (
            decision["expected_frame_count"], decision["expected_input_box_count"],
            decision["expected_removed_rows"], decision["expected_output_box_count"],
            decision["expected_changed_video_frame_pairs"],
        )
        actual = (frames, before_boxes, removed, after_boxes, len(changed))
        if actual != expected:
            raise AssertionError(f"Unexpected V173 totals: {actual} != {expected}")

        checked = checked_boxes = 0
        for source_path in files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before = json.loads(before_line)
                    expected_record, _ = apply(copy.deepcopy(before), video, frame, operations)
                    after = json.loads(after_line)
                    if expected_record != after:
                        raise AssertionError(f"Unapproved change at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed for {video}")
        if (checked, checked_boxes) != (frames, after_boxes):
            raise AssertionError("Independent reconstruction totals differ")

        audit = {
            "status": "passed", "version": 173, "parent_version": 171,
            "videos": len(files), "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "only 69 exact reviewed detections were removed",
                "all 13 videos and canonical frame mappings were retained",
                "all other detections, IDs, classes, confidences, coordinates and metadata match V171",
                "independent reconstruction from V171 and the decision manifest passed",
            ],
        }
        for name in ("audit.json", "integrity_audit.json"):
            (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        STAGING.replace(OUTPUT)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    except Exception:
        if STAGING.exists():
            shutil.rmtree(STAGING)
        raise


if __name__ == "__main__":
    main()
