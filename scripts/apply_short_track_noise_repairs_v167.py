"""Apply only the exact cross-reviewed V166 short-track false positives."""

import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v165"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v167"
STAGING = ROOT / "botsort_by_class_60_repaired_v167.partial"
DECISION_FILE = ROOT / "gap_redetection_review" / "short_track_noise_decision_v167.json"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V167 output or staging")
    decision = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (165, 167):
        raise AssertionError("Decision source/target version mismatch")
    suppressions = defaultdict(list)
    for op in decision["reviewed_suppressions"]:
        suppressions[(op["video"], int(op["frame"]))].append(op)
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
                    rows = record["detections"]
                    before_boxes += len(rows)
                    drop = set()
                    for op in suppressions.get((video, frame), []):
                        matched = [i for i, row in enumerate(rows)
                                   if row.get("track_id") == op["track_id"]
                                   and row.get("class") == op["class"]
                                   and row.get("xyxy") == op["exact_xyxy"]]
                        if len(matched) != 1:
                            raise AssertionError(f"Exact reviewed source missing/ambiguous at {video}:{frame}: {op}")
                        drop.add(matched[0])
                    if drop:
                        record["detections"] = [row for i, row in enumerate(rows) if i not in drop]
                        changed.add((video, frame))
                        removed += len(drop)
                    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
                    if len(ids) != len(set(ids)):
                        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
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
            raise AssertionError(f"Unexpected V167 totals: {actual} != {expected}")

        checked = checked_boxes = 0
        for source_path in files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected_record = copy.deepcopy(before)
                    for op in suppressions.get((video, frame), []):
                        match = [i for i, row in enumerate(expected_record["detections"])
                                 if row.get("track_id") == op["track_id"] and row.get("class") == op["class"]
                                 and row.get("xyxy") == op["exact_xyxy"]]
                        if len(match) != 1:
                            raise AssertionError("Independent reconstruction lost a reviewed row")
                        del expected_record["detections"][match[0]]
                    if expected_record != after:
                        raise AssertionError(f"Unapproved change at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed for {video}")
        if (checked, checked_boxes) != (frames, after_boxes):
            raise AssertionError("Independent reconstruction totals differ")

        audit = {
            "status": "passed", "version": 167, "parent_version": 165,
            "videos": len(files), "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed), "decision_file": DECISION_FILE.name,
            "checks": [
                "only the two exact cross-reviewed V166 false-positive rows were removed",
                "all 13 videos and canonical frame mappings retained",
                "all nonapproved detections and metadata exactly match V165",
                "independent reconstruction passed",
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
