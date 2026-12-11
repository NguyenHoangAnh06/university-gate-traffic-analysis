"""Apply exact V168-reviewed false-positive suppressions and one class/ID fix."""

import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v167"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v169"
STAGING = ROOT / "botsort_by_class_60_repaired_v169.partial"
DECISION_FILE = ROOT / "gap_redetection_review" / "short_track_noise_decision_v169.json"


def find_exact(rows, op, *, remap=False):
    if remap:
        return [i for i, row in enumerate(rows)
                if row.get("track_id") == op["old_track_id"]
                and row.get("class") == op["old_class"]
                and row.get("xyxy") == op["exact_xyxy"]]
    return [i for i, row in enumerate(rows)
            if row.get("track_id") == op["track_id"]
            and row.get("class") == op["class"]
            and row.get("xyxy") == op["exact_xyxy"]]


def transform(record, video, frame, suppressions, remaps):
    rows = record["detections"]
    drop = set()
    changed = False
    for op in suppressions.get((video, frame), []):
        matches = find_exact(rows, op)
        if len(matches) != 1:
            raise AssertionError(f"Exact reviewed source missing/ambiguous at {video}:{frame}: {op}")
        drop.add(matches[0])
    if drop:
        record["detections"] = [row for i, row in enumerate(rows) if i not in drop]
        changed = True
    for op in remaps.get((video, frame), []):
        matches = find_exact(record["detections"], op, remap=True)
        if len(matches) != 1:
            raise AssertionError(f"Exact reviewed remap missing/ambiguous at {video}:{frame}: {op}")
        row = record["detections"][matches[0]]
        if any(i != matches[0] and other.get("track_id") == op["new_track_id"]
               for i, other in enumerate(record["detections"])):
            raise AssertionError(f"Remap target ID already exists in {video}:{frame}: {op['new_track_id']}")
        row["class"] = op["new_class"]
        row["track_id"] = op["new_track_id"]
        for name in op.get("remove_fields", []):
            row.pop(name, None)
        changed = True
    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
    return record, len(drop), len(remaps.get((video, frame), [])), changed


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V169 output or staging")
    decision = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (167, 169):
        raise AssertionError("Decision source/target version mismatch")
    suppressions = defaultdict(list)
    remaps = defaultdict(list)
    for op in decision["reviewed_suppressions"]:
        suppressions[(op["video"], int(op["frame"]))].append(op)
    for op in decision["reviewed_remap_operations"]:
        remaps[(op["video"], int(op["frame"]))].append(op)
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(files)}")
    STAGING.mkdir()
    frames = before_boxes = after_boxes = removed = remapped = 0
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
                    record, dropped, remapped_now, did_change = transform(record, video, frame, suppressions, remaps)
                    removed += dropped
                    remapped += remapped_now
                    if did_change:
                        changed.add((video, frame))
                    after_boxes += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        expected = (
            decision["expected_frame_count"], decision["expected_input_box_count"],
            decision["expected_removed_rows"], decision["expected_remapped_rows"],
            decision["expected_output_box_count"], decision["expected_changed_video_frame_pairs"],
        )
        actual = (frames, before_boxes, removed, remapped, after_boxes, len(changed))
        if actual != expected:
            raise AssertionError(f"Unexpected V169 totals: {actual} != {expected}")

        checked = checked_boxes = 0
        for source_path in files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before = json.loads(before_line)
                    expected_record, _, _, _ = transform(copy.deepcopy(before), video, frame, suppressions, remaps)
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
            "status": "passed", "version": 169, "parent_version": 167,
            "videos": len(files), "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed, "remapped_boxes": remapped,
            "changed_video_frame_pairs": len(changed), "decision_file": DECISION_FILE.name,
            "checks": [
                "only exact cross-reviewed fixed-patch car rows and exact wrong-class duplicate truck row were removed",
                "the exact VUTM001 frame-2709 row was remapped to continuous motorcycle ID83293; raw label preserved",
                "all 13 videos and canonical frame mappings retained",
                "all other detections and metadata exactly match V167",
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
