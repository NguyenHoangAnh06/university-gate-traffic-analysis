"""Apply exact visually approved short-track false-positive removals to V150."""

import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v150"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v151"
STAGING = ROOT / "botsort_by_class_60_repaired_v151.partial"
DECISION_FILE = ROOT / "gap_redetection_review" / "short_track_noise_decision_v151.json"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V151 output or staging")
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    decision = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (150, 151):
        raise AssertionError("Decision source/target version mismatch")

    suppressions = defaultdict(list)
    for op in decision["reviewed_suppressions"]:
        required = ("video", "frame", "class", "track_id", "exact_xyxy")
        if any(field not in op for field in required):
            raise AssertionError(f"Incomplete suppression: {op}")
        suppressions[(op["video"], int(op["frame"]))].append(op)
    if len({(x["video"], x["frame"], x["track_id"]) for x in decision["reviewed_suppressions"]}) != len(decision["reviewed_suppressions"]):
        raise AssertionError("Decision has duplicate suppression keys")

    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, got {len(files)}")
    STAGING.mkdir()
    frames = input_boxes = output_boxes = removed = 0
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
                    before = record["detections"]
                    input_boxes += len(before)
                    ops = suppressions.get((video, frame), [])
                    drop = set()
                    for op in ops:
                        matched = [i for i, row in enumerate(before)
                            if row.get("track_id") == op["track_id"]
                            and row.get("class") == op["class"]
                            and row.get("xyxy") == op["exact_xyxy"]]
                        if len(matched) != 1:
                            raise AssertionError(f"Exact reviewed row missing/ambiguous at {video}:{frame}: {op}")
                        drop.add(matched[0])
                    if drop:
                        record["detections"] = [row for i, row in enumerate(before) if i not in drop]
                        changed.add((video, frame))
                        removed += len(drop)
                    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
                    if len(ids) != len(set(ids)):
                        raise AssertionError(f"Duplicate track ID remains at {video}:{frame}")
                    output_boxes += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        if (frames, input_boxes, removed, output_boxes) != (
            26667, decision["expected_input_box_count"],
            decision["expected_removed_rows"], decision["expected_output_box_count"]
        ):
            raise AssertionError(f"Unexpected totals: frames={frames}, boxes={input_boxes}->{output_boxes}, removed={removed}")
        if len(changed) != decision["expected_changed_video_frame_pairs"]:
            raise AssertionError("Changed frame count differs from decision")

        checked = checked_boxes = 0
        for source_path in files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected = copy.deepcopy(before)
                    ops = suppressions.get((video, frame), [])
                    for op in ops:
                        matches = [i for i, row in enumerate(expected["detections"])
                            if row.get("track_id") == op["track_id"] and row.get("class") == op["class"]
                            and row.get("xyxy") == op["exact_xyxy"]]
                        if len(matches) != 1:
                            raise AssertionError(f"Independent reconstruction mismatch at {video}:{frame}")
                        del expected["detections"][matches[0]]
                    if expected != after:
                        raise AssertionError(f"Output includes unapproved changes at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed in {video}")
        if (checked, checked_boxes) != (26667, output_boxes):
            raise AssertionError("Independent reconstruction totals differ")

        audit = {
            "status": "passed", "version": 151, "parent_version": 150,
            "videos": 13, "frames": frames, "input_boxes": input_boxes,
            "output_boxes": output_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "exact reviewed video/frame/class/track/xyxy matched for every removal",
                "all 13 videos and 26,667 canonical frame mappings retained",
                "no duplicate tracked ID exists in any output frame",
                "all nonapproved detections and frame metadata exactly match V150",
                "staged output independently reconstructed from V150 and the decision",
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
