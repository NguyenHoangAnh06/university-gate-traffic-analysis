"""Apply exact visual short-track false-positive removals to V152."""

import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v152"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v153"
STAGING = ROOT / "botsort_by_class_60_repaired_v153.partial"
DECISION_FILE = ROOT / "gap_redetection_review" / "short_track_noise_decision_v153.json"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V153 output or staging")
    decision = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (152, 153):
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
                        record["detections"] = [r for i, r in enumerate(rows) if i not in drop]
                        changed.add((video, frame))
                        removed += len(drop)
                    ids = [r.get("track_id") for r in record["detections"] if r.get("track_id") is not None]
                    if len(ids) != len(set(ids)):
                        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
                    after_boxes += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        if (frames, before_boxes, removed, after_boxes, len(changed)) != (
            26667, decision["expected_input_box_count"], decision["expected_removed_rows"],
            decision["expected_output_box_count"], decision["expected_changed_video_frame_pairs"]
        ):
            raise AssertionError(f"Unexpected totals {frames=} {before_boxes=} {removed=} {after_boxes=}")
        checked = checked_boxes = 0
        for path in files:
            video = path.stem
            with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected = copy.deepcopy(before)
                    for op in suppressions.get((video, frame), []):
                        match = [i for i, r in enumerate(expected["detections"])
                            if r.get("track_id") == op["track_id"] and r.get("class") == op["class"]
                            and r.get("xyxy") == op["exact_xyxy"]]
                        if len(match) != 1:
                            raise AssertionError(f"Independent reconstruction failed at {video}:{frame}")
                        del expected["detections"][match[0]]
                    if expected != after:
                        raise AssertionError(f"Unapproved output change at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed for {video}")
        if (checked, checked_boxes) != (26667, after_boxes):
            raise AssertionError("Independent reconstruction counts differ")

        audit = {
            "status": "passed", "version": 153, "parent_version": 152,
            "videos": 13, "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "exact approved source detections matched by video/frame/class/track/xyxy",
                "all 13 videos and 26,667 canonical frame mappings retained",
                "no duplicate tracked IDs in any output frame",
                "all frame metadata and nonapproved detections preserved exactly",
                "independent output reconstruction passed",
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
