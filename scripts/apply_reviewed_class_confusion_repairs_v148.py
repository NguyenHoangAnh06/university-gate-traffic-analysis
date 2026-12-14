"""Apply exact reviewed recurrent class/ID and false-positive repairs to V147."""

import copy
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v147"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v148"
STAGING = ROOT / "botsort_by_class_60_repaired_v148.partial"
DECISION_FILE = ROOT / "gap_redetection_review" / "class_confusion_decision_v148.json"
EXPECTED_VIDEOS = 13
EXPECTED_FRAMES = 26667
EXPECTED_BOXES = 2164348


def _validate_id(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AssertionError(f"{field} must be a nonnegative integer: {value!r}")
    return value


def _validate_xyxy(value, field):
    if (not isinstance(value, list) or len(value) != 4
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise AssertionError(f"{field} must be four finite numbers: {value!r}")
    return value


def _operations(decision):
    remaps = defaultdict(list)
    suppressions = defaultdict(list)
    for op in decision["reviewed_class_remaps"]:
        required = ("video", "frame", "from_class", "to_class", "from_id", "to_id",
                    "exact_xyxy", "track_repair")
        if any(field not in op for field in required):
            raise AssertionError(f"Incomplete class remap: {op}")
        _validate_id(op["from_id"], "from_id")
        _validate_id(op["to_id"], "to_id")
        _validate_xyxy(op["exact_xyxy"], "remap exact_xyxy")
        if (not op["from_class"] or not op["to_class"]
                or (op["from_class"] == op["to_class"] and op["from_id"] == op["to_id"])):
            raise AssertionError(f"Invalid no-op remap: {op}")
        if not isinstance(op["track_repair"], str) or not op["track_repair"]:
            raise AssertionError(f"Missing repair marker: {op}")
        key = (op["video"], op["frame"])
        remaps[key].append(op)
    for op in decision["reviewed_suppressions"]:
        required = ("video", "frame", "class", "track_id", "exact_xyxy")
        if any(field not in op for field in required):
            raise AssertionError(f"Incomplete suppression: {op}")
        _validate_id(op["track_id"], "suppression track_id")
        _validate_xyxy(op["exact_xyxy"], "suppression exact_xyxy")
        key = (op["video"], op["frame"])
        suppressions[key].append(op)
    for key in set(remaps) & set(suppressions):
        remapped_rows = {(x["from_id"], x["from_class"], tuple(x["exact_xyxy"])) for x in remaps[key]}
        removed_rows = {(x["track_id"], x["class"], tuple(x["exact_xyxy"])) for x in suppressions[key]}
        if remapped_rows & removed_rows:
            raise AssertionError(f"One row cannot be corrected and suppressed at {key}")
    return remaps, suppressions


def _apply(record, remaps, suppressions, video, frame):
    rows = record["detections"]
    ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate tracked source ID at {video}:{frame}")
    actions = {}
    for op in remaps:
        matches = [i for i, row in enumerate(rows)
                   if row.get("track_id") == op["from_id"]
                   and row.get("class") == op["from_class"]
                   and row.get("xyxy") == op["exact_xyxy"]]
        if len(matches) != 1:
            raise AssertionError(f"Exact class-remap source missing/ambiguous at {video}:{frame}: {op}")
        index = matches[0]
        if index in actions:
            raise AssertionError(f"Multiple edits target one source row at {video}:{frame}")
        actions[index] = ("remap", op)
    for op in suppressions:
        matches = [i for i, row in enumerate(rows)
                   if row.get("track_id") == op["track_id"]
                   and row.get("class") == op["class"]
                   and row.get("xyxy") == op["exact_xyxy"]]
        if len(matches) != 1:
            raise AssertionError(f"Exact suppression source missing/ambiguous at {video}:{frame}: {op}")
        index = matches[0]
        if index in actions:
            raise AssertionError(f"Multiple edits target one source row at {video}:{frame}")
        actions[index] = ("suppress", op)
    remapped = removed = class_corrected = 0
    for index, (kind, op) in actions.items():
        if kind == "remap":
            row = rows[index]
            row["track_id"] = op["to_id"]
            row["class"] = op["to_class"]
            row["track_repair"] = op["track_repair"]
            remapped += op["from_id"] != op["to_id"]
            class_corrected += op["from_class"] != op["to_class"]
        else:
            removed += 1
    if actions:
        record["detections"] = [row for index, row in enumerate(rows)
                                 if actions.get(index, (None,))[0] != "suppress"]
    ids_after = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids_after) != len(set(ids_after)):
        raise AssertionError(f"Duplicate tracked ID after reviewed edits at {video}:{frame}")
    return remapped, class_corrected, removed


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V148 output or staging directory")
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"V147 labels are missing: {SOURCE}")
    decision = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (147, 148):
        raise AssertionError("Decision has incorrect source/target versions")
    remaps, suppressions = _operations(decision)
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != EXPECTED_VIDEOS:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    planned_videos = {v for v, _ in set(remaps) | set(suppressions)}
    if not planned_videos.issubset({p.stem for p in source_files}):
        raise AssertionError("Decision references a video absent from V146")

    frames = boxes = remapped = corrected = removed = 0
    changed = set()
    STAGING.mkdir()
    try:
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as source, (STAGING / source_path.name).open(
                "w", encoding="utf-8", newline="\n"
            ) as target:
                for frame, line in enumerate(source):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame at {video}:{frame}")
                    boxes += len(record["detections"])
                    key = (video, frame)
                    n_remap, n_corrected, n_removed = _apply(
                        record, remaps.get(key, []), suppressions.get(key, []), video, frame
                    )
                    remapped += n_remap
                    corrected += n_corrected
                    removed += n_removed
                    if n_remap or n_corrected or n_removed:
                        changed.add(key)
                    frames += 1
                    target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        if frames != EXPECTED_FRAMES or boxes != EXPECTED_BOXES:
            raise AssertionError(f"Unexpected source set: frames={frames}, boxes={boxes}")
        expected_boxes = boxes - removed
        if decision.get("expected_output_box_count") != expected_boxes:
            raise AssertionError("Decision output box count does not match exact suppressions")
        if corrected != decision.get("expected_class_and_id_corrections"):
            raise AssertionError("Applied class correction count differs from decision")
        if remapped != decision.get("expected_track_id_remaps"):
            raise AssertionError("Applied ID remap count differs from decision")
        if removed != decision.get("expected_removed_rows"):
            raise AssertionError("Applied suppression count differs from decision")
        if len(changed) != decision.get("expected_changed_video_frame_pairs"):
            raise AssertionError("Changed video/frame pair count differs from decision")

        checked_frames = checked_boxes = checked_remaps = checked_corrections = checked_removed = 0
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as source, (STAGING / source_path.name).open(
                encoding="utf-8"
            ) as output:
                for frame, (before_line, after_line) in enumerate(zip(source, output)):
                    before = json.loads(before_line)
                    after = json.loads(after_line)
                    expected = copy.deepcopy(before)
                    n_remap, n_corrected, n_removed = _apply(
                        expected, remaps.get((video, frame), []),
                        suppressions.get((video, frame), []), video, frame
                    )
                    if expected != after:
                        raise AssertionError(f"Output differs from exact approved edits at {video}:{frame}")
                    if {k: v for k, v in before.items() if k != "detections"} != {
                        k: v for k, v in after.items() if k != "detections"
                    }:
                        raise AssertionError(f"Frame metadata changed at {video}:{frame}")
                    checked_frames += 1
                    checked_boxes += len(after["detections"])
                    checked_remaps += n_remap
                    checked_corrections += n_corrected
                    checked_removed += n_removed
                if source.readline() or output.readline():
                    raise AssertionError(f"Frame count changed in {video}")
        if (checked_frames, checked_boxes, checked_remaps, checked_corrections, checked_removed) != (
            EXPECTED_FRAMES, expected_boxes, remapped, corrected, removed
        ):
            raise AssertionError("Independent staged reconstruction disagrees with V147 output")

        audit = {
            "status": "passed",
            "version": 148,
            "parent_version": 147,
            "videos": EXPECTED_VIDEOS,
            "frames": frames,
            "input_boxes": boxes,
            "output_boxes": expected_boxes,
            "track_id_remaps": remapped,
            "class_corrections": corrected,
            "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "all 13 videos and 26,667 canonical frame mappings retained",
                "only exact reviewed bus/truck ID/class merges, fixed-sign false-positive removals, and duplicate suppressions applied",
                "each correction matched the source video/frame/class/track/xyxy exactly",
                "no duplicate tracked ID exists in any output frame",
                "frame-level metadata and all unapproved detection fields stayed unchanged",
                "staged output exactly matches independent reconstruction from V147 and the decision",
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
