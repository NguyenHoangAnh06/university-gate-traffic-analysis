"""Apply only frame-exact reviewed V144 box/track edits to V143 labels.

This script is intentionally not run as part of authoring/review. Running it
requires ``gap_redetection_review/gap_bridge_decision_v144.json`` and writes a
new V144 directory only after the staged labels pass all integrity checks.
"""

import copy
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v143"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v144"
STAGING = ROOT / "botsort_by_class_60_repaired_v144.partial"
DECISIONS = ROOT / "gap_redetection_review" / "gap_bridge_decision_v144.json"

EXPECTED_SOURCE_VIDEOS = 13
EXPECTED_SOURCE_FRAMES = 26_667
EXPECTED_SOURCE_BOXES = 2_167_133
EXPECTED_SOURCE_VIDEO_NAMES = {
    "huce_001", "huce_002", "huce_003",
    "hust_001", "hust_002", "hust_003",
    "neu_001", "neu_002", "neu_003",
    "ptit_001", "ptit_002", "vutm_001", "vutm_002",
}


def _validate_track_id(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AssertionError(f"{field} must be a nonnegative integer: {value!r}")
    return value


def _validate_xyxy(value, field):
    if (not isinstance(value, list) or len(value) != 4
            or any(isinstance(item, bool) or not isinstance(item, (int, float))
                   or not math.isfinite(item) for item in value)):
        raise AssertionError(f"{field} must be four finite numbers: {value!r}")
    return value


def _id_field(item, short_name, long_name):
    """Read an ID field while accepting the short and V143-style spelling."""
    short = item.get(short_name)
    long = item.get(long_name)
    if short is None and long is None:
        raise AssertionError(f"Missing {short_name}/{long_name}: {item}")
    if short is not None and long is not None and short != long:
        raise AssertionError(f"Conflicting {short_name}/{long_name}: {item}")
    return short if short is not None else long


def _bridge_observations(decision):
    """Expand frame-exact bridge decisions to (video, frame) operations."""
    by_frame = defaultdict(list)
    for bridge in decision["reviewed_bridges"]:
        video = bridge["video"]
        from_id = _validate_track_id(_id_field(bridge, "from_id", "from_track_id"), "from_id")
        to_id = _validate_track_id(_id_field(bridge, "to_id", "to_track_id"), "to_id")
        if from_id == to_id:
            raise AssertionError(f"No-op bridge is not allowed: {bridge}")
        if not isinstance(bridge.get("class"), str) or not bridge["class"]:
            raise AssertionError(f"Bridge must specify an exact class: {bridge}")
        if "from_xyxy" in bridge and "from_xyxy_by_frame" in bridge:
            raise AssertionError(f"Use only one source-geometry field: {bridge}")

        if "frame" in bridge and "frames" in bridge:
            raise AssertionError(f"Use either frame or frames, not both: {bridge}")
        if "frame" in bridge:
            frames = [bridge["frame"]]
        elif "frames" in bridge:
            frames = bridge["frames"]
        else:
            raise AssertionError(f"Bridge has no exact frame(s): {bridge}")
        if not frames or frames != sorted(set(frames)):
            raise AssertionError(f"Bridge frames must be nonempty, sorted, and unique: {bridge}")
        if any(isinstance(frame, bool) or not isinstance(frame, int) or frame < 0 for frame in frames):
            raise AssertionError(f"Invalid bridge frame: {bridge}")
        if "expected_observations" in bridge and bridge["expected_observations"] != len(frames):
            raise AssertionError(f"Bridge observation count mismatch: {bridge}")

        if len(frames) == 1 and "from_xyxy" in bridge:
            source_boxes = {frames[0]: _validate_xyxy(bridge["from_xyxy"], "from_xyxy")}
        else:
            geometry_map = bridge.get("from_xyxy_by_frame")
            if (not isinstance(geometry_map, dict)
                    or set(geometry_map) != {str(frame) for frame in frames}):
                raise AssertionError(
                    f"Multi-frame bridge must map every exact frame to from_xyxy_by_frame: {bridge}"
                )
            source_boxes = {
                frame: _validate_xyxy(geometry_map[str(frame)], f"from_xyxy_by_frame[{frame}]")
                for frame in frames
            }

        for frame in frames:
            op = {
                "from_id": from_id,
                "to_id": to_id,
                "class": bridge["class"],
                "from_xyxy": source_boxes[frame],
            }
            key = (video, frame)
            if any(existing["from_id"] == from_id for existing in by_frame[key]):
                raise AssertionError(f"Duplicate bridge source at {key}: {from_id}")
            by_frame[key].append(op)
    return by_frame


def _suppression_observations(decision):
    """Validate one exact-box suppression per reviewed observation."""
    by_frame = defaultdict(list)
    for suppression in decision["reviewed_suppressions"]:
        required = ("video", "frame", "class", "track_id")
        if any(key not in suppression for key in required):
            raise AssertionError(f"Suppression lacks video/frame/class/track_id: {suppression}")
        if "xyxy" in suppression and "exact_xyxy" in suppression:
            if suppression["xyxy"] != suppression["exact_xyxy"]:
                raise AssertionError(f"Conflicting suppression coordinates: {suppression}")
        xyxy = suppression.get("exact_xyxy", suppression.get("xyxy"))
        xyxy = _validate_xyxy(xyxy, "suppression xyxy")
        _validate_track_id(suppression["track_id"], "suppression track_id")
        frame = suppression["frame"]
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise AssertionError(f"Invalid suppression frame: {suppression}")
        key = (suppression["video"], frame)
        op = {
            "class": suppression["class"],
            "track_id": suppression["track_id"],
            "xyxy": xyxy,
        }
        if any(existing["track_id"] == op["track_id"]
               and existing["class"] == op["class"]
               and existing["xyxy"] == op["xyxy"] for existing in by_frame[key]):
            raise AssertionError(f"Duplicate suppression at {key}: {suppression}")
        by_frame[key].append(op)
    return by_frame


def _apply_frame_operations(record, bridge_ops, suppression_ops, video, frame_index):
    """Apply reviewed edits to one in-memory record after exact source matching."""
    rows = record["detections"]
    tracked_ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
    if len(tracked_ids) != len(set(tracked_ids)):
        raise AssertionError(f"Duplicate source ID at {video}:{frame_index}")

    # Resolve all operations against the original frame before mutating anything.
    row_actions = {}
    for bridge in bridge_ops:
        matches = [i for i, row in enumerate(rows)
                   if row.get("track_id") == bridge["from_id"]
                   and row.get("class") == bridge["class"]
                   and row.get("xyxy") == bridge["from_xyxy"]]
        if len(matches) != 1:
            raise AssertionError(
                f"Reviewed bridge source missing/ambiguous at "
                f"{video}:{frame_index}:{bridge['from_id']}"
            )
        index = matches[0]
        if index in row_actions:
            raise AssertionError(f"Multiple reviewed operations target one box at {video}:{frame_index}")
        row_actions[index] = ("remap", bridge["to_id"])

    for suppression in suppression_ops:
        matches = [i for i, row in enumerate(rows)
                   if row.get("track_id") == suppression["track_id"]
                   and row.get("class") == suppression["class"]
                   and row.get("xyxy") == suppression["xyxy"]]
        if len(matches) != 1:
            raise AssertionError(
                f"Exact reviewed suppression box missing/ambiguous at "
                f"{video}:{frame_index}:{suppression['track_id']}:{suppression['xyxy']}"
            )
        index = matches[0]
        if index in row_actions:
            raise AssertionError(f"Multiple reviewed operations target one box at {video}:{frame_index}")
        row_actions[index] = ("suppress", None)

    for index, (action, value) in row_actions.items():
        if action == "remap":
            rows[index]["track_id"] = value
    if row_actions:
        record["detections"] = [row for i, row in enumerate(rows)
                                 if row_actions.get(i, (None,))[0] != "suppress"]

    after_ids = [row.get("track_id") for row in record["detections"]
                 if row.get("track_id") is not None]
    if len(after_ids) != len(set(after_ids)):
        raise AssertionError(f"Duplicate tracked ID after reviewed edits at {video}:{frame_index}")
    return sum(action == "remap" for action, _ in row_actions.values()), sum(
        action == "suppress" for action, _ in row_actions.values()
    )


def _expected_box_count(decision, input_box_count, suppression_count):
    """Derive the exact output count and check any explicit decision count."""
    expected = input_box_count - suppression_count
    for key in ("expected_output_box_count", "expected_output_boxes", "expected_box_count"):
        if key in decision and decision[key] != expected:
            raise AssertionError(
                f"Decision {key}={decision[key]} does not equal expected output {expected}"
            )
    if "expected_removed_rows" in decision and decision["expected_removed_rows"] != suppression_count:
        raise AssertionError("Decision expected_removed_rows differs from exact suppressions")
    return expected


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V144 labels or staging directory")
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"V143 source labels are missing: {SOURCE}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (143, 144):
        raise AssertionError("Decision has incorrect source/target versions")
    if decision.get("association_remaps"):
        raise AssertionError("This applier supports only frame-exact box ID remaps and suppressions")

    bridges = _bridge_observations(decision)
    suppressions = _suppression_observations(decision)
    for key in set(bridges) & set(suppressions):
        bridge_sources = {op["from_id"] for op in bridges[key]}
        deleted_ids = {op["track_id"] for op in suppressions[key]}
        if bridge_sources & deleted_ids:
            raise AssertionError(f"A box cannot be both remapped and suppressed at {key}")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != EXPECTED_SOURCE_VIDEOS:
        raise AssertionError(f"Expected 13 V143 videos, found {len(source_files)}")
    source_names = {path.stem for path in source_files}
    if source_names != EXPECTED_SOURCE_VIDEO_NAMES:
        raise AssertionError(
            f"V143 video names differ from the reviewed set: {sorted(source_names)}"
        )
    planned_videos = {video for video, _ in set(bridges) | set(suppressions)}
    if not planned_videos.issubset(source_names):
        raise AssertionError(f"Decision refers to unknown video(s): {sorted(planned_videos - source_names)}")

    input_frames = input_boxes = remapped_count = removed_count = 0
    changed_frames = set()
    created_staging = False
    try:
        STAGING.mkdir()
        created_staging = True
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as source_stream, (
                STAGING / source_path.name
            ).open("w", encoding="utf-8", newline="\n") as target_stream:
                for frame_index, line in enumerate(source_stream):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame_index:
                        raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                    rows_before = len(record["detections"])
                    input_boxes += rows_before
                    key = (video, frame_index)
                    bridges_here = bridges.get(key, [])
                    suppressions_here = suppressions.get(key, [])
                    remapped, removed = _apply_frame_operations(
                        record, bridges_here, suppressions_here, video, frame_index
                    )
                    remapped_count += remapped
                    removed_count += removed
                    if remapped or removed:
                        changed_frames.add(key)
                    input_frames += 1
                    target_stream.write(json.dumps(
                        record, ensure_ascii=False, separators=(",", ":")
                    ) + "\n")

        if input_frames != EXPECTED_SOURCE_FRAMES:
            raise AssertionError(f"Expected 26,667 canonical frames, found {input_frames}")
        if input_boxes != EXPECTED_SOURCE_BOXES:
            raise AssertionError(
                f"Expected V143 source box count {EXPECTED_SOURCE_BOXES}, found {input_boxes}"
            )
        expected_boxes = _expected_box_count(decision, input_boxes, removed_count)
        output_boxes = input_boxes - removed_count
        if output_boxes != expected_boxes:
            raise AssertionError(f"Unexpected output box count: {output_boxes} != {expected_boxes}")

        expected_remapped = decision.get("expected_remapped_observations", remapped_count)
        expected_removed = decision.get("expected_removed_rows", removed_count)
        expected_changed = decision.get("expected_changed_video_frame_pairs", len(changed_frames))
        if remapped_count != expected_remapped:
            raise AssertionError(f"Unexpected remapped observation count: {remapped_count}")
        if removed_count != expected_removed:
            raise AssertionError(f"Unexpected suppressed box count: {removed_count}")
        if len(changed_frames) != expected_changed:
            raise AssertionError("Changed video/frame pair count differs from decision")
        expected_plan_frames = set(bridges) | set(suppressions)
        if changed_frames != expected_plan_frames:
            raise AssertionError("Applied frame set differs from the exact reviewed decision frames")

        # Reconstruct each staged frame from V143 and verify only reviewed fields changed.
        checked_remaps = checked_suppressions = checked_frames = checked_boxes = 0
        for source_path in source_files:
            video = source_path.stem
            target_path = STAGING / source_path.name
            with source_path.open(encoding="utf-8") as source_stream, target_path.open(
                encoding="utf-8"
            ) as target_stream:
                for frame_index, (before_line, after_line) in enumerate(zip(source_stream, target_stream)):
                    before = json.loads(before_line)
                    after = json.loads(after_line)
                    expected = copy.deepcopy(before)
                    remapped, removed = _apply_frame_operations(
                        expected, bridges.get((video, frame_index), []),
                        suppressions.get((video, frame_index), []), video, frame_index
                    )
                    if expected != after:
                        raise AssertionError(f"Unexpected label or metadata diff at {video}:{frame_index}")
                    # Explicitly prove frame-level non-detection metadata is unchanged.
                    before_metadata = {k: v for k, v in before.items() if k != "detections"}
                    after_metadata = {k: v for k, v in after.items() if k != "detections"}
                    if before_metadata != after_metadata:
                        raise AssertionError(f"Frame metadata changed at {video}:{frame_index}")
                    checked_remaps += remapped
                    checked_suppressions += removed
                    checked_frames += 1
                    checked_boxes += len(after["detections"])
                if source_stream.readline() or target_stream.readline():
                    raise AssertionError(f"Frame count changed in {video}")
        if checked_frames != EXPECTED_SOURCE_FRAMES:
            raise AssertionError(f"Staged frame verification failed: {checked_frames}")
        if checked_remaps != remapped_count or checked_suppressions != removed_count:
            raise AssertionError("Reconstructed operation counts differ from written V144")
        if checked_boxes != expected_boxes:
            raise AssertionError(f"Staged box count differs from expected: {checked_boxes}")

        audit = {
            "status": "passed",
            "version": 144,
            "parent_version": 143,
            "videos": EXPECTED_SOURCE_VIDEOS,
            "frames": input_frames,
            "input_boxes": input_boxes,
            "output_boxes": output_boxes,
            "remapped_track_observations": remapped_count,
            "removed_boxes": removed_count,
            "changed_video_frame_pairs": len(changed_frames),
            "decision_file": DECISIONS.name,
            "decision": decision,
            "checks": [
                "all 13 videos and 26,667 canonical frame mappings retained",
                "only exact frame-scoped reviewed class/ID/xyxy remaps were applied",
                "suppressed boxes matched reviewed video/frame/class/track_id and exact xyxy",
                "expected box count equals V143 input boxes minus exact reviewed suppressions",
                "no duplicate tracked ID exists within any output frame",
                "all frame metadata and every unapproved detection field stayed unchanged",
                "staged output exactly matched a fresh reconstruction from V143 and the decision",
            ],
        }
        for name in ("audit.json", "integrity_audit.json"):
            (STAGING / name).write_text(
                json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        STAGING.replace(OUTPUT)
        created_staging = False
        print(json.dumps({key: audit[key] for key in (
            "status", "videos", "frames", "input_boxes", "output_boxes",
            "remapped_track_observations", "removed_boxes", "changed_video_frame_pairs",
        )}, ensure_ascii=False, indent=2))
    except Exception:
        if created_staging and STAGING.exists():
            shutil.rmtree(STAGING)
        raise


if __name__ == "__main__":
    main()
