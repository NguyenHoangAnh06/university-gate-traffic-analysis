"""Apply visually reviewed V118 nested-box repairs to exact frames only."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v117"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v118"
STAGING = ROOT / "botsort_by_class_60_repaired_v118.partial"
DECISIONS = GAP / "nested_same_class_track_pairs_v117_review_decision.json"
MIN_COVERAGE = 0.90
MIN_AREA_RATIO = 1.20


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(area(inner), 1.0)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (117, 118):
        raise AssertionError("Decision file has incorrect source/target versions")

    specs = defaultdict(dict)
    planned = set()
    for item in decision["reviewed_pairs"]:
        video = item["video"]
        pair = (item["keep_track_id"], item["drop_track_id"])
        if pair in specs[video]:
            raise AssertionError(f"Duplicate reviewed pair: {video} {pair}")
        frames = item["frames"]
        if frames != sorted(set(frames)) or len(frames) != item["expected_nested_frames"]:
            raise AssertionError(f"Invalid frame list for {video} {pair}")
        if item.get("visual_review_status", "").startswith("uncertain"):
            raise AssertionError(f"Uncertain pair cannot be applied: {video} {pair}")
        specs[video][pair] = {**item, "planned_frames": set(frames)}
        for frame in frames:
            operation = (video, frame, pair[1])
            if operation in planned:
                raise AssertionError(f"Duplicate suppression operation: {operation}")
            planned.add(operation)

    remaps_by_video_frame = defaultdict(lambda: defaultdict(list))
    remap_keys = set()
    for item in decision.get("association_remaps", []):
        key = (item["video"], item["frame"], item["row_index"], item["field"])
        if key in remap_keys:
            raise AssertionError(f"Duplicate association remap: {key}")
        remap_keys.add(key)
        remaps_by_video_frame[item["video"]][item["frame"]].append(item)
    if len(planned) != decision["expected_removed_rows"]:
        raise AssertionError("Decision's expected removed-row count is inconsistent")
    if len({(video, frame) for video, frame, _ in planned}) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError("Decision's expected changed-frame count is inconsistent")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 input videos, found {len(source_files)}")
    expected_names = {path.name for path in source_files}
    if STAGING.exists():
        existing = list(STAGING.iterdir())
        if any(not path.is_file() for path in existing) or {path.name for path in existing} != expected_names:
            raise AssertionError(f"Unexpected contents in existing staging directory: {STAGING}")
    else:
        STAGING.mkdir()
    observed_pairs = defaultdict(list)
    edits, actual_remaps, changed = [], [], set()
    videos = frame_count = input_boxes = output_boxes = removed = 0

    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
        frame_remaps = remaps_by_video_frame.get(video, {})
        videos += 1
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                by_id = defaultdict(list)
                for row in rows:
                    if row.get("track_id") is not None:
                        by_id[row["track_id"]].append(row)

                remove_ids = set()
                active = 0
                for (keep_id, drop_id), spec in pair_specs.items():
                    if frame_index not in spec["planned_frames"]:
                        continue
                    active += 1
                    keep_rows, drop_rows = by_id.get(keep_id, []), by_id.get(drop_id, [])
                    if len(keep_rows) != 1 or len(drop_rows) != 1:
                        raise AssertionError(f"Missing/repeated ID at {video}:{frame_index} {keep_id}/{drop_id}")
                    larger, smaller = keep_rows[0], drop_rows[0]
                    if larger.get("class") != spec["class"] or smaller.get("class") != spec["class"]:
                        raise AssertionError(f"Class mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    ratio = area(larger["xyxy"]) / max(area(smaller["xyxy"]), 1.0)
                    small_coverage = coverage(smaller["xyxy"], larger["xyxy"])
                    if small_coverage < MIN_COVERAGE or ratio < MIN_AREA_RATIO:
                        raise AssertionError(f"Geometry mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    observed_pairs[(video, keep_id, drop_id)].append(frame_index)
                    remove_ids.add(drop_id)
                    edits.append({
                        "video": video, "frame": frame_index, "class": spec["class"],
                        "keep_track_id": keep_id, "drop_track_id": drop_id,
                        "small_box_coverage": round(small_coverage, 4),
                        "larger_to_smaller_area_ratio": round(ratio, 4),
                    })
                if len(remove_ids) != active:
                    raise AssertionError(f"Conflicting removals at {video}:{frame_index}")

                for remap in frame_remaps.get(frame_index, []):
                    index = remap["row_index"]
                    if not 0 <= index < len(rows):
                        raise AssertionError(f"Invalid rider-link row index: {remap}")
                    row = rows[index]
                    if row.get("track_id") != remap["person_track_id"]:
                        raise AssertionError(f"Person row changed before remap: {remap}")
                    if row.get(remap["field"]) != remap["from_track_id"]:
                        raise AssertionError(f"Rider link changed before remap: {remap}")
                    if remap["to_track_id"] not in by_id:
                        raise AssertionError(f"Keeper vehicle missing at {video}:{frame_index}")
                    row[remap["field"]] = remap["to_track_id"]
                    actual_remaps.append(remap)

                references = {
                    row.get(field) for row in rows
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
                }
                dangling = references.intersection(remove_ids)
                if dangling:
                    raise AssertionError(f"Unremapped rider links at {video}:{frame_index}: {dangling}")
                if remove_ids or frame_remaps.get(frame_index):
                    changed.add((video, frame_index))
                record["detections"] = [row for row in rows if row.get("track_id") not in remove_ids]
                removed += len(rows) - len(record["detections"])
                output_boxes += len(record["detections"])
                frame_count += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    for item in decision["reviewed_pairs"]:
        key = (item["video"], item["keep_track_id"], item["drop_track_id"])
        if observed_pairs[key] != item["frames"]:
            raise AssertionError(f"Exact reviewed-frame list mismatch for {key}")
    actual_remaps.sort(key=lambda x: (x["video"], x["frame"], x["row_index"], x["field"]))
    decision_remaps = sorted(
        decision["association_remaps"],
        key=lambda x: (x["video"], x["frame"], x["row_index"], x["field"]),
    )
    if actual_remaps != decision_remaps:
        raise AssertionError("Applied rider-link remaps differ from the decision file")
    if removed != decision["expected_removed_rows"]:
        raise AssertionError(f"Removed {removed} rows, expected {decision['expected_removed_rows']}")
    if len(changed) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError("Changed-frame count differs from the decision file")
    if videos != 13 or frame_count != 26667 or output_boxes != input_boxes - removed:
        raise AssertionError("Video/frame/box totals are inconsistent")

    checked_removed = checked_remaps = 0
    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
        frame_remaps = remaps_by_video_frame.get(video, {})
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {video}:{frame_index}")
                expected = [dict(row) for row in before["detections"]]
                for remap in frame_remaps.get(frame_index, []):
                    row = expected[remap["row_index"]]
                    if row.get("track_id") != remap["person_track_id"] or row.get(remap["field"]) != remap["from_track_id"]:
                        raise AssertionError(f"Decision remap mismatch at {video}:{frame_index}")
                    row[remap["field"]] = remap["to_track_id"]
                    checked_remaps += 1
                drop_ids = {
                    drop_id for (_, drop_id), spec in pair_specs.items()
                    if frame_index in spec["planned_frames"]
                }
                expected = [row for row in expected if row.get("track_id") not in drop_ids]
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected label difference at {video}:{frame_index}")
                checked_removed += len(before["detections"]) - len(after["detections"])
                ids = [row.get("track_id") for row in after["detections"] if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate track ID at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if checked_removed != removed or checked_remaps != len(remap_keys):
        raise AssertionError("Final reconstructed diff count mismatch")

    audit = {
        "status": "passed", "version": 118, "parent_version": 117,
        "videos": videos, "frames": frame_count,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_reviewed_partial_box_observations": removed,
        "remapped_rider_associations": len(actual_remaps),
        "changed_video_frame_pairs": len(changed),
        "criteria": {"small_box_coverage_of_larger_box": MIN_COVERAGE,
                     "larger_to_smaller_area_ratio": MIN_AREA_RATIO},
        "decision_file": DECISIONS.name,
        "decisions": decision["reviewed_pairs"],
        "not_applied": decision.get("not_applied", []),
        "association_remaps": actual_remaps,
        "actual_edits": edits,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only visually reviewed smaller-box rows were removed on approved frames",
            "all removed boxes satisfy the nested geometry thresholds",
            "all unrelated boxes, IDs, classes, confidence, metadata, and order are unchanged",
            "rider associations referencing removed rows were remapped to reviewed keeper IDs",
            "no duplicate tracked ID exists within any frame",
        ],
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "removed_reviewed_partial_box_observations", "remapped_rider_associations",
        "changed_video_frame_pairs",
    )}, indent=2))


if __name__ == "__main__":
    main()
