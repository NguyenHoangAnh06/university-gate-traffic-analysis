"""Apply reviewed V117 exact-frame nested-box repairs with rider-link remaps."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v116"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v117"
STAGING = ROOT / "botsort_by_class_60_repaired_v117.partial"
DECISIONS = GAP / "nested_same_class_track_pairs_v116_review_decision.json"
MIN_COVERAGE = 0.90
MIN_AREA_RATIO = 1.20


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(area(inner), 1.0)


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT} or {STAGING}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (116, 117):
        raise AssertionError("Decision file has incorrect source/target versions")

    specs = defaultdict(dict)
    planned = set()
    for item in decision["reviewed_pairs"]:
        video = item["video"]
        pair = (item["keep_track_id"], item["drop_track_id"])
        if pair in specs[video]:
            raise AssertionError(f"Duplicate pair decision: {video} {pair}")
        frames = item["frames"]
        if frames != sorted(set(frames)) or len(frames) != item["expected_nested_frames"]:
            raise AssertionError(f"Invalid exact-frame list: {video} {pair}")
        if item.get("visual_review_status", "").startswith("uncertain"):
            raise AssertionError(f"Uncertain pair cannot be applied: {video} {pair}")
        specs[video][pair] = {**item, "planned_frames": set(frames)}
        for frame in frames:
            op = (video, frame, pair[1])
            if op in planned:
                raise AssertionError(f"Duplicate deletion decision: {op}")
            planned.add(op)

    remaps_by_video_frame = defaultdict(lambda: defaultdict(list))
    remap_keys = set()
    for item in decision.get("association_remaps", []):
        key = (item["video"], item["frame"], item["row_index"], item["field"])
        if key in remap_keys:
            raise AssertionError(f"Duplicate association remap: {key}")
        remap_keys.add(key)
        remaps_by_video_frame[item["video"]][item["frame"]].append(item)

    if len(decision["reviewed_pairs"]) != 17 or len(planned) != 322 or len(remap_keys) != 35:
        raise AssertionError(
            f"Unexpected scope: pairs={len(decision['reviewed_pairs'])}, rows={len(planned)}, remaps={len(remap_keys)}"
        )
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")

    STAGING.mkdir()
    observed = defaultdict(list)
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
                active_specs = 0
                for (keep_id, drop_id), spec in pair_specs.items():
                    if frame_index not in spec["planned_frames"]:
                        continue
                    active_specs += 1
                    keep_rows = by_id.get(keep_id, [])
                    drop_rows = by_id.get(drop_id, [])
                    if len(keep_rows) != 1 or len(drop_rows) != 1:
                        raise AssertionError(f"Missing/repeated ID at {video}:{frame_index} {keep_id}/{drop_id}")
                    larger, smaller = keep_rows[0], drop_rows[0]
                    if larger.get("class") != spec["class"] or smaller.get("class") != spec["class"]:
                        raise AssertionError(f"Class mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    ratio = area(larger["xyxy"]) / max(area(smaller["xyxy"]), 1.0)
                    small_coverage = coverage(smaller["xyxy"], larger["xyxy"])
                    if small_coverage < MIN_COVERAGE or ratio < MIN_AREA_RATIO:
                        raise AssertionError(f"Geometry mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    observed[(video, keep_id, drop_id)].append(frame_index)
                    remove_ids.add(drop_id)
                    edits.append({
                        "video": video, "frame": frame_index, "class": spec["class"],
                        "keep_track_id": keep_id, "drop_track_id": drop_id,
                        "small_box_coverage": round(small_coverage, 4),
                        "larger_to_smaller_area_ratio": round(ratio, 4),
                    })
                if len(remove_ids) != active_specs:
                    raise AssertionError(f"Conflicting drops at {video}:{frame_index}")

                for remap in frame_remaps.get(frame_index, []):
                    index = remap["row_index"]
                    if index < 0 or index >= len(rows):
                        raise AssertionError(f"Invalid remap row index: {remap}")
                    row = rows[index]
                    if row.get("track_id") != remap["person_track_id"]:
                        raise AssertionError(f"Person row changed before remap: {remap}")
                    if row.get(remap["field"]) != remap["from_track_id"]:
                        raise AssertionError(f"Unexpected association before remap: {remap}")
                    if remap["to_track_id"] not in by_id:
                        raise AssertionError(f"Replacement vehicle ID missing: {remap}")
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
        if observed[key] != item["frames"]:
            raise AssertionError(f"Reviewed frame list mismatch for {key}")
    if actual_remaps != decision["association_remaps"]:
        raise AssertionError("Actual rider association remaps differ from decision")
    if (videos, frame_count, input_boxes, output_boxes, removed) != (13, 26667, 2169321, 2168999, 322):
        raise AssertionError(
            f"Unexpected totals: {videos=} {frame_count=} {input_boxes=} {output_boxes=} {removed=}"
        )
    if len(changed) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError(f"Changed-frame count mismatch: {len(changed)}")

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
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked_removed, checked_remaps) != (322, 35):
        raise AssertionError(f"Final diff mismatch: {checked_removed=} {checked_remaps=}")

    audit = {
        "status": "passed", "version": 117, "parent_version": 116,
        "videos": videos, "frames": frame_count,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_reviewed_partial_box_observations": removed,
        "remapped_rider_associations": len(actual_remaps),
        "changed_video_frame_pairs": len(changed),
        "criteria": {"small_box_coverage_of_larger_box": MIN_COVERAGE,
                     "larger_to_smaller_area_ratio": MIN_AREA_RATIO},
        "decision_file": DECISIONS.name,
        "decisions": decision["reviewed_pairs"],
        "association_remaps": actual_remaps,
        "actual_edits": edits,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only visually reviewed smaller-box rows were removed on exact approved frames",
            "all removed rows meet the strict nested-box geometry threshold",
            "all other boxes, IDs, classes, confidence, metadata, and order are unchanged except approved rider-link remaps",
            "rider associations to removed partial boxes were redirected to the reviewed keeper IDs",
            "no duplicate tracked ID exists within a frame",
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
