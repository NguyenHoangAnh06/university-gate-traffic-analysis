"""Apply reviewed exact-frame nested-box repairs and preserve rider links."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v114"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v115"
STAGING = ROOT / "botsort_by_class_60_repaired_v115.partial"
DECISIONS = GAP / "nested_same_class_track_pairs_v114_review_decision.json"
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
    if (decision.get("source_version"), decision.get("target_version")) != (114, 115):
        raise AssertionError("Decision file has the wrong source/target versions")

    specs = defaultdict(dict)
    expected_rows = set()
    for spec in decision["reviewed_pairs"]:
        video = spec["video"]
        keep_id, drop_id = spec["keep_track_id"], spec["drop_track_id"]
        pair = (keep_id, drop_id)
        if pair in specs[video]:
            raise AssertionError(f"Duplicate reviewed pair: {video} {pair}")
        frames = spec["frames"]
        if frames != sorted(set(frames)) or len(frames) != spec["expected_nested_frames"]:
            raise AssertionError(f"Invalid frame list for {video} {pair}")
        if spec.get("visual_review_status", "").startswith("uncertain"):
            raise AssertionError(f"Uncertain pair cannot be applied: {video} {pair}")
        frame_set = set(frames)
        specs[video][pair] = {**spec, "planned_frames": frame_set}
        for frame in frames:
            op = (video, frame, drop_id)
            if op in expected_rows:
                raise AssertionError(f"Duplicate drop row decision: {op}")
            expected_rows.add(op)

    remaps_by_video_frame = defaultdict(lambda: defaultdict(list))
    remap_keys = set()
    for item in decision.get("association_remaps", []):
        key = (item["video"], item["frame"], item["row_index"], item["field"])
        if key in remap_keys:
            raise AssertionError(f"Duplicate association remap: {key}")
        remap_keys.add(key)
        remaps_by_video_frame[item["video"]][item["frame"]].append(item)

    if len(decision["reviewed_pairs"]) != 27 or len(expected_rows) != 1393:
        raise AssertionError(f"Unexpected review scope: pairs={len(decision['reviewed_pairs'])}, rows={len(expected_rows)}")
    if len(remap_keys) != 44:
        raise AssertionError(f"Unexpected rider-link remap count: {len(remap_keys)}")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(source_files)}")
    STAGING.mkdir()
    observed_pairs = defaultdict(list)
    actual_edits = []
    actual_remaps = []
    changed_frames = set()
    videos = frame_count = input_boxes = output_boxes = removed = 0

    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
        remap_frames = remaps_by_video_frame.get(video, {})
        videos += 1
        target_path = STAGING / source_path.name
        with source_path.open(encoding="utf-8") as src, target_path.open(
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
                    keep_rows, drop_rows = by_id.get(keep_id, []), by_id.get(drop_id, [])
                    if len(keep_rows) != 1 or len(drop_rows) != 1:
                        raise AssertionError(f"Missing/repeated reviewed IDs at {video}:{frame_index} {keep_id}/{drop_id}")
                    larger, smaller = keep_rows[0], drop_rows[0]
                    if larger.get("class") != spec["class"] or smaller.get("class") != spec["class"]:
                        raise AssertionError(f"Class mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    small_area = area(smaller["xyxy"])
                    area_ratio = area(larger["xyxy"]) / max(small_area, 1.0)
                    small_coverage = coverage(smaller["xyxy"], larger["xyxy"])
                    if small_coverage < MIN_COVERAGE or area_ratio < MIN_AREA_RATIO:
                        raise AssertionError(f"Decision/geometry mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    observed_pairs[(video, keep_id, drop_id)].append(frame_index)
                    remove_ids.add(drop_id)
                    actual_edits.append({
                        "video": video, "frame": frame_index, "class": spec["class"],
                        "keep_track_id": keep_id, "drop_track_id": drop_id,
                        "small_box_coverage": round(small_coverage, 4),
                        "larger_to_smaller_area_ratio": round(area_ratio, 4),
                    })
                if len(remove_ids) != active_specs:
                    raise AssertionError(f"Conflicting drop IDs on frame {video}:{frame_index}")

                frame_remaps = remap_frames.get(frame_index, [])
                for remap in frame_remaps:
                    index = remap["row_index"]
                    if index < 0 or index >= len(rows):
                        raise AssertionError(f"Invalid remap row index: {remap}")
                    row = rows[index]
                    if row.get("track_id") != remap["person_track_id"]:
                        raise AssertionError(f"Person row changed before rider remap: {remap}")
                    if row.get(remap["field"]) != remap["from_track_id"]:
                        raise AssertionError(f"Unexpected rider link before remap: {remap}")
                    if remap["to_track_id"] not in by_id:
                        raise AssertionError(f"Replacement rider target missing at {video}:{frame_index}")
                    row[remap["field"]] = remap["to_track_id"]
                    actual_remaps.append(remap)

                # Every reference to a drop ID must be redirected in the decision file.
                references = {
                    row.get(field) for row in rows
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
                }
                dangling = references.intersection(remove_ids)
                if dangling:
                    raise AssertionError(f"Unremapped rider association at {video}:{frame_index}: {dangling}")

                if remove_ids or frame_remaps:
                    changed_frames.add((video, frame_index))
                record["detections"] = [row for row in rows if row.get("track_id") not in remove_ids]
                removed += len(rows) - len(record["detections"])
                output_boxes += len(record["detections"])
                frame_count += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    for spec in decision["reviewed_pairs"]:
        key = (spec["video"], spec["keep_track_id"], spec["drop_track_id"])
        if observed_pairs[key] != spec["frames"]:
            raise AssertionError(f"Exact reviewed frame list mismatch for {key}")
    if actual_remaps != decision["association_remaps"]:
        raise AssertionError("Observed rider-association remaps differ from reviewed decision")
    if (videos, frame_count, input_boxes, output_boxes, removed) != (13, 26667, 2170822, 2169429, 1393):
        raise AssertionError(f"Unexpected totals: {videos=} {frame_count=} {input_boxes=} {output_boxes=} {removed=}")
    if len(changed_frames) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError(f"Changed-frame count mismatch: {len(changed_frames)}")

    # Reconstruct each expected frame exactly, including only the approved rider-link remaps.
    checked_removed = checked_remaps = 0
    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
        remap_frames = remaps_by_video_frame.get(video, {})
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {video}:{frame_index}")
                expected = [dict(row) for row in before["detections"]]
                for remap in remap_frames.get(frame_index, []):
                    row = expected[remap["row_index"]]
                    if row.get("track_id") != remap["person_track_id"] or row.get(remap["field"]) != remap["from_track_id"]:
                        raise AssertionError(f"Decision remap does not match parent at {video}:{frame_index}")
                    row[remap["field"]] = remap["to_track_id"]
                    checked_remaps += 1
                drop_ids = {drop_id for (keep_id, drop_id), spec in pair_specs.items()
                            if frame_index in spec["planned_frames"]}
                expected = [row for row in expected if row.get("track_id") not in drop_ids]
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation difference at {video}:{frame_index}")
                checked_removed += len(before["detections"]) - len(after["detections"])
                ids = [row.get("track_id") for row in after["detections"]
                       if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if checked_removed != 1393 or checked_remaps != 44:
        raise AssertionError(f"Final diff check mismatch: {checked_removed=} {checked_remaps=}")

    audit = {
        "status": "passed", "version": 115, "parent_version": 114,
        "videos": videos, "frames": frame_count,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_reviewed_partial_box_observations": removed,
        "remapped_rider_associations": len(actual_remaps),
        "changed_video_frame_pairs": len(changed_frames),
        "criteria": {"small_box_coverage_of_larger_box": MIN_COVERAGE,
                     "larger_to_smaller_area_ratio": MIN_AREA_RATIO},
        "decision_file": DECISIONS.name,
        "decisions": decision["reviewed_pairs"],
        "association_remaps": actual_remaps,
        "actual_edits": actual_edits,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only the 1,393 visually reviewed smaller-box rows were removed on exact approved frames",
            "HUCE_003 tiny-car suppressions use reviewer-listed strict full-containment frames only",
            "all removed rows meet per-frame containment and area-ratio thresholds",
            "small-track observations outside reviewed frames remain unchanged",
            "44 rider-to-vehicle references were redirected to the reviewed keeper ID on edited frames",
            "all other annotation fields, IDs, and ordering are unchanged",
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
