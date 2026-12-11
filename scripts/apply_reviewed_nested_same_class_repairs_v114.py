"""Apply the reviewed second round of exact-frame nested-box repairs."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v113"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v114"
STAGING = ROOT / "botsort_by_class_60_repaired_v114.partial"
DECISIONS = GAP / "nested_same_class_track_pairs_v113_review_decision.json"
MIN_COVERAGE = 0.90
MIN_AREA_RATIO = 1.20


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(box_area(inner), 1.0)


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT} or {STAGING}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (113, 114):
        raise AssertionError("Decision file has the wrong source/target versions")
    specs = defaultdict(dict)
    planned_rows = set()
    expected_total = 0
    for spec in decision["reviewed_pairs"]:
        video = spec["video"]
        keep_id, drop_id = spec["keep_track_id"], spec["drop_track_id"]
        pair = (keep_id, drop_id)
        if pair in specs[video]:
            raise AssertionError(f"Duplicate reviewed pair: {video} {pair}")
        frames = spec["frames"]
        if frames != sorted(set(frames)) or len(frames) != spec["expected_nested_frames"]:
            raise AssertionError(f"Invalid exact frame list: {video} {pair}")
        if spec.get("visual_review_status", "").startswith("uncertain"):
            raise AssertionError(f"Uncertain pair cannot be applied: {video} {pair}")
        frame_set = set(frames)
        specs[video][pair] = {**spec, "planned_frames": frame_set}
        for frame in frames:
            op = (video, frame, drop_id)
            if op in planned_rows:
                raise AssertionError(f"Conflicting repeated drop ID at {op}")
            planned_rows.add(op)
        expected_total += len(frames)
    if len(decision["reviewed_pairs"]) != 15 or expected_total != 973:
        raise AssertionError(f"Unexpected review scope: {len(decision['reviewed_pairs'])} pairs, {expected_total} rows")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(source_files)}")
    STAGING.mkdir()
    observed = defaultdict(list)
    actual_edits = []
    changed_frames = set()
    videos = frame_count = input_boxes = output_boxes = 0
    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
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
                        raise AssertionError(f"Missing/repeated reviewed ID at {video}:{frame_index} {keep_id}/{drop_id}")
                    larger, smaller = keep_rows[0], drop_rows[0]
                    if larger.get("class") != spec["class"] or smaller.get("class") != spec["class"]:
                        raise AssertionError(f"Class mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    small_area = box_area(smaller["xyxy"])
                    area_ratio = box_area(larger["xyxy"]) / max(small_area, 1.0)
                    small_coverage = coverage(smaller["xyxy"], larger["xyxy"])
                    if small_coverage < MIN_COVERAGE or area_ratio < MIN_AREA_RATIO:
                        raise AssertionError(f"Decision/geometry mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    refs = {
                        row.get(field) for row in rows
                        for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
                    }
                    if drop_id in refs:
                        raise AssertionError(f"Drop ID has a rider reference at {video}:{frame_index}")
                    observed[(video, keep_id, drop_id)].append(frame_index)
                    remove_ids.add(drop_id)
                    actual_edits.append({
                        "video": video, "frame": frame_index, "class": spec["class"],
                        "keep_track_id": keep_id, "drop_track_id": drop_id,
                        "small_box_coverage": round(small_coverage, 4),
                        "larger_to_smaller_area_ratio": round(area_ratio, 4),
                    })
                if len(remove_ids) != active_specs:
                    raise AssertionError(f"Conflicting small IDs on one frame at {video}:{frame_index}")
                if remove_ids:
                    changed_frames.add((video, frame_index))
                record["detections"] = [row for row in rows if row.get("track_id") not in remove_ids]
                output_boxes += len(record["detections"])
                frame_count += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    for spec in decision["reviewed_pairs"]:
        key = (spec["video"], spec["keep_track_id"], spec["drop_track_id"])
        if observed[key] != spec["frames"]:
            raise AssertionError(f"Exact match frames differ from decision for {key}")
    if (videos, frame_count, input_boxes, output_boxes) != (13, 26667, 2171795, 2170822):
        raise AssertionError(f"Unexpected totals: {videos=} {frame_count=} {input_boxes=} {output_boxes=}")

    checked_removed = 0
    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {video}:{frame_index}")
                drop_ids = {drop_id for (keep_id, drop_id), spec in pair_specs.items()
                            if frame_index in spec["planned_frames"]}
                expected_rows = [row for row in before["detections"]
                                 if row.get("track_id") not in drop_ids]
                if after["detections"] != expected_rows:
                    raise AssertionError(f"Unexpected annotation difference at {video}:{frame_index}")
                checked_removed += len(before["detections"]) - len(after["detections"])
                ids = [row.get("track_id") for row in after["detections"]
                       if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if checked_removed != expected_total:
        raise AssertionError(f"Expected {expected_total} removals, got {checked_removed}")

    audit = {
        "status": "passed", "version": 114, "parent_version": 113,
        "videos": videos, "frames": frame_count,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_reviewed_partial_box_observations": checked_removed,
        "changed_video_frame_pairs": len(changed_frames),
        "criteria": {"small_box_coverage_of_larger_box": MIN_COVERAGE,
                     "larger_to_smaller_area_ratio": MIN_AREA_RATIO},
        "decision_file": DECISIONS.name,
        "decisions": decision["reviewed_pairs"],
        "actual_edits": actual_edits,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only the 973 visually reviewed smaller-box rows were removed on exact nested frames",
            "each removed row passed per-frame containment and area-ratio thresholds",
            "all small-track observations outside the reviewed overlap frames remain unchanged",
            "no edited drop ID was referenced by a rider association",
            "all other annotation fields, ID values, and row ordering are unchanged",
            "no duplicate tracked ID exists within any frame",
        ],
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "removed_reviewed_partial_box_observations", "changed_video_frame_pairs"
    )}, indent=2))


if __name__ == "__main__":
    main()
