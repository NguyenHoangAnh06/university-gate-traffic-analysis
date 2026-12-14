"""Apply visually reviewed exact-frame same-class partial-box repairs."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v112"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v113"
STAGING = ROOT / "botsort_by_class_60_repaired_v113.partial"
DECISIONS = GAP / "nested_same_class_track_pairs_v112_review_decision.json"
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
    if (decision.get("source_version"), decision.get("target_version")) != (112, 113):
        raise AssertionError("Decision file has the wrong source/target versions")
    specs = defaultdict(dict)
    expected_total = 0
    scheduled = set()
    for spec in decision["reviewed_pairs"]:
        video = spec["video"]
        keep_id, drop_id = spec["keep_track_id"], spec["drop_track_id"]
        key = (keep_id, drop_id)
        if key in specs[video]:
            raise AssertionError(f"Duplicate reviewed pair: {video} {key}")
        frames = spec["frames"]
        if frames != sorted(set(frames)) or len(frames) != spec["expected_nested_frames"]:
            raise AssertionError(f"Invalid frame list for {video} {key}")
        if spec.get("visual_review_status", "").startswith("uncertain"):
            raise AssertionError(f"Uncertain pair must not be edited: {video} {key}")
        frame_set = set(frames)
        specs[video][key] = {**spec, "planned_frames": frame_set}
        for frame in frames:
            op = (video, frame, drop_id)
            if op in scheduled:
                raise AssertionError(f"Conflicting duplicate drop decision: {op}")
            scheduled.add(op)
        expected_total += len(frames)
    if len(decision["reviewed_pairs"]) != 11 or expected_total != 1139:
        raise AssertionError(f"Unexpected review scope: pairs={len(decision['reviewed_pairs'])}, rows={expected_total}")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    STAGING.mkdir()
    observed = defaultdict(list)
    actual_edits = []
    changed_frames = set()
    videos = frames_total = input_boxes = output_boxes = 0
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
                for (keep_id, drop_id), spec in pair_specs.items():
                    if frame_index not in spec["planned_frames"]:
                        continue
                    big_rows, small_rows = by_id.get(keep_id, []), by_id.get(drop_id, [])
                    if len(big_rows) != 1 or len(small_rows) != 1:
                        raise AssertionError(f"Expected one row for each reviewed ID at {video}:{frame_index} {keep_id}/{drop_id}")
                    bigger, smaller = big_rows[0], small_rows[0]
                    expected_class = spec["class"]
                    if bigger.get("class") != expected_class or smaller.get("class") != expected_class:
                        raise AssertionError(f"Class mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    big_area, small_area = area(bigger["xyxy"]), area(smaller["xyxy"])
                    small_coverage = coverage(smaller["xyxy"], bigger["xyxy"])
                    area_ratio = big_area / max(small_area, 1.0)
                    if small_coverage < MIN_COVERAGE or area_ratio < MIN_AREA_RATIO:
                        raise AssertionError(f"Reviewed geometry no longer qualifies at {video}:{frame_index}")
                    if drop_id in {
                        row.get(field) for row in rows
                        for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
                    }:
                        raise AssertionError(f"Drop ID is referenced by a rider association at {video}:{frame_index}")
                    observed[(video, keep_id, drop_id)].append(frame_index)
                    remove_ids.add(drop_id)
                    actual_edits.append({
                        "video": video, "frame": frame_index,
                        "class": expected_class, "keep_track_id": keep_id,
                        "drop_track_id": drop_id,
                        "small_box_coverage": round(small_coverage, 4),
                        "larger_to_smaller_area_ratio": round(area_ratio, 4),
                    })
                if len(remove_ids) != sum(
                    frame_index in spec["planned_frames"]
                    for spec in pair_specs.values()
                ):
                    raise AssertionError(f"Multiple reviewed drops collide on same ID at {video}:{frame_index}")
                if remove_ids:
                    changed_frames.add((video, frame_index))
                record["detections"] = [row for row in rows if row.get("track_id") not in remove_ids]
                output_boxes += len(record["detections"])
                frames_total += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    for spec in decision["reviewed_pairs"]:
        key = (spec["video"], spec["keep_track_id"], spec["drop_track_id"])
        if observed[key] != spec["frames"]:
            raise AssertionError(f"Exact reviewed frame list mismatch for {key}")

    if (videos, frames_total, input_boxes, output_boxes) != (13, 26667, 2172934, 2171795):
        raise AssertionError(f"Unexpected totals: {videos=} {frames_total=} {input_boxes=} {output_boxes=}")

    # Verify every staged annotation against the parent: only approved rows may differ.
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
                expected = [row for row in before["detections"] if row.get("track_id") not in drop_ids]
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation difference at {video}:{frame_index}")
                checked_removed += len(before["detections"]) - len(after["detections"])
                ids = [row.get("track_id") for row in after["detections"]
                       if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed for {video}")
    if checked_removed != expected_total:
        raise AssertionError(f"Expected {expected_total} exact removals, got {checked_removed}")

    audit = {
        "status": "passed", "version": 113, "parent_version": 112,
        "videos": videos, "frames": frames_total,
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
            "only the 1,139 visually reviewed smaller-box rows were removed on exact nested frames",
            "all removed rows meet the per-frame containment and area-ratio thresholds",
            "small-track observations outside reviewed overlap frames remain unchanged",
            "no reviewed drop ID was referenced by a rider association on edited frames",
            "all other annotation fields, order, and IDs are byte-value equivalent at parsed JSON level",
            "no tracked ID is duplicated within a frame after repair",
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
