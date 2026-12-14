"""Apply the reviewed NEU person sub-box repairs on exact frames only."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v109"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v110"
STAGING = ROOT / "botsort_by_class_60_repaired_v110.partial"
DECISIONS = GAP / "nested_person_track_pairs_v109_review_decision.json"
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
    if (decision["source_version"], decision["target_version"]) != (109, 110):
        raise AssertionError("Decision file has the wrong source/target versions")
    specs = defaultdict(dict)
    expected_total = 0
    for spec in decision["reviewed_pairs"]:
        pair = (spec["keep_track_id"], spec["drop_track_id"])
        if pair in specs[spec["video"]]:
            raise AssertionError(f"Duplicate reviewed pair: {spec['video']} {pair}")
        if spec["frames"] != sorted(set(spec["frames"])):
            raise AssertionError(f"Invalid frames for {spec['video']} {pair}")
        if len(spec["frames"]) != spec["expected_nested_frames"]:
            raise AssertionError(f"Unexpected frame count for {spec['video']} {pair}")
        specs[spec["video"]][pair] = {**spec, "planned_frames": set(spec["frames"])}
        expected_total += len(spec["frames"])
    if len(decision["reviewed_pairs"]) != 8 or expected_total != 103:
        raise AssertionError(f"Unexpected review scope: {len(decision['reviewed_pairs'])} pairs, {expected_total} rows")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(source_files)}")
    STAGING.mkdir()
    observed = defaultdict(list)
    edits = defaultdict(list)
    videos = frames = input_boxes = output_boxes = 0
    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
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
                for (keep_id, drop_id), spec in pair_specs.items():
                    big_rows, small_rows = by_id.get(keep_id, []), by_id.get(drop_id, [])
                    if bool(big_rows) != bool(small_rows) or not big_rows:
                        continue
                    if len(big_rows) != 1 or len(small_rows) != 1:
                        raise AssertionError(f"Repeated candidate ID at {video}:{frame_index}")
                    bigger, smaller = big_rows[0], small_rows[0]
                    if bigger.get("class") != "person" or smaller.get("class") != "person":
                        raise AssertionError(f"Unexpected class at {video}:{frame_index}")
                    big_area, small_area = area(bigger["xyxy"]), area(smaller["xyxy"])
                    small_coverage = coverage(smaller["xyxy"], bigger["xyxy"])
                    qualifies = big_area >= small_area * MIN_AREA_RATIO and small_coverage >= MIN_COVERAGE
                    expected = frame_index in spec["planned_frames"]
                    if qualifies != expected:
                        raise AssertionError(f"Decision/geometry mismatch at {video}:{frame_index} {keep_id}/{drop_id}")
                    if not qualifies:
                        continue
                    observed[(video, keep_id, drop_id)].append(frame_index)
                    links = {
                        row.get(field) for row in rows
                        for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
                    }
                    if drop_id in links:
                        raise AssertionError(f"Drop ID has a rider association at {video}:{frame_index}")
                    remove_ids.add(drop_id)
                    edits[video].append({
                        "frame": frame_index, "keep_track_id": keep_id, "drop_track_id": drop_id,
                        "box": smaller, "larger_box_coverage": round(small_coverage, 4),
                        "area_ratio": round(big_area / max(small_area, 1.0), 4),
                    })
                record["detections"] = [row for row in rows if row.get("track_id") not in remove_ids]
                output_boxes += len(record["detections"])
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    for spec in decision["reviewed_pairs"]:
        key = (spec["video"], spec["keep_track_id"], spec["drop_track_id"])
        if observed[key] != spec["frames"]:
            raise AssertionError(f"Unexpected exact match frames for {key}")
    if (videos, frames, input_boxes, output_boxes) != (13, 26667, 2173065, 2172962):
        raise AssertionError(f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=}")

    changed = 0
    for source_path in source_files:
        video = source_path.stem
        pair_specs = specs.get(video, {})
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                drop_ids = {drop for (_, drop), spec in pair_specs.items()
                            if frame_index in spec["planned_frames"]}
                expected = [row for row in before["detections"] if row.get("track_id") not in drop_ids]
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {video}:{frame_index}")
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation change at {video}:{frame_index}")
                changed += len(before["detections"]) - len(expected)
                ids = [row.get("track_id") for row in after["detections"] if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if changed != expected_total:
        raise AssertionError(f"Expected {expected_total} removals, got {changed}")

    audit = {
        "status": "passed", "version": 110, "parent_version": 109,
        "videos": videos, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_partial_person_box_observations": changed,
        "criteria": {"small_box_coverage_of_larger_box": MIN_COVERAGE,
                     "area_ratio_larger_to_smaller": MIN_AREA_RATIO},
        "decisions": decision["reviewed_pairs"], "actual_edits": dict(edits),
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only the 103 reviewed NEU person sub-box rows were removed",
            "all removals meet the per-frame containment threshold and source review",
            "both IDs and all small-track detections outside exact match frames remain unchanged",
            "all other annotation fields and ordering are unchanged",
            "no tracked ID is duplicated within a frame after the repair",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({k: audit[k] for k in (
        "status", "videos", "frames", "input_boxes", "output_boxes", "removed_partial_person_box_observations"
    )}, indent=2))


if __name__ == "__main__":
    main()
