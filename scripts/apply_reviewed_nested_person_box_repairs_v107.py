"""Remove reviewed partial-person duplicates only on exact nested frames."""

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v106"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v107"
STAGING = ROOT / "botsort_by_class_60_repaired_v107.partial"
DECISIONS = GAP / "nested_person_track_pairs_v106_review_decision.json"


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
    if (decision["source_version"], decision["target_version"]) != (106, 107):
        raise AssertionError("Decision file has the wrong source/target versions")
    specs = {item["video"]: item for item in decision["reviewed_pairs"]}
    if set(specs) != {"neu_001", "neu_003"}:
        raise AssertionError(f"Unexpected videos in decision file: {sorted(specs)}")
    expected_counts = {"neu_001": 99, "neu_003": 77}
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, got {len(source_files)}")

    STAGING.mkdir()
    edits = defaultdict(list)
    track_counts_before = Counter()
    videos = frames = input_boxes = output_boxes = 0
    for source_path in source_files:
        video = source_path.stem
        spec = specs.get(video)
        target_path = STAGING / source_path.name
        videos += 1
        with source_path.open(encoding="utf-8") as src, target_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                if spec:
                    keep_id, drop_id = spec["keep_track_id"], spec["drop_track_id"]
                    track_counts_before[(video, keep_id)] += sum(r.get("track_id") == keep_id for r in rows)
                    track_counts_before[(video, drop_id)] += sum(r.get("track_id") == drop_id for r in rows)
                remove = False
                if spec and frame_index in set(spec["frames"]):
                    kept = [r for r in rows if r.get("track_id") == spec["keep_track_id"]]
                    dropped = [r for r in rows if r.get("track_id") == spec["drop_track_id"]]
                    if len(kept) != 1 or len(dropped) != 1:
                        raise AssertionError(f"Missing/repeated reviewed IDs at {video}:{frame_index}")
                    bigger, smaller = kept[0], dropped[0]
                    if bigger.get("class") != "person" or smaller.get("class") != "person":
                        raise AssertionError(f"Unexpected class at {video}:{frame_index}")
                    big_area, small_area = area(bigger["xyxy"]), area(smaller["xyxy"])
                    small_coverage = coverage(smaller["xyxy"], bigger["xyxy"])
                    if big_area < small_area * 1.2 or small_coverage < 0.90:
                        raise AssertionError(
                            f"Nested geometry no longer holds at {video}:{frame_index}: "
                            f"area ratio={big_area/max(small_area, 1):.3f}, coverage={small_coverage:.3f}"
                        )
                    linked_ids = {
                        row.get(field)
                        for row in rows
                        for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
                    }
                    if spec["drop_track_id"] in linked_ids:
                        raise AssertionError(f"Drop ID is referenced by a rider link at {video}:{frame_index}")
                    remove = True
                    edits[video].append({
                        "frame": frame_index,
                        "removed_track_id": spec["drop_track_id"],
                        "retained_track_id": spec["keep_track_id"],
                        "box": smaller,
                        "larger_box_coverage": round(small_coverage, 4),
                        "area_ratio": round(big_area / max(small_area, 1.0), 4),
                    })
                after_rows = [r for r in rows if not (remove and r.get("track_id") == spec["drop_track_id"])]
                record["detections"] = after_rows
                output_boxes += len(after_rows)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    for video, count in expected_counts.items():
        spec = specs[video]
        actual = [row["frame"] for row in edits[video]]
        if len(actual) != count or actual != spec["frames"]:
            raise AssertionError(f"Unexpected removal frame set for {video}: {len(actual)} rows")
        if track_counts_before[(video, spec["drop_track_id"])] != (122 if video == "neu_001" else 135):
            raise AssertionError(f"Unexpected full lifetime for drop ID in {video}")

    # Compare every output row with the one exact framewise removal plan.
    changed = 0
    for source_path in source_files:
        video = source_path.stem
        spec = specs.get(video)
        target_path = STAGING / source_path.name
        with source_path.open(encoding="utf-8") as src, target_path.open(encoding="utf-8") as dst:
            for frame_index, (source_line, target_line) in enumerate(zip(src, dst)):
                before, after = json.loads(source_line), json.loads(target_line)
                should_remove = bool(spec and frame_index in set(spec["frames"]))
                expected = [
                    row for row in before["detections"]
                    if not (should_remove and row.get("track_id") == spec["drop_track_id"])
                ]
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {video}:{frame_index}")
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation change at {video}:{frame_index}")
                if should_remove:
                    changed += len(before["detections"]) - len(expected)
                ids = [row.get("track_id") for row in after["detections"] if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate track ID within frame at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (videos, frames, input_boxes, output_boxes, changed) != (13, 26667, 2174217, 2174041, 176):
        raise AssertionError(
            f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=} {changed=}"
        )

    audit = {
        "status": "passed",
        "version": 107,
        "parent_version": 106,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_partial_person_box_observations": changed,
        "decisions": decision["reviewed_pairs"],
        "actual_edits": dict(edits),
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only the 99 NEU_001 and 77 NEU_003 nested partial-person boxes were removed",
            "all 176 removals meet the source-reviewed box containment and area-ratio rule",
            "both track IDs and all out-of-match-frame rows remain unchanged",
            "all other classes, boxes, confidence values, IDs, ordering, and frame records are unchanged",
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
