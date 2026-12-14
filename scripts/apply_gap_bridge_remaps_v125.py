"""Apply exact, visually reviewed gap-bridge ID remaps as V125."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v124"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v125"
STAGING = ROOT / "botsort_by_class_60_repaired_v125.partial"
DECISIONS = GAP / "gap_bridge_decision_v125.json"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (124, 125):
        raise AssertionError("Decision has incorrect source/target versions")
    operations = defaultdict(dict)
    for bridge in decision["reviewed_bridges"]:
        if bridge["frames"] != sorted(set(bridge["frames"])) or len(bridge["frames"]) != bridge["expected_observations"]:
            raise AssertionError(f"Invalid frame list for {bridge}")
        for frame in bridge["frames"]:
            mapping = bridge["from_track_id"]
            target = bridge["to_track_id"]
            if mapping in operations[(bridge["video"], frame)]:
                raise AssertionError(f"Duplicate remap at {bridge['video']}:{frame}:{mapping}")
            operations[(bridge["video"], frame)][mapping] = target
    associations = {
        (row["video"], row["frame"], row["row_index"], row["field"]): row
        for row in decision["association_remaps"]
    }
    if len(associations) != len(decision["association_remaps"]):
        raise AssertionError("Duplicate association remap operation")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    expected_names = {path.name for path in source_files}
    if STAGING.exists():
        existing = list(STAGING.iterdir())
        if any(not path.is_file() for path in existing) or {path.name for path in existing} != expected_names:
            raise AssertionError(f"Unexpected staging contents in {STAGING}")
    else:
        STAGING.mkdir()

    frame_count = box_count = remapped = link_remapped = 0
    changed_frames = set()
    for source_path in source_files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                rows = record["detections"]
                frame_ops = operations.get((video, frame_index), {})
                before_ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
                if len(before_ids) != len(set(before_ids)):
                    raise AssertionError(f"Duplicate source ID at {video}:{frame_index}")
                for from_id, to_id in frame_ops.items():
                    sources = [row for row in rows if row.get("track_id") == from_id]
                    if len(sources) != 1 or sources[0].get("class") not in {
                        bridge["class"] for bridge in decision["reviewed_bridges"]
                        if bridge["video"] == video and bridge["from_track_id"] == from_id and frame_index in bridge["frames"]
                    }:
                        raise AssertionError(f"Reviewed alternate missing/class mismatch at {video}:{frame_index}:{from_id}")
                    if any(row.get("track_id") == to_id for row in rows):
                        raise AssertionError(f"Keeper and alternate collide at {video}:{frame_index}:{to_id}")
                    sources[0]["track_id"] = to_id
                    remapped += 1
                    changed_frames.add((video, frame_index))

                for row_index, row in enumerate(rows):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        key = (video, frame_index, row_index, field)
                        if key not in associations:
                            continue
                        spec = associations[key]
                        if row.get("track_id") != spec["track_id"] or row.get(field) != spec["from_track_id"]:
                            raise AssertionError(f"Association source changed before remap: {spec}")
                        row[field] = spec["to_track_id"]
                        link_remapped += 1
                        changed_frames.add((video, frame_index))

                after_ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
                if len(after_ids) != len(set(after_ids)):
                    raise AssertionError(f"Duplicate tracked ID after remap at {video}:{frame_index}")
                box_count += len(rows)
                frame_count += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if frame_count != 26667 or remapped != decision["expected_remapped_observations"]:
        raise AssertionError(f"Unexpected output totals: frames={frame_count}, remapped={remapped}")
    if len(changed_frames) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError("Changed-frame count differs from reviewed decision")
    if link_remapped != len(associations):
        raise AssertionError("Association remap count differs from decision")

    checked_remaps = checked_links = 0
    for source_path in source_files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before = json.loads(before_line)
                after = json.loads(after_line)
                expected = [dict(row) for row in before["detections"]]
                for row in expected:
                    from_id = row.get("track_id")
                    to_id = operations.get((video, frame_index), {}).get(from_id)
                    if to_id is not None:
                        row["track_id"] = to_id
                        checked_remaps += 1
                for row_index, row in enumerate(expected):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        spec = associations.get((video, frame_index, row_index, field))
                        if spec:
                            row[field] = spec["to_track_id"]
                            checked_links += 1
                if expected != after["detections"]:
                    raise AssertionError(f"Unexpected label diff at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if checked_remaps != remapped or checked_links != link_remapped:
        raise AssertionError("Reconstructed ID-edit counts differ")

    audit = {
        "status": "passed", "version": 125, "parent_version": 124,
        "videos": 13, "frames": frame_count,
        "input_boxes": box_count, "output_boxes": box_count,
        "remapped_track_observations": remapped,
        "remapped_rider_associations": link_remapped,
        "removed_boxes": 0,
        "changed_video_frame_pairs": len(changed_frames),
        "decision_file": DECISIONS.name,
        "decision": decision,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only visually reviewed alternate-ID observations inside exact bridge intervals were remapped",
            "all original detections, boxes, classes, confidence values, and order were preserved",
            "rider links to remapped IDs were updated",
            "no duplicate tracked ID exists within any frame",
        ],
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "remapped_track_observations", "remapped_rider_associations",
        "changed_video_frame_pairs",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
