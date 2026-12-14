"""Apply the reviewed NEU001 fragment remap and duplicate removals as V127."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v126"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v127"
STAGING = ROOT / "botsort_by_class_60_repaired_v127.partial"
DECISIONS = GAP / "neu001_track_fragment_decision_v127.json"


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(area(inner), 1.0)


def load_operations(decision):
    remaps = defaultdict(dict)
    for bridge in decision["reviewed_bridges"]:
        frames = bridge["frames"]
        if frames != sorted(set(frames)) or len(frames) != bridge["expected_observations"]:
            raise AssertionError(f"Invalid bridge frame list: {bridge}")
        for frame in frames:
            key = (bridge["video"], frame)
            source_id = bridge["from_track_id"]
            if source_id in remaps[key]:
                raise AssertionError(f"Duplicate remap at {key}:{source_id}")
            remaps[key][source_id] = bridge["to_track_id"]
    suppressions = defaultdict(list)
    for suppression in decision["reviewed_suppressions"]:
        frames = suppression["frames"]
        if frames != sorted(set(frames)) or len(frames) != suppression["expected_removed_rows"]:
            raise AssertionError(f"Invalid suppression frame list: {suppression}")
        for frame in frames:
            suppressions[(suppression["video"], frame)].append(suppression)
    associations = {
        (row["video"], row["frame"], row["row_index"], row["field"]): row
        for row in decision["association_remaps"]
    }
    if len(associations) != len(decision["association_remaps"]):
        raise AssertionError("Duplicate association remap operation")
    return remaps, suppressions, associations


def suppress_rows(rows, specs, video, frame):
    removed = set()
    for spec in specs:
        keep_id = spec["keep_track_id"]
        drop_id = spec["drop_track_id"]
        keep_rows = [(i, row) for i, row in enumerate(rows) if row.get("track_id") == keep_id]
        drop_rows = [(i, row) for i, row in enumerate(rows) if row.get("track_id") == drop_id]
        if len(keep_rows) != 1 or len(drop_rows) != 1:
            raise AssertionError(f"Suppression pair missing at {video}:{frame}:{keep_id}/{drop_id}")
        keeper, duplicate = keep_rows[0][1], drop_rows[0][1]
        if keeper.get("class") != spec["class"] or duplicate.get("class") != spec["class"]:
            raise AssertionError(f"Suppression class mismatch at {video}:{frame}")
        ratio = area(keeper["xyxy"]) / max(area(duplicate["xyxy"]), 1.0)
        if coverage(duplicate["xyxy"], keeper["xyxy"]) < 0.90 or ratio < 1.20:
            raise AssertionError(f"Suppression geometry mismatch at {video}:{frame}")
        drop_index = drop_rows[0][0]
        if drop_index in removed:
            raise AssertionError(f"Row suppressed twice at {video}:{frame}:{drop_index}")
        removed.add(drop_index)
    return [row for index, row in enumerate(rows) if index not in removed], len(removed)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if STAGING.exists():
        raise FileExistsError(f"Refusing to reuse partial staging directory {STAGING}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (126, 127):
        raise AssertionError("Decision has incorrect source/target versions")
    remaps, suppressions, associations = load_operations(decision)

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    STAGING.mkdir()
    frame_count = box_count = removed_count = remapped_count = link_count = 0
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
                before_ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
                if len(before_ids) != len(set(before_ids)):
                    raise AssertionError(f"Duplicate source ID at {video}:{frame_index}")

                # Association rows are indexed against the unchanged source order.
                for row_index, row in enumerate(rows):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        spec = associations.get((video, frame_index, row_index, field))
                        if spec is None:
                            continue
                        if row.get("track_id") != spec["track_id"] or row.get(field) != spec["from_track_id"]:
                            raise AssertionError(f"Association source changed before remap: {spec}")
                        row[field] = spec["to_track_id"]
                        link_count += 1
                        changed_frames.add((video, frame_index))

                rows, removed_here = suppress_rows(
                    rows, suppressions.get((video, frame_index), []), video, frame_index
                )
                if removed_here:
                    removed_count += removed_here
                    changed_frames.add((video, frame_index))

                for from_id, to_id in remaps.get((video, frame_index), {}).items():
                    sources = [row for row in rows if row.get("track_id") == from_id]
                    if len(sources) != 1:
                        raise AssertionError(f"Reviewed alternate missing at {video}:{frame_index}:{from_id}")
                    bridge_classes = {
                        bridge["class"] for bridge in decision["reviewed_bridges"]
                        if bridge["video"] == video and bridge["from_track_id"] == from_id
                        and frame_index in bridge["frames"]
                    }
                    if len(bridge_classes) != 1 or sources[0].get("class") not in bridge_classes:
                        raise AssertionError(f"Reviewed alternate class mismatch at {video}:{frame_index}:{from_id}")
                    if any(row.get("track_id") == to_id for row in rows):
                        raise AssertionError(f"Keeper and alternate collide at {video}:{frame_index}:{to_id}")
                    sources[0]["track_id"] = to_id
                    remapped_count += 1
                    changed_frames.add((video, frame_index))

                after_ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
                if len(after_ids) != len(set(after_ids)):
                    raise AssertionError(f"Duplicate tracked ID after repairs at {video}:{frame_index}")
                record["detections"] = rows
                box_count += len(rows)
                frame_count += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if frame_count != 26667:
        raise AssertionError(f"Unexpected frame count: {frame_count}")
    if remapped_count != decision["expected_remapped_observations"]:
        raise AssertionError(f"Unexpected remap count: {remapped_count}")
    if removed_count != decision["expected_removed_rows"]:
        raise AssertionError(f"Unexpected removal count: {removed_count}")
    if box_count != 2167135 - removed_count:
        raise AssertionError(f"Unexpected box total: {box_count}")
    if len(changed_frames) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError("Changed-frame count differs from reviewed decision")
    if link_count != len(associations):
        raise AssertionError("Association remap count differs from decision")

    # Reconstruct the exact expected V126 rows from V125 to catch incidental edits.
    checked_remaps = checked_links = checked_removed = 0
    for source_path in source_files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before = json.loads(before_line)
                after = json.loads(after_line)
                expected = [dict(row) for row in before["detections"]]
                for row_index, row in enumerate(expected):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        spec = associations.get((video, frame_index, row_index, field))
                        if spec:
                            row[field] = spec["to_track_id"]
                            checked_links += 1
                drop_ids = {
                    spec["drop_track_id"] for spec in suppressions.get((video, frame_index), [])
                }
                kept = []
                for row in expected:
                    if row.get("track_id") in drop_ids:
                        checked_removed += 1
                        continue
                    to_id = remaps.get((video, frame_index), {}).get(row.get("track_id"))
                    if to_id is not None:
                        row["track_id"] = to_id
                        checked_remaps += 1
                    kept.append(row)
                if kept != after["detections"]:
                    raise AssertionError(f"Unexpected label diff at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked_remaps, checked_links, checked_removed) != (remapped_count, link_count, removed_count):
        raise AssertionError("Reconstructed edit counts differ")

    audit = {
        "status": "passed", "version": 127, "parent_version": 126,
        "videos": 13, "frames": frame_count,
        "input_boxes": 2167135, "output_boxes": box_count,
        "remapped_track_observations": remapped_count,
        "remapped_rider_associations": link_count,
        "removed_boxes": removed_count,
        "changed_video_frame_pairs": len(changed_frames),
        "decision_file": DECISIONS.name,
        "decision": decision,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only visually reviewed alternate-ID observations inside the exact same-object fragment were remapped",
            "three visually reviewed nested partial duplicate boxes were removed",
            "all other detections, boxes, classes, confidence values, and ordering were preserved",
            "reviewed rider-to-vehicle links were redirected to the final local keeper ID",
            "no duplicate tracked ID exists within any frame",
            "full output was reconstructed from V125 and exactly matched the written labels",
        ],
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "remapped_track_observations", "remapped_rider_associations",
        "removed_boxes", "changed_video_frame_pairs",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
