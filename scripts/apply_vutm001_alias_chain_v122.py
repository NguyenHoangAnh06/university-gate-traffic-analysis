"""Apply the visually reviewed VUTM_001 parked-bike ID merge as V122."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v121"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v122"
STAGING = ROOT / "botsort_by_class_60_repaired_v122.partial"
DECISIONS = GAP / "vutm001_alias_chain_decision_v122.json"
CANONICAL = 80359
SMALL_BRIDGE = 78349
BRIDGE_START_FRAME = 2591


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (121, 122):
        raise AssertionError("Decision has incorrect source/target versions")
    if decision.get("video") != "vutm_001" or decision.get("canonical_track_id") != CANONICAL:
        raise AssertionError("Decision targets an unexpected video or canonical ID")

    alias_map = {
        int(item["from_track_id"]): set(item["observed_frames"])
        for item in decision["alias_tracks"]
    }
    small_remap = set(decision["small_bridge_remap_frames"])
    small_suppress = set(decision["small_bridge_suppress_frames"])
    if small_remap & small_suppress:
        raise AssertionError("Small-track remap and suppression frames overlap")
    rider_remaps = {
        (item["frame"], item["row_index"], item["track_id"], item["field"]): item
        for item in decision["rider_link_remaps"]
    }
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    if STAGING.exists():
        existing = list(STAGING.iterdir())
        if any(not p.is_file() for p in existing) or {p.name for p in existing} != {p.name for p in source_files}:
            raise AssertionError(f"Unexpected staging contents in {STAGING}")
    else:
        STAGING.mkdir()

    frame_count = box_count = changed_frames = alias_remaps = bridge_remaps = removed = link_remaps = 0
    changed_list, edits = [], []
    target_source = SOURCE / "vutm_001.jsonl"
    target_output = STAGING / "vutm_001.jsonl"
    with target_source.open(encoding="utf-8") as src, target_output.open("w", encoding="utf-8", newline="\n") as dst:
        for frame_index, line in enumerate(src):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame_index:
                raise AssertionError(f"Noncanonical frame at VUTM_001:{frame_index}")
            rows = record["detections"]
            before_count = len(rows)
            present_aliases = {tid for tid, frames in alias_map.items()
                               if frame_index in frames and any(r.get("track_id") == tid for r in rows)}
            present_chain = present_aliases | ({CANONICAL} if any(r.get("track_id") == CANONICAL for r in rows) else set())
            if len(present_chain) > 1:
                raise AssertionError(f"Canonical ID collision in decision at frame {frame_index}: {sorted(present_chain)}")
            if frame_index in small_suppress:
                small_rows = [r for r in rows if r.get("track_id") == SMALL_BRIDGE]
                if len(small_rows) != 1 or not present_chain:
                    raise AssertionError(f"Invalid reviewed partial-box suppression at frame {frame_index}")
                rows = [r for r in rows if r.get("track_id") != SMALL_BRIDGE]
                removed += 1

            for row_index, row in enumerate(rows):
                track_id = row.get("track_id")
                if track_id in alias_map:
                    if frame_index not in alias_map[track_id] or row.get("class") != "motorcycle":
                        raise AssertionError(f"Unreviewed alias occurrence at frame {frame_index}: {track_id}")
                    row["track_id"] = CANONICAL
                    alias_remaps += 1
                    edits.append({"frame": frame_index, "from_track_id": track_id,
                                  "to_track_id": CANONICAL, "kind": "large_track_fragment"})
                elif track_id == SMALL_BRIDGE and frame_index in small_remap:
                    if row.get("class") != "motorcycle":
                        raise AssertionError(f"Small bridge class mismatch at frame {frame_index}")
                    row["track_id"] = CANONICAL
                    bridge_remaps += 1
                    edits.append({"frame": frame_index, "from_track_id": SMALL_BRIDGE,
                                  "to_track_id": CANONICAL, "kind": "solo_small_bridge"})

            for row_index, row in enumerate(rows):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    old_id = row.get(field)
                    if old_id in alias_map or (old_id == SMALL_BRIDGE and frame_index >= BRIDGE_START_FRAME):
                        row[field] = CANONICAL
                        link_remaps += 1

            ids = [r.get("track_id") for r in rows if r.get("track_id") is not None]
            if len(ids) != len(set(ids)):
                raise AssertionError(f"Duplicate tracked ID after merge at frame {frame_index}")
            if len(rows) != before_count and frame_index not in small_suppress:
                raise AssertionError(f"Unexpected box count change at frame {frame_index}")
            if len(rows) != before_count or present_aliases or frame_index in small_remap:
                changed_frames += 1
                changed_list.append(frame_index)
            box_count += len(rows)
            frame_count += 1
            record["detections"] = rows
            dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    other_frame_count = other_box_count = 0
    for path in source_files:
        if path.name != target_source.name:
            with path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != index:
                        raise AssertionError(f"Noncanonical frame in {path.name}:{index}")
                    other_frame_count += 1
                    other_box_count += len(record["detections"])
            (STAGING / path.name).write_bytes(path.read_bytes())
    total_frames = frame_count + other_frame_count
    if total_frames != 26667 or len(source_files) != 13:
        raise AssertionError(f"Frame/video totals changed: {total_frames}, {len(source_files)}")
    if alias_remaps != decision["expected_alias_observations_remapped"]:
        raise AssertionError("Alias remap count does not match reviewed decision")
    if bridge_remaps != decision["expected_small_bridge_observations_remapped"]:
        raise AssertionError("Small bridge remap count does not match reviewed decision")
    if removed != decision["expected_small_partial_rows_removed"]:
        raise AssertionError("Small partial suppression count does not match reviewed decision")
    if changed_frames != decision["expected_changed_frames"]:
        raise AssertionError(f"Changed-frame count {changed_frames} differs from decision")
    if link_remaps != len(rider_remaps):
        raise AssertionError(f"Rider-link remaps {link_remaps} differ from decision {len(rider_remaps)}")

    # Reconstruct every changed VUTM_001 frame and confirm only the reviewed ID operations occurred.
    checked_alias = checked_bridge = checked_removed = 0
    with target_source.open(encoding="utf-8") as src, target_output.open(encoding="utf-8") as dst:
        for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
            before = json.loads(before_line)
            after = json.loads(after_line)
            expected = [dict(row) for row in before["detections"]]
            if frame_index in small_suppress:
                expected = [r for r in expected if r.get("track_id") != SMALL_BRIDGE]
                checked_removed += 1
            for row in expected:
                old_id = row.get("track_id")
                if old_id in alias_map:
                    if frame_index not in alias_map[old_id]:
                        raise AssertionError(f"Alias occurs outside reviewed frames at {frame_index}:{old_id}")
                    row["track_id"] = CANONICAL
                    checked_alias += 1
                elif old_id == SMALL_BRIDGE and frame_index in small_remap:
                    row["track_id"] = CANONICAL
                    checked_bridge += 1
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) in alias_map or (row.get(field) == SMALL_BRIDGE and frame_index >= BRIDGE_START_FRAME):
                        row[field] = CANONICAL
            if expected != after["detections"]:
                raise AssertionError(f"Unexpected annotation change at VUTM_001:{frame_index}")
    if checked_alias != alias_remaps or checked_bridge != bridge_remaps or checked_removed != removed:
        raise AssertionError("Reconstructed ID-edit counts differ")

    output_box_total = box_count + other_box_count
    input_box_total = output_box_total + removed
    audit = {
        "status": "passed", "version": 122, "parent_version": 121,
        "videos": 13, "frames": total_frames,
        "input_boxes": input_box_total, "output_boxes": output_box_total,
        "remapped_large_track_observations": alias_remaps,
        "remapped_small_bridge_observations": bridge_remaps,
        "removed_reviewed_partial_box_observations": removed,
        "remapped_rider_associations": link_remaps,
        "changed_video_frame_pairs": changed_frames,
        "decision_file": DECISIONS.name,
        "decision": decision,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only reviewed VUTM_001 motorcycle IDs were merged into canonical ID 80359",
            "small ID 78349 was merged only after the reviewed chain start; pre-chain observations were kept",
            "small partial boxes were removed only when the reviewed chain ID was also present",
            "box geometry, class, confidence, metadata, and detection order were retained",
            "rider links to merged IDs were remapped",
            "no duplicate tracked ID exists within any frame",
        ],
        "actual_edits": edits,
        "changed_frames": changed_list,
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "remapped_large_track_observations", "remapped_small_bridge_observations",
        "removed_reviewed_partial_box_observations", "changed_video_frame_pairs",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
