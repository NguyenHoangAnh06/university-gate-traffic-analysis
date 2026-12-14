"""Apply the reviewed local ID bridges to create pseudo-label V142."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v141"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v142"
STAGING = ROOT / "botsort_by_class_60_repaired_v142.partial"
DECISIONS = ROOT / "gap_redetection_review" / "gap_bridge_decision_v142.json"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V142 labels or staging directory")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (141, 142):
        raise AssertionError("Decision has incorrect source/target versions")
    if decision.get("reviewed_suppressions") or decision.get("association_remaps"):
        raise AssertionError("This applier permits ID remaps only")

    remaps = defaultdict(dict)
    for bridge in decision["reviewed_bridges"]:
        frames = bridge["frames"]
        if frames != sorted(set(frames)) or len(frames) != bridge["expected_observations"]:
            raise AssertionError(f"Bad reviewed bridge frame list: {bridge}")
        for frame in frames:
            key = (bridge["video"], frame)
            if bridge["from_track_id"] in remaps[key]:
                raise AssertionError(f"Duplicate remap entry at {key}")
            remaps[key][bridge["from_track_id"]] = bridge

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    STAGING.mkdir()
    frame_count = box_count = remapped_count = 0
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
                for from_id, bridge in remaps.get((video, frame_index), {}).items():
                    sources = [row for row in rows if row.get("track_id") == from_id]
                    if len(sources) != 1 or sources[0].get("class") != bridge["class"]:
                        raise AssertionError(f"Reviewed alternate missing/class mismatch at {video}:{frame_index}:{from_id}")
                    to_id = bridge["to_track_id"]
                    if any(row.get("track_id") == to_id for row in rows):
                        raise AssertionError(f"Keeper and alternate collide at {video}:{frame_index}:{to_id}")
                    sources[0]["track_id"] = to_id
                    remapped_count += 1
                    changed_frames.add((video, frame_index))
                after_ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
                if len(after_ids) != len(set(after_ids)):
                    raise AssertionError(f"Duplicate tracked ID after remap at {video}:{frame_index}")
                record["detections"] = rows
                box_count += len(rows)
                frame_count += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if frame_count != 26667 or box_count != 2167133:
        raise AssertionError(f"Unexpected frame/box counts: {frame_count}/{box_count}")
    if remapped_count != decision["expected_remapped_observations"]:
        raise AssertionError(f"Unexpected remap count: {remapped_count}")
    if len(changed_frames) != decision["expected_changed_video_frame_pairs"]:
        raise AssertionError("Changed frame-pair count differs from decision")

    # Rebuild the exact expected output from the source labels, proving every non-ID field stayed fixed.
    checked = 0
    for source_path in source_files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before = json.loads(before_line)
                after = json.loads(after_line)
                expected = [dict(row) for row in before["detections"]]
                for row in expected:
                    bridge = remaps.get((video, frame_index), {}).get(row.get("track_id"))
                    if bridge:
                        row["track_id"] = bridge["to_track_id"]
                        checked += 1
                if expected != after["detections"]:
                    raise AssertionError(f"Unexpected label diff at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if checked != remapped_count:
        raise AssertionError("Reconstructed edit count differs")

    audit = {
        "status": "passed", "version": 142, "parent_version": 141,
        "videos": 13, "frames": frame_count,
        "input_boxes": 2167133, "output_boxes": box_count,
        "remapped_track_observations": remapped_count,
        "remapped_rider_associations": 0, "removed_boxes": 0,
        "changed_video_frame_pairs": len(changed_frames),
        "decision_file": DECISIONS.name, "decision": decision,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only source-observed alternate IDs in visually reviewed local bridge frames were remapped",
            "no boxes were created or removed and no coordinates/classes/confidence/order were changed",
            "no duplicate tracked ID exists within any frame",
            "full output was reconstructed from V141 and exactly matched the written detections",
        ],
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "remapped_track_observations", "removed_boxes", "changed_video_frame_pairs",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

