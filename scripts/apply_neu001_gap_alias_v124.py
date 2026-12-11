"""Merge a visually reviewed four-frame NEU_001 ID fragment into V124."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v123"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v124"
STAGING = ROOT / "botsort_by_class_60_repaired_v124.partial"
DECISIONS = GAP / "neu001_gap_alias_decision_v124.json"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    decision = json.loads(DECISIONS.read_text(encoding="utf-8"))
    if (decision.get("source_version"), decision.get("target_version")) != (123, 124):
        raise AssertionError("Decision has incorrect source/target versions")
    video = decision["video"]
    old_id, keep_id = decision["from_track_id"], decision["to_track_id"]
    frames = set(decision["frames"])
    if frames != {387, 388, 389, 390} or len(frames) != decision["observations"]:
        raise AssertionError("Unexpected reviewed frame range")
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    if STAGING.exists():
        existing = list(STAGING.iterdir())
        if any(not p.is_file() for p in existing) or {p.name for p in existing} != {p.name for p in source_files}:
            raise AssertionError(f"Unexpected staging contents in {STAGING}")
    else:
        STAGING.mkdir()

    total_frames = total_boxes = remapped = changed_frames = 0
    changed = []
    expected_rows = []
    for source_path in source_files:
        target = STAGING / source_path.name
        if source_path.stem != video:
            target.write_bytes(source_path.read_bytes())
            with source_path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != index:
                        raise AssertionError(f"Noncanonical frame in {source_path.name}:{index}")
                    total_frames += 1
                    total_boxes += len(record["detections"])
            continue
        with source_path.open(encoding="utf-8") as src, target.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame in {video}:{frame_index}")
                rows = record["detections"]
                old_rows = [row for row in rows if row.get("track_id") == old_id]
                keeper_rows = [row for row in rows if row.get("track_id") == keep_id]
                if frame_index in frames:
                    if len(old_rows) != 1 or old_rows[0].get("class") != decision["class"]:
                        raise AssertionError(f"Reviewed old ID missing or changed at {frame_index}")
                    if keeper_rows:
                        raise AssertionError(f"Keeper and old ID co-occur at {frame_index}")
                    old_rows[0]["track_id"] = keep_id
                    remapped += 1
                    changed_frames += 1
                    changed.append(frame_index)
                elif old_rows:
                    raise AssertionError(f"Old ID appears outside reviewed frames at {frame_index}")
                ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate ID after merge at {frame_index}")
                expected_rows.append((frame_index, [dict(row) for row in rows]))
                total_frames += 1
                total_boxes += len(rows)
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    if total_frames != 26667 or remapped != len(frames):
        raise AssertionError(f"Unexpected totals: {total_frames} frames, {remapped} remaps")

    target_source = SOURCE / f"{video}.jsonl"
    target_output = STAGING / f"{video}.jsonl"
    with target_source.open(encoding="utf-8") as src, target_output.open(encoding="utf-8") as dst:
        for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
            before = json.loads(before_line)
            after = json.loads(after_line)
            expected = [dict(row) for row in before["detections"]]
            for row in expected:
                if row.get("track_id") == old_id and frame_index in frames:
                    row["track_id"] = keep_id
            if expected != after["detections"]:
                raise AssertionError(f"Unexpected label change at {video}:{frame_index}")
    audit = {
        "status": "passed", "version": 124, "parent_version": 123,
        "videos": 13, "frames": total_frames,
        "input_boxes": total_boxes, "output_boxes": total_boxes,
        "changed_video_frame_pairs": changed_frames,
        "remapped_track_observations": remapped,
        "removed_boxes": 0,
        "decision_file": DECISIONS.name,
        "decision": decision,
        "changed_frames": changed,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only reviewed ID 14437 observations at frames 387–390 were remapped to ID 8149",
            "box geometry, class, confidence, metadata, detection count, and order were preserved",
            "no duplicate tracked ID exists within any frame",
        ],
    }
    for name in ("audit.json", "integrity_audit.json"):
        (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({key: audit[key] for key in (
        "status", "videos", "frames", "input_boxes", "output_boxes",
        "remapped_track_observations", "changed_video_frame_pairs",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
