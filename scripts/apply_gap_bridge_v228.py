"""Apply the single root-confirmed V227 person-ID reacquisition repair."""
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v227"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v228"
DECISION = ROOT / "gap_redetection_review" / "gap_bridge_decision_v228.json"
VIDEO = "vutm_001"
OLD_ID = 41676
ALT_ID = 37662
DROP_DUPLICATES = {
    883: [685.0, 385.5, 743.0, 426.5],
    884: [686.0, 388.0, 742.0, 431.0],
}
EXPECTED_INPUT_BOXES = 2162223
EXPECTED_ALT_ROWS = 123
EXPECTED_REMAPPED = 121
EXPECTED_DROPPED = 2


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 227:
        raise AssertionError("V227 source integrity must pass before applying a gap bridge")
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    selected = [x for x in decision.get("applied_remaps", []) if x.get("video") == VIDEO]
    if len(selected) != 1 or (selected[0]["from_track_id"], selected[0]["to_track_id"]) != (ALT_ID, OLD_ID):
        raise AssertionError("Expected exactly the adjudicated VUTM001 person remap")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 source videos, got {len(paths)}")
    OUTPUT.mkdir(parents=True)
    total_frames = total_input = total_output = remapped = dropped = 0
    changed_frames = []
    duplicate_details = []
    for source_path in paths:
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {source_path.stem}:{frame_index}")
                rows = record["detections"]
                total_input += len(rows)
                changed = False
                if source_path.stem == VIDEO:
                    old_rows = [r for r in rows if r.get("track_id") == OLD_ID]
                    alt_rows = [r for r in rows if r.get("track_id") == ALT_ID]
                    if len(old_rows) > 1 or len(alt_rows) > 1:
                        raise AssertionError(f"Repeated source ID row at {VIDEO}:{frame_index}")
                    if old_rows and alt_rows:
                        if frame_index not in DROP_DUPLICATES:
                            raise AssertionError(f"Unexpected ID overlap at {VIDEO}:{frame_index}")
                        duplicate = alt_rows[0]
                        if duplicate.get("class") != "person" or duplicate.get("xyxy") != DROP_DUPLICATES[frame_index]:
                            raise AssertionError(f"Duplicate row changed at {VIDEO}:{frame_index}: {duplicate}")
                        rows = [r for r in rows if r is not duplicate]
                        dropped += 1
                        duplicate_details.append({"frame": frame_index, "class": duplicate["class"], "track_id": ALT_ID, "xyxy": duplicate["xyxy"], "conf": duplicate.get("conf")})
                        changed = True
                    elif frame_index in DROP_DUPLICATES and alt_rows:
                        raise AssertionError(f"Expected keeper and alternate collision at {VIDEO}:{frame_index}")
                    if alt_rows and frame_index not in DROP_DUPLICATES:
                        if alt_rows[0].get("class") != "person":
                            raise AssertionError(f"Unexpected class on alternate ID: {alt_rows[0]}")
                        alt_rows[0]["track_id"] = OLD_ID
                        remapped += 1
                        changed = True
                    ids = [r.get("track_id") for r in rows if r.get("track_id") is not None]
                    if len(ids) != len(set(ids)):
                        raise AssertionError(f"Duplicate target track ID after merge at {VIDEO}:{frame_index}")
                    if changed:
                        changed_frames.append(frame_index)
                total_output += len(rows)
                if changed:
                    record["detections"] = rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                total_frames += 1

    if (total_frames, total_input, remapped, dropped, total_output) != (26667, EXPECTED_INPUT_BOXES, EXPECTED_REMAPPED, EXPECTED_DROPPED, EXPECTED_INPUT_BOXES - EXPECTED_DROPPED):
        raise AssertionError({"frames": total_frames, "input_boxes": total_input, "remapped": remapped, "dropped": dropped, "output_boxes": total_output})
    if set(x["frame"] for x in duplicate_details) != set(DROP_DUPLICATES):
        raise AssertionError(f"Unexpected duplicate suppression rows: {duplicate_details}")

    # Independently reconstruct each output record from V227 and the exact decision.
    checked_frames = checked_detections = 0
    for source_path in paths:
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open(encoding="utf-8") as dst:
            for frame_index, (source_line, output_line) in enumerate(zip(src, dst)):
                before = json.loads(source_line)
                after = json.loads(output_line)
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame metadata changed at {source_path.stem}:{frame_index}")
                expected = []
                for row in before["detections"]:
                    if source_path.stem == VIDEO and row.get("track_id") == ALT_ID:
                        if frame_index in DROP_DUPLICATES:
                            continue
                        row = dict(row)
                        row["track_id"] = OLD_ID
                    expected.append(row)
                if expected != after["detections"]:
                    raise AssertionError(f"Independent reconstruction mismatch at {source_path.stem}:{frame_index}")
                checked_frames += 1
                checked_detections += len(after["detections"])

    audit = {
        "status": "passed",
        "version": 228,
        "parent_version": 227,
        "repair": "merge_person_track_after_occlusion_with_duplicate_detection_suppression",
        "video": VIDEO,
        "class": "person",
        "from_track_id": ALT_ID,
        "to_track_id": OLD_ID,
        "remapped_observations": remapped,
        "duplicate_rows_removed": dropped,
        "duplicate_details": duplicate_details,
        "changed_frames": len(changed_frames),
        "changed_frame_ranges": [min(changed_frames), max(changed_frames)],
        "counts": {"videos": 13, "frames": total_frames, "input_boxes": total_input, "output_boxes": total_output},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames, "detections_checked": checked_detections},
        "decision_file": str(DECISION.relative_to(PROJECT)),
        "checks": [
            "source V227 integrity passed",
            "the only alternate/keeper simultaneous observations are the two visually confirmed duplicate rows at f883-f884",
            "all other alternate observations were remapped to the existing pre/post-gap ID",
            "duplicate track IDs per frame are absent after remap",
            "all untouched rows and frame metadata reconstruct exactly from V227",
        ],
        "notes": "This is a conservative pseudo-label identity repair, not ground truth. No other pair was merged.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "frames": total_frames, "input_boxes": total_input, "output_boxes": total_output, "remapped": remapped, "duplicate_rows_removed": dropped, "output": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
