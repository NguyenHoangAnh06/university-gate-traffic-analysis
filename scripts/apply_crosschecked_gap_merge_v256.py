"""Merge a cross-checked same-person gap while preserving the wider co-frame box."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v255"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v256"
VIDEO, CLASS = "vutm_001", "person"
OLD_ID, CANONICAL_ID = 133308, 134706
OVERLAP_FRAME = 2630
WIDE_BOX, WIDE_CONF = [971.0, 449.5, 1005.0, 513.0], 0.1208
NESTED_BOX, NESTED_CONF = [975.0, 449.5, 1003.0, 487.5], 0.3191
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162065
EXPECTED_OLD_LIFETIME = (2567, 2645, 49)
EXPECTED_KEEPER_LIFETIME = (2608, 2831, 134)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fp(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def verify_reviews():
    folder = GAP / "internal_gap_visual_review_v253_round34"
    primary = read_json(folder / "review_agent01_candidates_01_10.json")
    cross = read_json(folder / "crosscheck_agent02_candidate07.json")
    p = next(x for x in primary["candidates"] if int(x.get("index", -1)) == 7)
    if (p.get("video"), p.get("class"), int(p.get("old_id", -1)), int(p.get("alternate_id", -1)), p.get("verdict")) != (
        VIDEO, CLASS, OLD_ID, CANONICAL_ID, "SAME"
    ):
        raise AssertionError("Primary review does not confirm the exact pair")
    if p.get("co_visible_frames") != [OVERLAP_FRAME]:
        raise AssertionError("Primary co-visible frame list changed")
    if (cross.get("video"), cross.get("class"), cross.get("verdict")) != (VIDEO, CLASS, "SAME"):
        raise AssertionError("Independent review does not confirm SAME")
    if int(cross.get("ids", {}).get("old_id", -1)) != OLD_ID or int(cross.get("ids", {}).get("alternate_id", -1)) != CANONICAL_ID:
        raise AssertionError("Independent pair IDs changed")
    if cross.get("labels_edited") is not False or cross.get("merge_performed") is not False:
        raise AssertionError("Review artifacts must be read-only")
    rows = cross.get("co_visible_rows", [])
    expected = [
        {"frame": OVERLAP_FRAME, "track_id": OLD_ID, "conf": WIDE_CONF, "xyxy": WIDE_BOX},
        {"frame": OVERLAP_FRAME, "track_id": CANONICAL_ID, "conf": NESTED_CONF, "xyxy": NESTED_BOX},
    ]
    if rows != expected:
        raise AssertionError("Cross-check box fingerprints changed")
    rec = cross.get("recommendation", {})
    if rec.get("safe_to_merge") is not True or int(rec.get("preferred_canonical_id", -1)) != CANONICAL_ID:
        raise AssertionError("Cross-check does not recommend the canonical ID")


def scan_source(path):
    tracks = {OLD_ID: [], CANONICAL_ID: []}
    input_boxes = frames = 0
    for frame, line in enumerate(path.open(encoding="utf-8")):
        record = json.loads(line)
        if int(record.get("canonical_frame_index", -1)) != frame:
            raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
        frames += 1
        input_boxes += len(record["detections"])
        for row in record["detections"]:
            if row.get("track_id") in tracks:
                if row.get("class") != CLASS:
                    raise AssertionError(f"Unexpected class for target ID at f{frame}")
                tracks[row["track_id"]].append((frame, row))
    return frames, input_boxes, tracks


def lifetime(points):
    return (points[0][0], points[-1][0], len(points)) if points else None


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 255:
        raise AssertionError("V255 integrity must pass")
    if integrity.get("counts", {}).get("frames") != EXPECTED_FRAMES or integrity.get("counts", {}).get("output_boxes") != EXPECTED_INPUT_BOXES:
        raise AssertionError("V255 global frame/box counts changed")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 video files, got {len(files)}")
    target_file = SOURCE / f"{VIDEO}.jsonl"
    frames, input_boxes, tracks = scan_source(target_file)
    old, keeper = tracks[OLD_ID], tracks[CANONICAL_ID]
    if frames < EXPECTED_KEEPER_LIFETIME[1] + 1 or input_boxes < 1:
        raise AssertionError({"target_video_frames": frames, "target_video_boxes": input_boxes})
    if lifetime(old) != EXPECTED_OLD_LIFETIME or lifetime(keeper) != EXPECTED_KEEPER_LIFETIME:
        raise AssertionError({"old_lifetime": lifetime(old), "keeper_lifetime": lifetime(keeper)})
    old_by_frame = {frame: row for frame, row in old}
    keeper_by_frame = {frame: row for frame, row in keeper}
    coframes = sorted(set(old_by_frame) & set(keeper_by_frame))
    if coframes != [OVERLAP_FRAME]:
        raise AssertionError(f"Unexpected co-visible frames: {coframes}")
    old_wide = old_by_frame[OVERLAP_FRAME]
    short_nested = keeper_by_frame[OVERLAP_FRAME]
    if fp(old_wide) != (CLASS, OLD_ID, tuple(WIDE_BOX), WIDE_CONF):
        raise AssertionError("Wider source row changed")
    if fp(short_nested) != (CLASS, CANONICAL_ID, tuple(NESTED_BOX), NESTED_CONF):
        raise AssertionError("Nested duplicate source row changed")
    if any(row.get("rider_vehicle_track_id") == OLD_ID or row.get("bicycle_rider_track_id") == OLD_ID
           for path in files if path.stem == VIDEO for line in path.open(encoding="utf-8")
           for row in json.loads(line).get("detections", [])):
        raise AssertionError("Unexpected relation references the old person ID")

    OUTPUT.mkdir(parents=True)
    total_frames = output_boxes = remapped = 0
    suppressed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                updated = copy.deepcopy(record)
                if path.stem == VIDEO:
                    for row in updated["detections"]:
                        if row.get("class") == CLASS and row.get("track_id") == OLD_ID:
                            row["track_id"] = CANONICAL_ID
                            remapped += 1
                    if frame == OVERLAP_FRAME:
                        dup = [row for row in updated["detections"]
                               if fp(row) == (CLASS, CANONICAL_ID, tuple(NESTED_BOX), NESTED_CONF)]
                        if len(dup) != 1:
                            raise AssertionError("Expected one nested alternate row after ID remap")
                        updated["detections"].remove(dup[0])
                        suppressed.append(dup[0])
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                output_boxes += len(updated["detections"])
    if (total_frames, output_boxes, remapped, len(suppressed)) != (
        EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 1, EXPECTED_OLD_LIFETIME[2], 1
    ):
        raise AssertionError({"frames": total_frames, "boxes": output_boxes, "remapped": remapped, "suppressed": len(suppressed)})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                record = json.loads(old_line)
                expected = copy.deepcopy(record)
                if path.stem == VIDEO:
                    for row in expected["detections"]:
                        if row.get("class") == CLASS and row.get("track_id") == OLD_ID:
                            row["track_id"] = CANONICAL_ID
                    if frame == OVERLAP_FRAME:
                        expected["detections"] = [row for row in expected["detections"] if fp(row) != (
                            CLASS, CANONICAL_ID, tuple(NESTED_BOX), NESTED_CONF
                        )]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision_path = GAP / "gap_bridge_decision_v256.json"
    decision_path.write_text(json.dumps({
        "target_version": 256, "source_version": 255,
        "video": VIDEO, "class": CLASS, "old_id": OLD_ID, "canonical_id": CANONICAL_ID,
        "remapped_observations": remapped,
        "suppressed_duplicate_rows": [{"frame": OVERLAP_FRAME, "row": suppressed[0]}],
        "review_files": [
            "review/tracker_all13/gap_redetection_review/internal_gap_visual_review_v253_round34/review_agent01_candidates_01_10.json",
            "review/tracker_all13/gap_redetection_review/internal_gap_visual_review_v253_round34/crosscheck_agent02_candidate07.json",
        ],
        "evidence": "Both IDs follow one seated person on the green scooter. The sole co-visible frame f2630 contains a shorter box fully nested in the wider full-extent box. The wider box is kept, the nested duplicate suppressed, and the shorter-lived ID remapped to the longer-lived canonical ID.",
        "integrity": "Only 49 exact ID values were remapped and one exact nested duplicate was removed; all other frame content and metadata were reconstructed unchanged.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 256, "parent_version": 255,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_INPUT_BOXES,
                   "output_boxes": output_boxes, "remapped_observations": remapped,
                   "suppressed_duplicate_rows": len(suppressed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "id_rows_remapped": remapped, "duplicate_rows_suppressed": 1},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V255 integrity passed", "two independent reviewers agree", "full lifetimes and sole co-visible frame verified",
                   "wider box extent preserved", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label identity repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
