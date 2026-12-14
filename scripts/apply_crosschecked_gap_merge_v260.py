"""Merge one independently confirmed VUTM001 person-ID fragment without suppressing boxes."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v259"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v260"
VIDEO, LABEL = "vutm_001", "person"
OLD_ID, CANONICAL_ID = 121194, 119016
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162055
EXPECTED_OLD_FRAMES = [2328, 2342, 2343]
EXPECTED_CANONICAL_LIFETIME = (2297, 2401, 93)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_reviews():
    folder = GAP / "internal_gap_visual_review_v257_round35"
    primary = read_json(folder / "review_outcomes_agent03_all20.json")
    cross = read_json(folder / "crosscheck_agent02_candidates07_10.json")
    p = next((x for x in primary.get("candidates", []) if int(x.get("index", -1)) == 7), None)
    c = next((x for x in cross.get("candidates", []) if int(x.get("index", -1)) == 7), None)
    if p is None or c is None:
        raise AssertionError("Both R35 #7 review records are required")
    if (p.get("video"), p.get("class"), int(p.get("old_id", -1)), int(p.get("alternate_id", -1)), p.get("verdict")) != (
        VIDEO, LABEL, OLD_ID, CANONICAL_ID, "SAME"
    ):
        raise AssertionError("Primary SAME verdict or target IDs changed")
    if (c.get("video"), c.get("class"), int(c.get("old_id", -1)), int(c.get("alternate_id", -1)), c.get("verdict")) != (
        VIDEO, LABEL, OLD_ID, CANONICAL_ID, "SAME"
    ):
        raise AssertionError("Independent SAME verdict or target IDs changed")
    if primary.get("labels_edited") is not False or cross.get("labels_edited") is not False:
        raise AssertionError("Review artifacts must be read-only")
    if p.get("co_visible_rows") or c.get("full_lifetime_checked", {}).get("co_visible_frames"):
        raise AssertionError("Expected no co-visible rows for this identity merge")
    if c.get("proposed_row_suppression") != []:
        raise AssertionError("No row suppression should be proposed for candidate #7")
    frames = c.get("full_lifetime_checked", {}).get("old_id_frames")
    if frames != EXPECTED_OLD_FRAMES:
        raise AssertionError(f"Unexpected old-ID frames: {frames}")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 259:
        raise AssertionError("V259 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V259 frame or box count")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    tracks = {OLD_ID: [], CANONICAL_ID: []}
    reference_rows = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record.get("detections", []):
                    if path.stem == VIDEO and row.get("track_id") in tracks:
                        if row.get("class") != LABEL:
                            raise AssertionError(f"Unexpected target class in {path.stem}:{frame}")
                        tracks[row["track_id"]].append((frame, row))
                    if row.get("rider_vehicle_track_id") == OLD_ID or row.get("bicycle_rider_track_id") == OLD_ID:
                        reference_rows.append((path.stem, frame, row))
    if reference_rows:
        raise AssertionError(f"Unexpected relation references to old ID: {[(v, f) for v, f, _ in reference_rows]}")
    old_frames = [frame for frame, _ in tracks[OLD_ID]]
    new_points = tracks[CANONICAL_ID]
    new_lifetime = (new_points[0][0], new_points[-1][0], len(new_points)) if new_points else None
    if old_frames != EXPECTED_OLD_FRAMES or new_lifetime != EXPECTED_CANONICAL_LIFETIME:
        raise AssertionError({"old_frames": old_frames, "canonical_lifetime": new_lifetime})
    if set(old_frames) & {frame for frame, _ in new_points}:
        raise AssertionError("Unexpected co-visible target IDs")

    OUTPUT.mkdir(parents=True)
    total_frames = output_boxes = remapped = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO:
                    for row in updated["detections"]:
                        if row.get("class") == LABEL and row.get("track_id") == OLD_ID:
                            row["track_id"] = CANONICAL_ID
                            remapped += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                output_boxes += len(updated["detections"])
    if (total_frames, output_boxes, remapped) != (EXPECTED_FRAMES, EXPECTED_BOXES, len(EXPECTED_OLD_FRAMES)):
        raise AssertionError({"frames": total_frames, "boxes": output_boxes, "remapped": remapped})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                if path.stem == VIDEO:
                    for row in expected["detections"]:
                        if row.get("class") == LABEL and row.get("track_id") == OLD_ID:
                            row["track_id"] = CANONICAL_ID
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "gap_bridge_decision_v260.json"
    decision.write_text(json.dumps({
        "target_version": 260, "source_version": 259,
        "video": VIDEO, "class": LABEL, "old_id": OLD_ID, "canonical_id": CANONICAL_ID,
        "remapped_observations": remapped, "suppressed_rows": [],
        "review_files": [
            "review/tracker_all13/gap_redetection_review/internal_gap_visual_review_v257_round35/review_outcomes_agent03_all20.json",
            "review/tracker_all13/gap_redetection_review/internal_gap_visual_review_v257_round35/crosscheck_agent02_candidates07_10.json",
        ],
        "evidence": "Both reviewers followed the same seated/leaning person beside parked motorcycles across f2326-f2344. The old ID occurs only at f2328 and f2342-f2343, has no co-visible frames with ID119016, and the full-lifetime cross-check found no distinct second person at that location.",
        "integrity": "Only three exact track_id values were remapped; all 26,667 frames reconstructed unchanged otherwise.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 260, "parent_version": 259,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": output_boxes, "remapped_observations": remapped, "suppressed_rows": 0},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "id_rows_remapped": remapped},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V259 integrity passed", "two independent reviews agree on SAME",
                   "full target lifetimes and no co-visible frames verified", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label identity repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
