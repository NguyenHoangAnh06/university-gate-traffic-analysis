"""Merge one independently cross-checked VUTM002 pedestrian ID fragment."""

import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v264"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v265"
PRIMARY = GAP / "internal_gap_visual_review_v263_round36" / "review_outcomes_agent02_candidates_01_10.json"
INDEPENDENT = GAP / "internal_gap_visual_review_v263_round36" / "crosscheck_agent03_candidate10.json"
VIDEO, LABEL, OLD_ID, FRAGMENT_ID = "vutm_002", "person", 27126, 29928
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162045
EXPECTED_OLD_RANGES = [[753, 754], [757, 835], [890, 897]]
EXPECTED_FRAGMENT_RANGES = [[839, 882], [898, 961], [963, 963], [966, 970], [973, 973], [977, 1076]]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compress_ranges(frames):
    if not frames:
        return []
    result, start, last = [], frames[0], frames[0]
    for frame in frames[1:]:
        if frame != last + 1:
            result.append([start, last])
            start = frame
        last = frame
    result.append([start, last])
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    primary = read_json(PRIMARY)
    independent = read_json(INDEPENDENT)
    candidate = next((c for c in primary.get("candidates", []) if int(c.get("index", -1)) == 10), None)
    for review, who in ((candidate, "primary"), (independent, "independent")):
        if review is None or (
            review.get("video"), review.get("class"),
            int(review.get("old_id", review.get("primary_target_ids", {}).get("old_id", -1))),
            int(review.get("alternate_id", review.get("primary_target_ids", {}).get("alternate_id", -1))),
            review.get("verdict")
        ) != (VIDEO, LABEL, OLD_ID, FRAGMENT_ID, "SAME"):
            raise AssertionError(f"{who} review does not confirm the exact SAME pair")
        if who == "independent" and review.get("labels_edited") is not False:
            raise AssertionError(f"{who} review must be read-only")
    if primary.get("labels_edited") is not False:
        raise AssertionError("Primary review must be read-only")

    source_integrity = read_json(SOURCE / "integrity_audit.json")
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 264:
        raise AssertionError("V264 source integrity must pass")
    counts = source_integrity.get("counts", {})
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V264 counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    target_rows = {OLD_ID: [], FRAGMENT_ID: []}
    references = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record.get("detections", []):
                    if path.stem == VIDEO and row.get("track_id") in target_rows:
                        if row.get("class") != LABEL:
                            raise AssertionError(f"Unexpected class for target ID at f{frame}")
                        target_rows[row["track_id"]].append(frame)
                    if row.get("rider_vehicle_track_id") in target_rows or row.get("bicycle_rider_track_id") in target_rows:
                        references.append((path.stem, frame))
    old_frames, fragment_frames = target_rows[OLD_ID], target_rows[FRAGMENT_ID]
    if (compress_ranges(old_frames), compress_ranges(fragment_frames)) != (EXPECTED_OLD_RANGES, EXPECTED_FRAGMENT_RANGES):
        raise AssertionError({"old_ranges": compress_ranges(old_frames), "fragment_ranges": compress_ranges(fragment_frames)})
    if set(old_frames) & set(fragment_frames):
        raise AssertionError("The target IDs coexist; refusing merge")
    if references:
        raise AssertionError(f"Unexpected relational references to target IDs: {references[:5]}")

    OUTPUT.mkdir(parents=True)
    total_frames = total_boxes = remapped = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO:
                    for row in updated.get("detections", []):
                        if row.get("class") == LABEL and row.get("track_id") == FRAGMENT_ID:
                            row["track_id"] = OLD_ID
                            remapped += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                total_boxes += len(updated.get("detections", []))
    if (total_frames, total_boxes, remapped) != (EXPECTED_FRAMES, EXPECTED_BOXES, len(fragment_frames)):
        raise AssertionError({"frames": total_frames, "boxes": total_boxes, "remapped": remapped})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                if path.stem == VIDEO:
                    for row in expected.get("detections", []):
                        if row.get("class") == LABEL and row.get("track_id") == FRAGMENT_ID:
                            row["track_id"] = OLD_ID
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "gap_bridge_decision_v265.json"
    decision.write_text(json.dumps({
        "target_version": 265, "source_version": 264, "video": VIDEO, "class": LABEL,
        "canonical_id": OLD_ID, "fragment_id": FRAGMENT_ID,
        "canonical_lifetime_ranges": EXPECTED_OLD_RANGES, "fragment_lifetime_ranges": EXPECTED_FRAGMENT_RANGES,
        "remapped_observations": remapped, "suppressed_rows": 0,
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(INDEPENDENT.relative_to(PROJECT))],
        "evidence": "Two independent visual reviewers followed the same dark-top, white-trouser pedestrian along the sidewalk. The alternate ID covers the middle of the trajectory, the old ID reacquires f890-f897, then the alternate resumes at f898. No co-visible target IDs; boxes preserved.",
        "integrity": "All 26,667 frames reconstructed exactly; no unrelated changes.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 265, "parent_version": 264,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": total_boxes, "fragment_observations_remapped": remapped, "suppressed_rows": 0},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "id_rows_remapped": remapped},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V264 integrity passed", "two independent SAME reviews verified",
                   "full lifetimes, no co-visible frames, and no relational references checked",
                   "all 26,667 frames reconstructed exactly"],
        "notes": "Conservative pseudo-label identity repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
