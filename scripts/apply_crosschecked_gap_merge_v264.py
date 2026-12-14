"""Merge one independently confirmed HUST003 pedestrian ID fragment."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v263"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v264"
PRIMARY = GAP / "internal_gap_visual_review_v263_round36" / "review_outcomes_agent03_candidates_11_20.json"
INDEPENDENT = GAP / "internal_gap_visual_review_v263_round36" / "crosscheck_agent02_candidate12.json"
VIDEO, LABEL = "hust_003", "person"
OLD_ID, FRAGMENT_ID = 7224, 10188
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162045
EXPECTED_OLD_COUNT, EXPECTED_FRAGMENT_COUNT = 38, 22
EXPECTED_OLD_RANGES = [[206, 218], [228, 249], [283, 284], [300, 300]]
EXPECTED_FRAGMENT_RANGES = [[287, 299], [301, 309]]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def ranges(frames):
    if not frames:
        return []
    result = []
    start = last = frames[0]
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
    item = next((c for c in primary.get("candidates", []) if int(c.get("index", -1)) == 12), None)
    for review, who in ((item, "primary"), (independent, "independent")):
        if review is None or (
            review.get("video"), review.get("class"), int(review.get("old_id", -1)),
            int(review.get("alternate_id", -1)), review.get("verdict")
        ) != (VIDEO, LABEL, OLD_ID, FRAGMENT_ID, "SAME"):
            raise AssertionError(f"{who} reviewer did not confirm the exact SAME pair")
        if who == "independent" and review.get("labels_edited") is not False:
            raise AssertionError(f"{who} review must be read-only")
    if primary.get("labels_edited") is not False:
        raise AssertionError("Primary review must be read-only")
    for review, who in ((item, "primary"), (independent, "independent")):
        life = review.get("full_lifetime", {})
        if (life.get("old_count"), life.get("alternate_count"), life.get("old_ranges"),
                life.get("alternate_ranges"), life.get("co_visible_count")) != (
                EXPECTED_OLD_COUNT, EXPECTED_FRAGMENT_COUNT, EXPECTED_OLD_RANGES,
                EXPECTED_FRAGMENT_RANGES, 0):
            raise AssertionError(f"{who} full-lifetime evidence changed")

    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 263:
        raise AssertionError("V263 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V263 counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    old_rows, fragment_rows, references = [], [], []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record.get("detections", []):
                    if path.stem == VIDEO and row.get("track_id") in (OLD_ID, FRAGMENT_ID):
                        if row.get("class") != LABEL:
                            raise AssertionError(f"Unexpected class for target ID at f{frame}")
                        (old_rows if row.get("track_id") == OLD_ID else fragment_rows).append(frame)
                    if row.get("rider_vehicle_track_id") == FRAGMENT_ID or row.get("bicycle_rider_track_id") == FRAGMENT_ID:
                        references.append((path.stem, frame))
    if len(old_rows) != EXPECTED_OLD_COUNT or len(fragment_rows) != EXPECTED_FRAGMENT_COUNT:
        raise AssertionError({"old_rows": len(old_rows), "fragment_rows": len(fragment_rows)})
    if ranges(old_rows) != EXPECTED_OLD_RANGES or ranges(fragment_rows) != EXPECTED_FRAGMENT_RANGES:
        raise AssertionError("Target ID frame ranges changed")
    if set(old_rows) & set(fragment_rows):
        raise AssertionError("The two IDs coexist; refusing merge")
    if references:
        raise AssertionError(f"Unexpected references to fragment ID: {references[:5]}")

    OUTPUT.mkdir(parents=True)
    total_frames = output_boxes = remapped = 0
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
                output_boxes += len(updated.get("detections", []))
    if (total_frames, output_boxes, remapped) != (EXPECTED_FRAMES, EXPECTED_BOXES, EXPECTED_FRAGMENT_COUNT):
        raise AssertionError({"frames": total_frames, "boxes": output_boxes, "remapped": remapped})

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

    decision = GAP / "gap_bridge_decision_v264.json"
    decision.write_text(json.dumps({
        "target_version": 264, "source_version": 263,
        "video": VIDEO, "class": LABEL, "canonical_id": OLD_ID, "fragment_id": FRAGMENT_ID,
        "remapped_observations": remapped, "suppressed_rows": 0,
        "lifetime_ranges": {str(OLD_ID): EXPECTED_OLD_RANGES, str(FRAGMENT_ID): EXPECTED_FRAGMENT_RANGES},
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(INDEPENDENT.relative_to(PROJECT))],
        "evidence": "Two independent visual reviews confirmed one red-clothed pedestrian moving continuously leftward through the gap and brief old-ID reacquisition. The IDs have no co-visible frames. Only the 22 fragment ID values were remapped; boxes and detections were preserved.",
        "integrity": "All 26,667 frames reconstructed; exact comparison confirms no unrelated changes.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 264, "parent_version": 263,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": output_boxes, "fragment_id_observations_remapped": remapped,
                   "suppressed_rows": 0},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "id_rows_remapped": remapped},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V263 integrity passed", "two independent reviewers agree on SAME identity",
                   "full target lifetimes and zero co-visible frames verified", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label identity repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
