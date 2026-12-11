"""Remove two independently cross-checked fixed-background person detections."""

import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v266"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v267"
REVIEW = GAP / "short_track_noise_review_v266_batch5"
PRIMARY = REVIEW / "review_outcomes_agent01_01_20.json"
INDEPENDENT = REVIEW / "crosscheck_batch5_candidate15_agent02.json"
VIDEO, LABEL, TRACK_ID = "huce_002", "person", 77478
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162042
ROWS = [
    {"frame": 1693, "class": "person", "track_id": 77478, "conf": 0.3999, "xyxy": [255.4, 652.0, 273.5, 666.0]},
    {"frame": 1709, "class": "person", "track_id": 77478, "conf": 0.4668, "xyxy": [251.9, 648.0, 273.0, 662.0]},
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(row, video=None, frame=None):
    return (video if video is not None else row.get("video"),
            frame if frame is not None else int(row["frame"]), row.get("class"),
            int(row.get("track_id", -1)), float(row["conf"]), tuple(row["xyxy"]))


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    primary, independent = read_json(PRIMARY), read_json(INDEPENDENT)
    candidate = next((c for c in primary.get("candidates", []) if int(c.get("index", -1)) == 15), None)
    if candidate is None or (candidate.get("video"), candidate.get("class"), candidate.get("track_id"), candidate.get("decision")) != (VIDEO, LABEL, TRACK_ID, "REMOVE"):
        raise AssertionError("Primary reviewer did not propose the exact fixed-background track removal")
    if independent.get("labels_edited") is not False or (independent.get("candidate_index"), independent.get("video"), independent.get("class"), independent.get("track_id"), independent.get("verdict")) != (15, VIDEO, LABEL, TRACK_ID, "REMOVE_FIXED_BACKGROUND_FALSE_POSITIVE"):
        raise AssertionError("Independent reviewer did not confirm the exact removal")
    expected = {key(row, video=VIDEO) for row in ROWS}
    if {key(row) for row in candidate.get("row_fingerprints", [])} != expected:
        raise AssertionError("Primary exact row fingerprints changed")
    if {key(row, video=VIDEO) for row in independent.get("exact_rows_to_remove", [])} != expected:
        raise AssertionError("Independent exact row fingerprints changed")

    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 266:
        raise AssertionError("V266 source integrity must pass")
    if integrity.get("counts", {}).get("frames") != EXPECTED_FRAMES or integrity.get("counts", {}).get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected source counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError("Expected all 13 source videos")
    found = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                for row in json.loads(line).get("detections", []):
                    if path.stem == VIDEO and row.get("track_id") == TRACK_ID:
                        found.append(key({**row, "frame": frame}, video=VIDEO))
    if set(found) != expected or len(found) != 2:
        raise AssertionError(f"Source track fingerprints differ from review: {found}")

    OUTPUT.mkdir(parents=True)
    total_frames = total_boxes = removed = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO:
                    for reviewed in ROWS:
                        if reviewed["frame"] == frame:
                            matches = [row for row in updated.get("detections", []) if key(row, video=VIDEO, frame=frame) == key(reviewed, video=VIDEO)]
                            if len(matches) != 1:
                                raise AssertionError(f"Expected exact row at f{frame}")
                            updated["detections"].remove(matches[0])
                            removed += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                total_boxes += len(updated.get("detections", []))
    if (total_frames, total_boxes, removed) != (EXPECTED_FRAMES, EXPECTED_BOXES - 2, 2):
        raise AssertionError({"frames": total_frames, "boxes": total_boxes, "removed": removed})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected_record = copy.deepcopy(json.loads(old_line))
                if path.stem == VIDEO and frame in {r["frame"] for r in ROWS}:
                    target = next(r for r in ROWS if r["frame"] == frame)
                    expected_record["detections"] = [r for r in expected_record.get("detections", []) if key(r, video=VIDEO, frame=frame) != key(target, video=VIDEO)]
                if expected_record != json.loads(new_line):
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "crosschecked_sparse_noise_decision_v267.json"
    decision.write_text(json.dumps({
        "target_version": 267, "source_version": 266, "video": VIDEO, "class": LABEL,
        "track_id": TRACK_ID, "removed_rows": ROWS,
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(INDEPENDENT.relative_to(PROJECT))],
        "evidence": "Two independent visual reviews found both person boxes anchored to the same stationary stair/railing detail and no person silhouette in the patch; nearby actual pedestrians have separate moving boxes.",
        "integrity": "Only these two exact rows were removed; all 26,667 frames reconstructed exactly.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 267, "parent_version": 266,
        "counts": {"videos": 13, "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": total_boxes, "exact_rows_removed": removed},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "rows_removed": removed},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V266 integrity passed", "two reviewers agree on exact fixed-background false positives",
                   "only the two fingerprinted rows removed", "all frames reconstructed exactly"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
