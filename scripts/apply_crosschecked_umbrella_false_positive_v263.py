"""Remove one independently confirmed motorcycle-class pedestrian false positive."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v262"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v263"
PRIMARY = GAP / "short_track_noise_review_v261_batch3" / "review_outcomes_agent01_01_20.json"
CROSSCHECK = GAP / "short_track_noise_review_v261_batch3" / "crosscheck_agent02_candidate06.json"
TARGET = {"video": "hust_003", "frame": 525, "class": "motorcycle", "track_id": 7513,
          "conf": 0.5659, "xyxy": [128.8, 555.0, 169.2, 653.0]}
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162046


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def target_fp():
    return (TARGET["class"], TARGET["track_id"], tuple(TARGET["xyxy"]), TARGET["conf"])


def verify_reviews():
    primary = read_json(PRIMARY)
    cross = read_json(CROSSCHECK)
    p = next((item for item in primary.get("candidates", []) if int(item.get("index", -1)) == 6), None)
    if p is None or (p.get("video"), p.get("class"), int(p.get("track_id", -1)), p.get("decision")) != (
        TARGET["video"], TARGET["class"], TARGET["track_id"], "REMOVE"
    ):
        raise AssertionError("Primary REMOVE decision changed")
    if "no label files edited" not in primary.get("review_scope", "") or cross.get("labels_edited") is not False:
        raise AssertionError("Both reviews must be read-only")
    cross_rows = cross.get("proposed_rows_to_remove", [])
    if len(cross_rows) != 1:
        raise AssertionError("Independent review must confirm exactly one row")
    cross_row = cross_rows[0]
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("decision")) != (
        TARGET["video"], TARGET["class"], TARGET["track_id"], "REMOVE"
    ):
        raise AssertionError("Independent REMOVE decision changed")
    p_rows = p.get("row_fingerprints", [])
    if len(p_rows) != 1 or int(p_rows[0].get("frame", -1)) != TARGET["frame"]:
        raise AssertionError("Primary exact fingerprint changed")
    c_row = {**cross_row, "class": TARGET["class"], "track_id": TARGET["track_id"]}
    if fingerprint(p_rows[0]) != target_fp() or fingerprint(c_row) != target_fp():
        raise AssertionError("Primary and independent fingerprints disagree")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 262:
        raise AssertionError("V262 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V262 counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    refs = []
    for path in files:
        for frame, line in enumerate(path.open(encoding="utf-8")):
            record = json.loads(line)
            for row in record.get("detections", []):
                if row.get("rider_vehicle_track_id") == TARGET["track_id"] or row.get("bicycle_rider_track_id") == TARGET["track_id"]:
                    refs.append((path.stem, frame))
    if refs:
        raise AssertionError(f"Unexpected retained relation references to ID7513: {refs[:5]}")

    OUTPUT.mkdir(parents=True)
    frames = boxes = removed = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == TARGET["video"] and frame == TARGET["frame"]:
                    matches = [row for row in updated["detections"] if fingerprint(row) == target_fp()]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected exact target once, found {len(matches)}")
                    updated["detections"].remove(matches[0])
                    removed += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                boxes += len(updated["detections"])
    if (frames, boxes, removed) != (EXPECTED_FRAMES, EXPECTED_BOXES - 1, 1):
        raise AssertionError({"frames": frames, "boxes": boxes, "removed": removed})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                if path.stem == TARGET["video"] and frame == TARGET["frame"]:
                    expected["detections"] = [row for row in expected["detections"] if fingerprint(row) != target_fp()]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "umbrella_wrongclass_decision_v263.json"
    decision.write_text(json.dumps({
        "target_version": 263, "source_version": 262, "removed_row": TARGET,
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(CROSSCHECK.relative_to(PROJECT))],
        "evidence": "Two independent reviewers confirmed the motorcycle-class box contains a pedestrian under a white/blue umbrella or cloth; adjacent person detections cover the same figure and actual parked motorcycles are separate.",
        "integrity": "Only this exact row was removed; all 26,667 frames reconstructed and compared.",
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 263, "parent_version": 262,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": boxes, "removed_rows": removed},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": removed},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V262 integrity passed", "primary and independent reviewers agree",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
