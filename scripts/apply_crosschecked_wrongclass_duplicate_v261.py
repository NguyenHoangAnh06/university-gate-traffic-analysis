"""Remove two independently confirmed motorcycle-class duplicates of one bicycle."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v260"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v261"
PRIMARY = GAP / "short_track_noise_review_v258_batch2" / "review_outcomes_agent01_01_20.json"
CROSSCHECK = GAP / "short_track_noise_review_v258_batch2" / "crosscheck_agent02_candidate03.json"
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162055
TARGETS = [
    {"video": "huce_003", "frame": 1006, "class": "motorcycle", "track_id": 11911, "conf": 0.4844, "xyxy": [1170.0, 804.0, 1206.0, 850.0]},
    {"video": "huce_003", "frame": 1008, "class": "motorcycle", "track_id": 11911, "conf": 0.5156, "xyxy": [1162.0, 804.0, 1198.0, 850.0]},
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def target_fp(target):
    return (target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])


def verify_reviews():
    primary = read_json(PRIMARY)
    cross = read_json(CROSSCHECK)
    if "no label files edited" not in primary.get("review_scope", "") or cross.get("labels_edited") is not False:
        raise AssertionError("Both review artifacts must be read-only")
    p = next((x for x in primary.get("candidates", []) if int(x.get("index", -1)) == 3), None)
    if p is None or (p.get("video"), p.get("class"), int(p.get("track_id", -1)), p.get("decision")) != (
        "huce_003", "motorcycle", 11911, "REMOVE"
    ):
        raise AssertionError("Primary REMOVE decision changed")
    if cross.get("video") != "huce_003" or cross.get("class") != "motorcycle" or int(cross.get("track_id", -1)) != 11911 or cross.get("decision") != "REMOVE":
        raise AssertionError("Independent REMOVE decision changed")
    p_rows = {int(row["frame"]): row for row in p.get("row_fingerprints", [])}
    c_rows = {int(row["frame"]): row for row in cross.get("proposed_rows_to_remove", [])}
    if set(p_rows) != {1006, 1008} or set(c_rows) != {1006, 1008}:
        raise AssertionError("Reviewer frame fingerprints changed")
    for target in TARGETS:
        frame = target["frame"]
        c_row = {**c_rows[frame], "class": "motorcycle", "track_id": 11911}
        if fingerprint(p_rows[frame]) != target_fp(target) or fingerprint(c_row) != target_fp(target):
            raise AssertionError(f"Reviewers disagree on exact row at f{frame}")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 260:
        raise AssertionError("V260 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V260 counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 video files, got {len(files)}")
    target_map = {(item["video"], item["frame"]): item for item in TARGETS}
    found = {key: 0 for key in target_map}
    for path in files:
        with path.open(encoding="utf-8") as source:
            for frame, line in enumerate(source):
                record = json.loads(line)
                for row in record.get("detections", []):
                    key = (path.stem, frame)
                    target = target_map.get(key)
                    if target and fingerprint(row) == target_fp(target):
                        found[key] += 1
                    if row.get("rider_vehicle_track_id") == 11911 or row.get("bicycle_rider_track_id") == 11911:
                        raise AssertionError(f"A retained relationship references removed ID11911 at {path.stem}:{frame}")
    if any(count != 1 for count in found.values()):
        raise AssertionError(found)

    OUTPUT.mkdir(parents=True)
    frames = boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                target = target_map.get((path.stem, frame))
                if target:
                    matches = [row for row in updated["detections"] if fingerprint(row) == target_fp(target)]
                    if len(matches) != 1:
                        raise AssertionError(f"Exact target row missing or duplicated at {path.stem}:{frame}")
                    removed.append({**target, "row": matches[0]})
                    updated["detections"].remove(matches[0])
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                boxes += len(updated["detections"])
    if (frames, boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_BOXES - 2, 2):
        raise AssertionError({"frames": frames, "boxes": boxes, "removed": len(removed)})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                target = target_map.get((path.stem, frame))
                if target:
                    fp = target_fp(target)
                    expected["detections"] = [row for row in expected["detections"] if fingerprint(row) != fp]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Reconstructed {reconstructed} frames")

    decision = GAP / "wrongclass_bicycle_duplicate_decision_v261.json"
    decision.write_text(json.dumps({
        "target_version": 261, "source_version": 260,
        "video": "huce_003", "wrong_class": "motorcycle", "kept_class": "bicycle",
        "wrong_class_track_id": 11911, "kept_track_id": 287,
        "removed_rows": removed,
        "retained_bicycle_rows": [
            {"frame": 1006, "track_id": 287, "conf": 0.5449, "xyxy": [1170, 805, 1206, 850]},
            {"frame": 1008, "track_id": 287, "conf": 0.304, "xyxy": [1163, 805, 1197, 850]},
        ],
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(CROSSCHECK.relative_to(PROJECT))],
        "integrity": "Only the two exact motorcycle rows were removed. All 26,667 frames reconstructed and compared.",
        "notes": "Pseudo-label cleanup; the bicycle detections were retained.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 261, "parent_version": 260,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(removed)},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V260 integrity passed", "primary and independent reviewers agree on both rows",
                   "bicycle ID287 retained", "all 26,667 frames reconstructed", "no unrelated changes"],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
