"""Remove one short motorcycle-on-pedestrian tracklet after independent review."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v251"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v252"
VIDEO = "huce_002"
CLASS = "motorcycle"
TRACK_ID = 19087
TARGETS = {
    1030: ([819.0, 856.0, 839.0, 916.0], 0.4534),
    1031: ([819.5, 857.0, 838.5, 917.0], 0.3469),
    1032: ([820.0, 858.5, 839.0, 911.5], 0.2783),
}
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2162072


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def row_fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def verify_reviews():
    review_dir = GAP / "motorcycle_on_person_review_v250_batch1"
    primary = read_json(review_dir / "review_outcomes_agent03_21_40.json")
    cross = read_json(review_dir / "crosscheck_agent01_id19087.json")
    candidate = next(x for x in primary["outcomes"] if int(x.get("index", -1)) == 33)
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ):
        raise AssertionError("Primary visual review does not confirm the exact motorcycle track")
    if candidate.get("row_fingerprints") != [
        {"source_file": "review\\tracker_all13\\botsort_by_class_60_repaired_v250\\huce_002.jsonl",
         "frame": frame, "class": CLASS, "track_id": TRACK_ID, "conf": conf, "xyxy": box}
        for frame, (box, conf) in TARGETS.items()
    ]:
        raise AssertionError("Primary review fingerprints differ from target rows")
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("verdict")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or cross.get("labels_edited") is not False:
        raise AssertionError("Independent cross-check does not confirm a read-only REMOVE")
    cross_rows = cross.get("rows_to_remove", [])
    expected_rows = [
        {"frame": frame, "xyxy": box, "conf": conf}
        for frame, (box, conf) in TARGETS.items()
    ]
    if cross_rows != expected_rows:
        raise AssertionError("Independent cross-check fingerprints differ from target rows")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 251:
        raise AssertionError("V251 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 video files, got {len(files)}")

    observed = {}
    input_boxes = 0
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                input_boxes += len(record["detections"])
                if path.stem == VIDEO and frame in TARGETS:
                    observed[frame] = [
                        row for row in record["detections"]
                        if row_fingerprint(row) == (CLASS, TRACK_ID, tuple(TARGETS[frame][0]), TARGETS[frame][1])
                    ]
                if path.stem == VIDEO:
                    for row in record["detections"]:
                        if row.get("rider_vehicle_track_id") == TRACK_ID or row.get("bicycle_rider_track_id") == TRACK_ID:
                            raise AssertionError(f"Unexpected relation reference to track {TRACK_ID} at f{frame}")
    if input_boxes != EXPECTED_INPUT_BOXES:
        raise AssertionError(f"V251 box count changed: {input_boxes}")
    if set(observed) != set(TARGETS) or any(len(observed[f]) != 1 for f in TARGETS):
        raise AssertionError(f"Exact target rows differ in V251: {observed}")

    OUTPUT.mkdir(parents=True)
    frames = output_boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame: {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO and frame in TARGETS:
                    box, conf = TARGETS[frame]
                    match = [row for row in updated["detections"] if row_fingerprint(row) == (CLASS, TRACK_ID, tuple(box), conf)]
                    if len(match) != 1:
                        raise AssertionError(f"Expected one exact target at f{frame}")
                    updated["detections"].remove(match[0])
                    removed.append({"frame": frame, "row": match[0]})
                output.write(
                    json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n"
                    if updated != record else line
                )
                frames += 1
                output_boxes += len(updated["detections"])

    if (frames, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 3, 3):
        raise AssertionError({"frames": frames, "output_boxes": output_boxes, "removed_rows": len(removed)})

    reconstructed = 0
    targets = {
        (VIDEO, frame, CLASS, TRACK_ID, tuple(box), conf)
        for frame, (box, conf) in TARGETS.items()
    }
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (before_line, after_line) in enumerate(zip(before, after)):
                old = json.loads(before_line)
                expected = copy.deepcopy(old)
                expected["detections"] = [row for row in expected["detections"] if not (
                    (path.stem, frame, row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))
                    in targets
                )]
                if expected != json.loads(after_line):
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision_path = GAP / "false_motorcycle_short_track_decision_v252.json"
    decision_path.write_text(json.dumps({
        "target_version": 252,
        "source_version": 251,
        "video": VIDEO,
        "class": CLASS,
        "track_id": TRACK_ID,
        "removed_rows": removed,
        "review_files": [
            "review/tracker_all13/gap_redetection_review/motorcycle_on_person_review_v250_batch1/review_outcomes_agent03_21_40.json",
            "review/tracker_all13/gap_redetection_review/motorcycle_on_person_review_v250_batch1/crosscheck_agent01_id19087.json",
        ],
        "evidence": "All three boxes follow the shoulder/upper arm of one white-shirted person. At f1032 the motorcycle box is nested inside person ID47832; a separate scooter is to the right. Two reviewers independently agreed.",
        "integrity": "Only the three exact reviewed rows were removed; all other labels and metadata were preserved.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 252, "parent_version": 251,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(targets)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V251 integrity passed", "primary and independent reviewers agree",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
