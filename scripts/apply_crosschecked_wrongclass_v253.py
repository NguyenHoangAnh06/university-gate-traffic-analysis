"""Remove one cross-checked motorcycle-class car false positive."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v252"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v253"
VIDEO = "neu_002"
FRAME = 304
CLASS = "motorcycle"
TRACK_ID = 15481
BOX = [528.0, 592.0, 701.0, 714.0]
CONF = 0.4148
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2162069


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def verify_reviews():
    batch = GAP / "short_track_noise_review_v250_batch2"
    primary = read_json(batch / "review_outcomes_agent03_21_40.json")
    cross = read_json(batch / "crosscheck_agent01_id15481.json")
    candidate = next(x for x in primary["outcomes"] if int(x.get("index", -1)) == 40)
    expected_primary = [{
        "source_file": "review\\tracker_all13\\botsort_by_class_60_repaired_v250\\neu_002.jsonl",
        "frame": FRAME, "class": CLASS, "track_id": TRACK_ID, "conf": CONF, "xyxy": BOX,
    }]
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or candidate.get("row_fingerprints") != expected_primary:
        raise AssertionError("Primary review does not confirm the exact candidate/fingerprint")
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("verdict")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or cross.get("labels_edited") is not False:
        raise AssertionError("Independent cross-check does not confirm read-only REMOVE")
    if cross.get("rows_to_remove") != [{"frame": FRAME, "xyxy": BOX, "conf": CONF}]:
        raise AssertionError("Independent cross-check fingerprint differs")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 252:
        raise AssertionError("V252 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    input_boxes = 0
    observed = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                input_boxes += len(record["detections"])
                if path.stem == VIDEO and frame == FRAME:
                    observed = [row for row in record["detections"] if fingerprint(row) == (CLASS, TRACK_ID, tuple(BOX), CONF)]
    if input_boxes != EXPECTED_INPUT_BOXES or len(observed) != 1:
        raise AssertionError({"input_boxes": input_boxes, "matching_target_rows": len(observed)})

    OUTPUT.mkdir(parents=True)
    frames = output_boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO and frame == FRAME:
                    matches = [row for row in updated["detections"] if fingerprint(row) == (CLASS, TRACK_ID, tuple(BOX), CONF)]
                    if len(matches) != 1:
                        raise AssertionError("Expected exactly one target row")
                    updated["detections"].remove(matches[0])
                    removed.append(matches[0])
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                output_boxes += len(updated["detections"])
    if (frames, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 1, 1):
        raise AssertionError({"frames": frames, "output_boxes": output_boxes, "removed_rows": len(removed)})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                old = json.loads(old_line)
                expected = copy.deepcopy(old)
                if path.stem == VIDEO and frame == FRAME:
                    expected["detections"] = [row for row in expected["detections"] if fingerprint(row) != (CLASS, TRACK_ID, tuple(BOX), CONF)]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "false_wrongclass_decision_v253.json"
    decision.write_text(json.dumps({
        "target_version": 253, "source_version": 252,
        "video": VIDEO, "frame": FRAME, "class": CLASS, "track_id": TRACK_ID,
        "removed_rows": removed,
        "review_files": [
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v250_batch2/review_outcomes_agent03_21_40.json",
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v250_batch2/crosscheck_agent01_id15481.json",
        ],
        "evidence": "The singleton motorcycle-class box encloses the body/windows of a turquoise passenger car; real motorcycles are separate. Two reviewers independently confirmed the class error.",
        "integrity": "Only the exact cross-checked row was removed.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 253, "parent_version": 252,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": 1},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V252 integrity passed", "two independent reviews agree",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
