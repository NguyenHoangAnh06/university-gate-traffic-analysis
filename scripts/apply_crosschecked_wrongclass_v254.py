"""Remove one independently cross-checked motorcycle-on-pedestrian row."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v253"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v254"
VIDEO, FRAME, CLASS, TRACK_ID = "neu_002", 878, "motorcycle", 35659
BOX, CONF = [297.5, 388.2, 319.5, 437.8], 0.585
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162068


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def verify_reviews():
    batch = GAP / "short_track_noise_review_v253_batch2"
    primary = read_json(batch / "review_outcomes_agent03_01_20.json")
    cross = read_json(batch / "crosscheck_agent02_id35659.json")
    candidate = next(x for x in primary["candidates"] if int(x.get("index", -1)) == 8)
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ):
        raise AssertionError("Primary review does not confirm the exact false-positive track")
    expected = {"conf": CONF, "xyxy": BOX, "track_id": TRACK_ID, "class": CLASS, "frame": FRAME}
    if candidate.get("row_fingerprints_to_remove") != expected:
        raise AssertionError("Primary fingerprint changed")
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("verdict")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or cross.get("labels_edited") is not False:
        raise AssertionError("Independent reviewer does not confirm a read-only REMOVE")
    rows = cross.get("row_fingerprints_to_remove", [])
    if rows != [{"frame": FRAME, "class": CLASS, "track_id": TRACK_ID, "conf": CONF, "xyxy": BOX}]:
        raise AssertionError("Independent fingerprint changed")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    source_integrity = read_json(SOURCE / "integrity_audit.json")
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 253:
        raise AssertionError("V253 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    input_boxes = 0
    matches = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                input_boxes += len(record["detections"])
                if path.stem == VIDEO and frame == FRAME:
                    matches = [row for row in record["detections"] if fingerprint(row) == (CLASS, TRACK_ID, tuple(BOX), CONF)]
    if input_boxes != EXPECTED_INPUT_BOXES or len(matches) != 1:
        raise AssertionError({"input_boxes": input_boxes, "exact_target_count": len(matches)})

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
                    target = [row for row in updated["detections"] if fingerprint(row) == (CLASS, TRACK_ID, tuple(BOX), CONF)]
                    if len(target) != 1:
                        raise AssertionError("Expected one exact target row")
                    updated["detections"].remove(target[0])
                    removed.append(target[0])
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                output_boxes += len(updated["detections"])
    if (frames, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 1, 1):
        raise AssertionError({"frames": frames, "output_boxes": output_boxes, "removed": len(removed)})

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

    decision_path = GAP / "false_motorcycle_short_track_decision_v254.json"
    decision_path.write_text(json.dumps({
        "target_version": 254, "source_version": 253,
        "video": VIDEO, "frame": FRAME, "class": CLASS, "track_id": TRACK_ID,
        "removed_rows": removed,
        "review_files": [
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v253_batch2/review_outcomes_agent03_01_20.json",
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v253_batch2/crosscheck_agent02_id35659.json",
        ],
        "evidence": "The singleton motorcycle-class box contains an upright walking pedestrian, while nearby motorcycles remain outside the box in f876-f880. Two independent reviewers confirmed the wrong-class hit.",
        "integrity": "Only the exact reviewed row was removed; all other labels and metadata are unchanged.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 254, "parent_version": 253,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": 1},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V253 integrity passed", "two independent reviewers agree",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
