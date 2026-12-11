"""Remove two cross-checked pedestrian-to-motorcycle class-error tracklets."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v238"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v239"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "motorcycle_on_person_review_v237_batch1"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_157
REMOVE = {
    ("vutm_001", 1580): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.4321, "xyxy": [934.5, 547.5, 964.5, 610.5], "track_id": 45439},
    ("vutm_001", 1581): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.5737, "xyxy": [935.0, 539.0, 964.0, 603.0], "track_id": 45439},
    ("neu_001", 1687): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.385, "xyxy": [1510.0, 863.5, 1548.0, 960.5], "track_id": 75511},
    ("neu_001", 1688): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.2018, "xyxy": [1510.0, 865.0, 1546.0, 961.0], "track_id": 75511},
    ("neu_001", 1689): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.2451, "xyxy": [1508.0, 864.0, 1548.0, 960.0], "track_id": 75511},
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 238:
        raise AssertionError("V238 integrity must pass before applying reviewed rows")
    proposed = json.loads((BATCH / "review_outcomes_agent03.json").read_text(encoding="utf-8-sig"))
    cross = json.loads((BATCH / "crosscheck_agent01_removals.json").read_text(encoding="utf-8-sig"))
    if proposed.get("labels_edited") or cross.get("labels_edited"):
        raise AssertionError("Review artifacts must remain read-only")
    for index in (12, 19):
        a = next(x for x in proposed["cases"] if int(x["index"]) == index)
        b = next(x for x in cross["outcomes"] if int(x["index"]) == index)
        if a.get("decision") != "REMOVE" or b.get("decision") != "REMOVE":
            raise AssertionError(f"Candidate {index} lacks independent REMOVE agreement")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 video files, got {len(files)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed = []
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                rows = record["detections"]
                input_boxes += len(rows)
                key = (video, frame)
                if key in REMOVE:
                    expected = REMOVE[key]
                    hits = [row for row in rows if row == expected]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact row at {video}:{frame}, got {len(hits)}")
                    record["detections"] = [row for row in rows if row is not hits[0]]
                    rows = record["detections"]
                    removed.append({"video": video, "frame": frame, **expected})
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 5):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    checked = changed = 0
    for before_path in files:
        with before_path.open("rb") as before, (OUTPUT / before_path.name).open("rb") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                if a != b:
                    changed += 1
                    expected = REMOVE.get((before_path.stem, frame))
                    if expected is None:
                        raise AssertionError(f"Unexpected change at {before_path.stem}:{frame}")
                    original = json.loads(a)["detections"]
                    original.remove(expected)
                    if original != json.loads(b)["detections"]:
                        raise AssertionError(f"Unexpected edit at {before_path.stem}:{frame}")
                checked += 1
    if (checked, changed) != (EXPECTED_FRAMES, len(REMOVE)):
        raise AssertionError({"checked_frames": checked, "changed_frames": changed})
    decision = {
        "target_version": 239, "source_version": 238, "reviewed_version": 237,
        "reviewed_candidates": 40, "outcomes": {"keep": 10, "hold": 8, "remove": 2},
        "removed_rows": removed,
        "review_files": [str((BATCH / name).relative_to(PROJECT)) for name in (
            "review_outcomes_agent03.json", "crosscheck_agent01_removals.json")],
        "integrity": "Five exact motorcycle rows on two pedestrians were removed. All plausible motorcycle/rider overlaps and all other rows were preserved.",
    }
    decision_path = GAP / "false_motorcycle_on_pedestrian_decision_v239.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 239, "parent_version": 238,
        "repair": "remove_two_independently_cross_checked_pedestrian_motorcycle_class_errors",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                    "output_boxes": output_boxes, "removed_rows": len(removed)},
        "removed_rows": removed,
        "independent_reconstruction": {"status": "passed", "frames_checked": checked, "changed_frames_checked": changed},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V238 integrity passed", "both REMOVE proposals independently confirmed",
                   "exactly five rows removed, no neighboring rider/motorcycle rows touched",
                   "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
