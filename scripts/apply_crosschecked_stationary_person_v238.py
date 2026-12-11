"""Remove one independently cross-checked stationary-background person box."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v237"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v238"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v237_batch1"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_158
REMOVE = ("vutm_001", 579)
EXPECTED_ROW = {
    "class": "person", "raw_label": "person", "conf": 0.4207,
    "xyxy": [899.0, 291.5, 923.0, 388.5], "track_id": 30486,
    "role_review": "pedestrian_or_rider",
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed" or audit.get("version") != 237:
        raise AssertionError("V237 source integrity must pass")
    proposals = json.loads((BATCH / "review_outcomes_agent02.json").read_text(encoding="utf-8-sig"))
    cross = json.loads((BATCH / "crosscheck_agent01_v237_removals.json").read_text(encoding="utf-8-sig"))
    p25 = next(x for x in proposals["outcomes"] if int(x["index"]) == 25)
    c25 = next(x for x in cross["outcomes"] if int(x["index"]) == 25)
    c34 = next(x for x in cross["outcomes"] if int(x["index"]) == 34)
    if p25.get("decision") != "REMOVE" or c25.get("decision") != "REMOVE":
        raise AssertionError("The sole removal must be independently confirmed")
    if c34.get("decision") != "HOLD" or c34.get("remove_rows"):
        raise AssertionError("The disputed PTIT001 rows must remain untouched")

    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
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
                if (video, frame) == REMOVE:
                    hits = [row for row in rows if row == EXPECTED_ROW]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact row at {video}:{frame}; found {len(hits)}")
                    record["detections"] = [row for row in rows if row is not hits[0]]
                    rows = record["detections"]
                    removed.append({"video": video, "frame": frame, **EXPECTED_ROW})
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 1):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})

    checked = changed = 0
    for before_path in files:
        with before_path.open("rb") as before, (OUTPUT / before_path.name).open("rb") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                if a != b:
                    changed += 1
                    if (before_path.stem, frame) != REMOVE:
                        raise AssertionError(f"Unexpected change at {before_path.stem}:{frame}")
                    rows = json.loads(a)["detections"]
                    rows.remove(EXPECTED_ROW)
                    if rows != json.loads(b)["detections"]:
                        raise AssertionError("The changed frame contains an unexpected edit")
                checked += 1
    if (checked, changed) != (EXPECTED_FRAMES, 1):
        raise AssertionError({"checked_frames": checked, "changed_frames": changed})

    decision = {
        "target_version": 238, "source_version": 237,
        "reviewed_tracklets": 40, "outcomes": {"keep": 29, "hold": 10, "remove": 1},
        "removed_rows": removed,
        "held_case": {"video": "ptit_001", "class": "person", "track_id": 4464,
                      "frames": [300, 301], "reason": "Independent cross-check found a plausible standing person partly covered by narrow boxes; preserve."},
        "review_files": [str((BATCH / name).relative_to(PROJECT)) for name in (
            "review_outcomes_agent01.json", "review_outcomes_agent02.json", "crosscheck_agent01_v237_removals.json")],
        "integrity": "Only VUTM001 person ID30486 at f579 was removed. PTIT001 ID4464 and all other rows were preserved.",
    }
    decision_path = GAP / "false_short_tracks_decision_v238.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 238, "parent_version": 237,
        "repair": "remove_one_cross_checked_stationary_person_background_box",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                    "output_boxes": output_boxes, "removed_rows": 1},
        "removed_rows": removed,
        "independent_reconstruction": {"status": "passed", "frames_checked": checked, "changed_frames_checked": changed},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V237 integrity passed", "proposal and independent cross-check agree on removal #25",
                   "disputed PTIT001 #34 remains unchanged", "only one exact row removed",
                   "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label cleanup; ambiguous rows remain unchanged; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
