"""Remove three exact fixed-background false-positive rows from V238 review."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v240"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v241"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v238_batch1"
INPUT_BOXES = 2_162_127
FRAME_COUNT = 26_667
REMOVE = {
    ("vutm_001", 443): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.4016, "xyxy": [425.5, 466.2, 465.5, 554.0], "track_id": 12577},
    ("vutm_001", 444): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.152, "xyxy": [428.0, 466.5, 465.5, 553.5], "track_id": 12577},
    ("vutm_002", 1294): {"class": "person", "raw_label": "person", "conf": 0.5449, "xyxy": [1090.0, 302.5, 1106.0, 338.5], "track_id": 48726, "role_review": "pedestrian_or_rider"},
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed" or audit.get("version") != 240:
        raise AssertionError("V240 integrity must pass")
    proposal = json.loads((BATCH / "review_outcomes_agent02.json").read_text(encoding="utf-8-sig"))
    cross = json.loads((BATCH / "crosscheck_agent01_removals.json").read_text(encoding="utf-8-sig"))
    if proposal.get("labels_edited") or cross.get("labels_edited"):
        raise AssertionError("Review files must be read-only")
    for index in (25, 33):
        if next(x for x in proposal["outcomes"] if int(x["index"]) == index).get("decision") != "REMOVE":
            raise AssertionError(f"Proposal {index} is not REMOVE")
        if next(x for x in cross["outcomes"] if int(x["index"]) == index).get("decision") != "REMOVE":
            raise AssertionError(f"Independent cross-check {index} is not REMOVE")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    changed_frames = set()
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
                expected = REMOVE.get((video, frame))
                if expected is not None:
                    hits = [row for row in rows if row == expected]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact row at {video}:{frame}; found {len(hits)}")
                    record["detections"] = [row for row in rows if row is not hits[0]]
                    rows = record["detections"]
                    changed_frames.add((video, frame))
                    removed.append({"video": video, "frame": frame, **expected})
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1
    if (frames, input_boxes, output_boxes) != (FRAME_COUNT, INPUT_BOXES, INPUT_BOXES - 3):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    checked = 0
    for path in files:
        with path.open("rb") as before, (OUTPUT / path.name).open("rb") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                original = json.loads(a)
                expected = REMOVE.get((path.stem, frame))
                if expected is None:
                    if a != b:
                        raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                else:
                    original["detections"].remove(expected)
                    if original != json.loads(b):
                        raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                checked += 1
    if checked != FRAME_COUNT or changed_frames != set(REMOVE):
        raise AssertionError({"frames_checked": checked, "changed_frames": changed_frames})
    decision = {
        "target_version": 241, "source_version": 240, "reviewed_version": 238,
        "reviewed_candidates": 40, "outcomes": {"keep": 28, "hold": 10, "remove": 2},
        "removed_rows": removed,
        "review_files": [str((BATCH / name).relative_to(PROJECT)) for name in (
            "review_outcomes_agent02.json", "crosscheck_agent01_removals.json")],
        "integrity": "Only two independently cross-checked fixed-background false tracks were removed: VUTM001 motorcycle ID12577 (two rows) and VUTM002 person ID48726 (one row).",
    }
    decision_path = GAP / "false_static_track_decision_v241.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 241, "parent_version": 240,
        "repair": "remove_cross_checked_fixed_background_motorcycle_and_person_false_positives",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                    "output_boxes": output_boxes, "removed_rows": len(removed)},
        "removed_rows": removed,
        "independent_reconstruction": {"status": "passed", "frames_checked": checked,
                                       "changed_frames_checked": len(changed_frames)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V240 integrity passed", "both removals independently cross-checked",
                   "exactly three rows removed", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label cleanup; ambiguous rows remain unchanged; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
