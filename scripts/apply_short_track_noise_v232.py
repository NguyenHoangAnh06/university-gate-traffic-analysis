"""Remove the confirmed tree-sticker person false positives from V231."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v231"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v232"
DECISION = ROOT / "gap_redetection_review" / "short_track_noise_review_v231_batch1" / "review_outcomes.json"
VIDEO = "hust_002"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_192
REMOVE_ROWS = {
    1239: {"class": "person", "conf": 0.4902, "xyxy": [1401.0, 344.5, 1421.0, 386.5], "track_id": None},
    1240: {"class": "person", "conf": 0.6372, "xyxy": [1404.0, 344.0, 1424.0, 386.5], "track_id": 21450},
    1241: {"class": "person", "conf": 0.1339, "xyxy": [1414.0, 342.5, 1426.0, 385.5], "track_id": None},
    1242: {"class": "person", "conf": 0.3337, "xyxy": [1419.0, 342.0, 1431.0, 385.0], "track_id": None},
}


def matches(row, expected):
    return all(row.get(key) == value for key, value in expected.items())


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 231:
        raise AssertionError("V231 source integrity must pass before applying cleanup")
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    target = [x for x in decision.get("reviewed_outcomes", []) if x.get("review_index") == 24]
    if len(target) != 1 or target[0].get("root_verdict") != "REMOVE" or decision.get("target_label_version") != 232:
        raise AssertionError("Expected root-confirmed V232 removal decision for candidate #24")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed = []
    for source_path in paths:
        out_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, out_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {source_path.stem}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                changed = False
                if source_path.stem == VIDEO and frame_index in REMOVE_ROWS:
                    expected = REMOVE_ROWS[frame_index]
                    hits = [row for row in rows if matches(row, expected)]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact reviewed row at {VIDEO}:{frame_index}, got {len(hits)}")
                    rows = [row for row in rows if row is not hits[0]]
                    removed.append({"frame": frame_index, **expected})
                    changed = True
                output_boxes += len(rows)
                if changed:
                    record["detections"] = rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                frames += 1
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 4):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if set(x["frame"] for x in removed) != set(REMOVE_ROWS):
        raise AssertionError(f"Unexpected removed rows: {removed}")

    checked_frames = 0
    for source_path in paths:
        with source_path.open("rb") as src, (OUTPUT / source_path.name).open("rb") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                if before_line != after_line:
                    if source_path.stem != VIDEO or frame_index not in REMOVE_ROWS:
                        raise AssertionError(f"Unexpected changed frame {source_path.stem}:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected = REMOVE_ROWS[frame_index]
                    rows = list(before["detections"])
                    hits = [row for row in rows if matches(row, expected)]
                    if len(hits) != 1 or before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                        raise AssertionError(f"Cannot reconstruct reviewed row at {VIDEO}:{frame_index}")
                    rows = [row for row in rows if row is not hits[0]]
                    if rows != after["detections"]:
                        raise AssertionError(f"Unexpected row edit at {VIDEO}:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES:
        raise AssertionError(f"Independent reconstruction checked {checked_frames} frames")
    audit = {
        "status": "passed",
        "version": 232,
        "parent_version": 231,
        "repair": "remove_fixed_tree_sticker_person_false_positives",
        "video": VIDEO,
        "class": "person",
        "removed_rows": removed,
        "counts": {"videos": 13, "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames, "changed_frames_checked": len(REMOVE_ROWS)},
        "decision_file": str(DECISION.relative_to(PROJECT)),
        "checks": ["source V231 integrity passed", "four person detections on a fixed sticker/tree patch were removed at f1239-f1242", "all untouched frames are byte-identical and remaining rows/metadata reconstruct exactly"],
        "notes": "Conservative pseudo-label cleanup; still not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed_rows": len(removed), "output": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
