"""Remove only the confirmed fixed-sign false-positive rows from V228."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v228"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v229"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v229_batch1"
OUTCOMES = BATCH / "review_outcomes.json"
VIDEO = "hust_001"
EXPECTED_INPUT_BOXES = 2_162_221
EXPECTED_FRAMES = 26_667
REMOVE_ROWS = {
    1080: {"class": "person", "conf": 0.3242, "xyxy": [928.5, 456.0, 937.5, 497.5], "track_id": None},
    1081: {"class": "person", "conf": 0.5566, "xyxy": [930.5, 456.0, 940.5, 498.0], "track_id": 41040},
    1082: {"class": "person", "conf": 0.3225, "xyxy": [933.0, 462.5, 947.0, 496.5], "track_id": None},
}


def matches(row, expected):
    return all(row.get(key) == value for key, value in expected.items())


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 228:
        raise AssertionError("V228 source integrity must pass before applying this cleanup")
    outcomes = json.loads(OUTCOMES.read_text(encoding="utf-8"))
    confirmed = [x for x in outcomes.get("reviewed_outcomes", []) if x.get("review_index") == 40]
    if len(confirmed) != 1 or confirmed[0].get("root_verdict") != "REMOVE":
        raise AssertionError("The singleton must have a root-confirmed REMOVE decision")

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
                        raise AssertionError(f"Expected exactly one reviewed row at {VIDEO}:{frame_index}, got {len(hits)}")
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
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 3):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if {x["frame"] for x in removed} != set(REMOVE_ROWS):
        raise AssertionError(f"Unexpected removed rows: {removed}")

    checked_frames = checked_detections = 0
    for source_path in paths:
        with source_path.open(encoding="utf-8") as src, (OUTPUT / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before = json.loads(before_line)
                after = json.loads(after_line)
                expected_rows = list(before["detections"])
                if source_path.stem == VIDEO and frame_index in REMOVE_ROWS:
                    expected = REMOVE_ROWS[frame_index]
                    hits = [row for row in expected_rows if matches(row, expected)]
                    if len(hits) != 1:
                        raise AssertionError(f"Reconstruction cannot find unique reviewed row at {VIDEO}:{frame_index}")
                    expected_rows = [row for row in expected_rows if row is not hits[0]]
                if before.get("canonical_frame_index") != after.get("canonical_frame_index") or expected_rows != after["detections"]:
                    raise AssertionError(f"Independent reconstruction mismatch at {source_path.stem}:{frame_index}")
                checked_frames += 1
                checked_detections += len(after["detections"])

    audit = {
        "status": "passed",
        "version": 229,
        "parent_version": 228,
        "repair": "remove_fixed_sign_support_person_false_positives",
        "video": VIDEO,
        "class": "person",
        "removed_rows": removed,
        "counts": {"videos": 13, "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames, "detections_checked": checked_detections},
        "review_outcomes": str(OUTCOMES.relative_to(PROJECT)),
        "checks": [
            "source V228 integrity passed",
            "the same fixed sign support was checked across f1079-f1083 while nearby people/motorcycles moved",
            "only three exact person rows at f1080-f1082 were removed",
            "all other rows, IDs, and frame metadata reconstruct exactly from V228",
        ],
        "notes": "Conservative pseudo-label cleanup; still not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed_rows": len(removed), "output": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
