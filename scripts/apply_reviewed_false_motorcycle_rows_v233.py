"""Remove six independently reviewed motorcycle-class false detections from V232."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v232"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v233"
GAP = ROOT / "gap_redetection_review"
DECISION = GAP / "false_motorcycle_decision_v233.json"

EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_183
REMOVE_ROWS = {
    ("hust_002", 63): {
        "class": "motorcycle",
        "raw_label": "motorcycle",
        "conf": 0.498,
        "xyxy": [1162.0, 689.0, 1186.0, 745.0],
        "track_id": 931,
    },
    ("neu_001", 1003): {
        "class": "motorcycle", "raw_label": "motorcycle", "conf": 0.6992,
        "xyxy": [128.2, 869.0, 183.0, 961.0], "track_id": 42073,
    },
    ("neu_001", 1004): {
        "class": "motorcycle", "raw_label": "motorcycle", "conf": 0.2261,
        "xyxy": [110.2, 874.0, 193.2, 972.0], "track_id": 42073,
    },
    ("neu_001", 1005): {
        "class": "motorcycle", "raw_label": "motorcycle", "conf": 0.6636,
        "xyxy": [137.5, 879.0, 206.0, 983.0], "track_id": 42073,
    },
    ("neu_001", 1006): {
        "class": "motorcycle", "raw_label": "motorcycle", "conf": 0.4629,
        "xyxy": [148.8, 896.0, 210.2, 992.0], "track_id": 42073,
    },
    ("neu_001", 1007): {
        "class": "motorcycle", "raw_label": "motorcycle", "conf": 0.5908,
        "xyxy": [160.0, 906.0, 228.0, 1002.0], "track_id": 42073,
    },
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 232:
        raise AssertionError("V232 source integrity must pass before applying cleanup")

    videos = sorted(SOURCE.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 video label files, got {len(videos)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed = []

    for source_path in videos:
        video = source_path.stem
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                expected = REMOVE_ROWS.get((video, frame_index))
                if expected is not None:
                    hits = [row for row in rows if row == expected]
                    if len(hits) != 1:
                        raise AssertionError(
                            f"Expected one exact reviewed detection at {video}:{frame_index}, got {len(hits)}"
                        )
                    rows = [row for row in rows if row is not hits[0]]
                    removed.append({"video": video, "frame": frame_index, **expected})
                    record["detections"] = rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1

    if (frames, input_boxes, output_boxes) != (
        EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - len(REMOVE_ROWS)
    ):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    removed_keys = {(row["video"], row["frame"]) for row in removed}
    if removed_keys != set(REMOVE_ROWS):
        raise AssertionError(f"Unexpected or incomplete removal set: {removed_keys}")

    checked_frames = changed_frames = 0
    for source_path in videos:
        video = source_path.stem
        with source_path.open("rb") as src, (OUTPUT / source_path.name).open("rb") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                if before_line != after_line:
                    changed_frames += 1
                    expected = REMOVE_ROWS.get((video, frame_index))
                    if expected is None:
                        raise AssertionError(f"Unexpected changed frame {video}:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    hits = [row for row in before["detections"] if row == expected]
                    if len(hits) != 1:
                        raise AssertionError(f"Cannot reconstruct reviewed row at {video}:{frame_index}")
                    reconstructed = list(before["detections"])
                    reconstructed.remove(hits[0])
                    if reconstructed != after["detections"]:
                        raise AssertionError(f"Unexpected edit at {video}:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES or changed_frames != len(REMOVE_ROWS):
        raise AssertionError({"checked_frames": checked_frames, "changed_frames": changed_frames})

    audit = {
        "status": "passed",
        "version": 233,
        "parent_version": 232,
        "repair": "remove_exact_cross_video_motorcycle_class_false_detections",
        "counts": {
            "videos": len(videos),
            "frames": frames,
            "input_boxes": input_boxes,
            "output_boxes": output_boxes,
            "removed_rows": len(removed),
        },
        "removed_rows": removed,
        "independent_reconstruction": {
            "status": "passed",
            "frames_checked": checked_frames,
            "changed_frames_checked": changed_frames,
        },
        "decision_file": str(DECISION.relative_to(PROJECT)),
        "checks": [
            "source V232 integrity passed",
            "only six exact, visually confirmed motorcycle-class rows were removed",
            "all other frames are byte-identical and changed frames reconstruct from exact row fingerprints",
            "overlapping bicycle and person detections were preserved",
        ],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "passed", "audit": audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
