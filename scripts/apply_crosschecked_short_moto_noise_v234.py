"""Remove two independently cross-checked 2-frame motorcycle false tracks from V233."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v233"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v234"
DECISION = ROOT / "gap_redetection_review" / "crosscheck_short_moto_person_v232_agent01.json"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_177
REMOVE_ROWS = {
    (505, 8491): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.4551, "xyxy": [1211.0, 642.0, 1241.0, 696.0], "track_id": 8491},
    (506, 8491): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.3503, "xyxy": [1216.0, 643.0, 1240.0, 697.0], "track_id": 8491},
    (1178, 23299): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.4092, "xyxy": [472.5, 647.0, 531.0, 711.0], "track_id": 23299},
    (1181, 23299): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.3108, "xyxy": [472.0, 654.0, 530.0, 724.0], "track_id": 23299},
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 233:
        raise AssertionError("V233 source integrity must pass")
    crosscheck = json.loads(DECISION.read_text(encoding="utf-8"))
    cases = {int(x["track_id"]): x for x in crosscheck.get("cases", [])}
    if set(cases) != {8491, 23299} or any(not x.get("verdict", "").startswith("REMOVE") for x in cases.values()):
        raise AssertionError("Expected independent visual REMOVE verdicts for both complete two-row tracks")

    videos = sorted(SOURCE.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(videos)}")
    OUTPUT.mkdir(parents=True)
    input_boxes = output_boxes = 0
    removed = []
    frames = 0
    for source_path in videos:
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {source_path.stem}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                targets = [
                    expected for (target_frame, _), expected in REMOVE_ROWS.items()
                    if target_frame == frame_index
                ] if source_path.stem == "huce_002" else []
                if len(targets) > 1:
                    raise AssertionError(f"More than one reviewed removal at huce_002:{frame_index}")
                frame_target = targets[0] if targets else None
                if frame_target is not None:
                    hits = [row for row in rows if row == frame_target]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected exactly one reviewed row huce_002:{frame_index}")
                    rows = [row for row in rows if row is not hits[0]]
                    record["detections"] = rows
                    removed.append({"frame": frame_index, **frame_target})
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1
    if input_boxes != EXPECTED_INPUT_BOXES or output_boxes != EXPECTED_INPUT_BOXES - len(REMOVE_ROWS):
        raise AssertionError({"input_boxes": input_boxes, "output_boxes": output_boxes})
    if {(x["frame"], x["track_id"]) for x in removed} != set(REMOVE_ROWS):
        raise AssertionError("Incomplete exact removal set")

    checked_frames = 0
    for before_path in videos:
        with before_path.open("rb") as before_stream, (OUTPUT / before_path.name).open("rb") as after_stream:
            for frame_index, (before_line, after_line) in enumerate(zip(before_stream, after_stream)):
                if before_line != after_line:
                    if before_path.stem != "huce_002":
                        raise AssertionError(f"Unexpected changed video {before_path.stem}")
                    expected = next((v for (f, _), v in REMOVE_ROWS.items() if f == frame_index), None)
                    if expected is None:
                        raise AssertionError(f"Unexpected changed frame huce_002:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    remaining = list(before["detections"])
                    remaining.remove(expected)
                    if remaining != after["detections"]:
                        raise AssertionError(f"Unexpected edit at huce_002:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES or frames != EXPECTED_FRAMES:
        raise AssertionError(f"Independent reconstruction checked {checked_frames} frames")

    audit = {
        "status": "passed", "version": 234, "parent_version": 233,
        "repair": "remove_two_visual_cross_checked_two_frame_motorcycle_false_tracks",
        "counts": {"videos": 13, "frames": checked_frames, "input_boxes": EXPECTED_INPUT_BOXES,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "removed_tracks": [
            {"video": "huce_002", "track_id": 8491, "frames": [505, 506],
             "reason": "stationary false motorcycle detections on fixed barrier/sign"},
            {"video": "huce_002", "track_id": 23299, "frames": [1178, 1181],
             "reason": "motorcycle-class false detections on rider upper body; scooter outside box"},
        ],
        "removed_rows": removed,
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames,
                                       "changed_frames_checked": len(REMOVE_ROWS)},
        "decision_file": str(DECISION.relative_to(PROJECT)),
        "checks": ["source V233 integrity passed", "two independent reviewers agreed on both full short tracks",
                   "only exact four motorcycle rows were removed", "all untouched rows and metadata reconstruct exactly"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
