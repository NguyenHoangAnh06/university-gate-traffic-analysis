"""Remove three independently cross-checked short motorcycle-on-pedestrian tracks."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v246"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v247"
TARGETS = {
    ("neu_001", 32917): {
        807: [1443.0, 756.0, 1485.0, 831.0],
        816: [1446.0, 757.0, 1482.0, 851.0],
        817: [1446.0, 752.0, 1482.0, 854.0],
    },
    ("huce_003", 21913): {
        1664: [841.5, 796.0, 871.5, 842.0],
        1665: [840.0, 797.0, 874.0, 845.0],
    },
    ("neu_002", 26311): {
        638: [246.0, 435.0, 260.5, 463.5],
        639: [249.8, 433.5, 263.2, 459.5],
    },
}
EXPECTED_REMOVE_COUNT = sum(len(frames) for frames in TARGETS.values())
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162097


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_reviews():
    batch = GAP / "motorcycle_on_person_review_v245_batch1"
    primary = read(batch / "review_outcomes_agent03.json")
    cross = read(batch / "crosscheck_agent01_removals.json")
    if primary.get("read_only") is not True or cross.get("labels_edited") is not False:
        raise AssertionError("Reviews must be read-only")
    primary_cases = {(x["video"], int(x["track_id"])): x for x in primary["candidates"]}
    cross_cases = {(x["video"], int(x["track_id"])): x for x in cross["outcomes"]}
    if set(primary_cases[k].get("decision") for k in TARGETS) != {"REMOVE"}:
        raise AssertionError("Primary reviewer no longer confirms all target tracks")
    if set(cross_cases[k].get("decision") for k in TARGETS) != {"REMOVE"}:
        raise AssertionError("Independent reviewer no longer confirms all target tracks")
    for key, expected_frames in TARGETS.items():
        p_rows = {int(x["frame"]): x["xyxy"] for x in primary_cases[key].get("rows_to_remove", [])}
        c_rows = {int(x["frame"]): x["xyxy"] for x in cross_cases[key].get("remove_rows", [])}
        if p_rows != expected_frames or c_rows != expected_frames:
            raise AssertionError({"key": key, "primary": p_rows, "crosscheck": c_rows, "expected": expected_frames})


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 246:
        raise AssertionError("V246 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    observed = {key: {} for key in TARGETS}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                link_ids = {tid for video, tid in TARGETS if video == path.stem}
                for row in record["detections"]:
                    key = (path.stem, row.get("track_id"))
                    if key in TARGETS and row.get("class") == "motorcycle":
                        observed[key][frame] = row["xyxy"]
                    if row.get("rider_vehicle_track_id") in link_ids or row.get("bicycle_rider_track_id") in link_ids:
                        raise AssertionError(f"Unexpected relationship reference to false motorcycle at {path.stem}:{frame}")
    if observed != TARGETS:
        raise AssertionError({"observed": observed, "expected": TARGETS})

    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed_rows = []
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                input_boxes += len(record["detections"])
                updated = copy.deepcopy(record)
                target_rows = [(tid, rows[frame]) for (target_video, tid), rows in TARGETS.items()
                               if target_video == video and frame in rows]
                if target_rows:
                    if len(target_rows) != 1:
                        raise AssertionError(f"Ambiguous target ID at {video}:{frame}")
                    track_id, target_box = target_rows[0]
                    matches = [r for r in updated["detections"] if r.get("class") == "motorcycle" and r.get("track_id") == track_id and r.get("xyxy") == target_box]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact target row at {video}:{frame}")
                    updated["detections"].remove(matches[0])
                    removed_rows.append({"video": video, "frame": frame, "row": matches[0]})
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                output_boxes += len(updated["detections"])
                frames += 1
    if (frames, input_boxes, output_boxes, len(removed_rows)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - EXPECTED_REMOVE_COUNT, EXPECTED_REMOVE_COUNT):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed": len(removed_rows)})

    reconstructed = 0
    exact = {(video, frame, tid, tuple(box)) for (video, tid), rows in TARGETS.items() for frame, box in rows.items()}
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                old = json.loads(a)
                expected = copy.deepcopy(old)
                expected["detections"] = [r for r in expected["detections"] if not (
                    (path.stem, frame, r.get("track_id"), tuple(r.get("xyxy", []))) in exact
                    and r.get("class") == "motorcycle")]
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = {
        "target_version": 247, "source_version": 246,
        "review_batch": "motorcycle_on_person_review_v245_batch1",
        "removed_rows": removed_rows,
        "review_files": [str((GAP / "motorcycle_on_person_review_v245_batch1" / n).relative_to(PROJECT))
                         for n in ("review_outcomes_agent03.json", "crosscheck_agent01_removals.json")],
        "evidence": "Independent reviewers confirm each motorcycle-class box tracks a pedestrian; real nearby scooters/riders are spatially distinct and retained.",
        "integrity": "Only the seven exact reviewed rows were removed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "false_motorcycle_short_track_decision_v247.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 247, "parent_version": 246,
        "repair": "remove_three_independently_crosschecked_motorcycle_on_pedestrian_tracklets",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed_rows": len(removed_rows)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed, "exact_removed_fingerprints": len(exact)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V246 integrity passed", "primary and independent image reviews agree", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
