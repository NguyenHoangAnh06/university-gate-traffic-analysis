"""Remove four visually cross-checked motorcycle-on-pedestrian false tracks."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v244"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v245"

# Exact source-frame fingerprints. The absent NEU001 f837 row is intentional.
TARGETS = {
    ("neu_001", 33973): {
        834: [1469.0, 826.5, 1509.0, 909.5],
        835: [1469.0, 818.5, 1513.0, 909.5],
        836: [1470.0, 820.0, 1514.0, 908.0],
        838: [1471.0, 818.5, 1525.0, 908.5],
        839: [1471.0, 818.0, 1523.0, 910.0],
    },
    ("hust_001", 22399): {
        1531: [1292.0, 603.0, 1328.0, 651.0],
        1532: [1292.0, 604.0, 1328.0, 653.0],
        1533: [1294.0, 603.0, 1326.0, 635.0],
        1534: [1292.0, 602.5, 1324.0, 633.5],
        1535: [1292.0, 603.0, 1320.0, 633.0],
    },
    ("hust_001", 12625): {
        809: [1324.0, 600.0, 1360.0, 638.0],
        810: [1328.0, 600.5, 1360.0, 635.5],
        811: [1329.0, 598.0, 1361.0, 633.0],
        812: [1331.0, 597.0, 1357.0, 626.0],
        813: [1332.0, 597.0, 1348.0, 623.0],
    },
    ("vutm_001", 47719): {
        1644: [874.0, 344.5, 906.0, 426.5],
        1646: [875.0, 349.5, 903.0, 424.5],
        1648: [876.0, 367.8, 900.0, 419.8],
    },
}
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_117
EXPECTED_REMOVE_COUNT = sum(len(frames) for frames in TARGETS.values())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_reviews():
    primary241 = read_json(GAP / "motorcycle_on_person_review_v241_batch1" / "review_outcomes_agent03.json")
    cross241 = read_json(GAP / "motorcycle_on_person_review_v241_batch1" / "crosscheck_agent01_removals.json")
    primary243 = read_json(GAP / "motorcycle_on_person_review_v243_batch1" / "review_outcomes_agent03.json")
    cross243 = read_json(GAP / "motorcycle_on_person_review_v243_batch1" / "independent_crosscheck_agent03.json")
    if cross241.get("labels_edited") is not False or cross243.get("read_only") is not True:
        raise AssertionError("Cross-checks must be read-only")
    wanted241 = {("neu_001", 33973), ("hust_001", 22399)}
    wanted243 = {("hust_001", 12625), ("vutm_001", 47719)}
    got241 = set()
    for row in primary241["candidates"]:
        key = (row.get("video"), int(row.get("track_id", -1)))
        if key in wanted241 and row.get("decision") == "REMOVE":
            got241.add(key)
    cross241_map = {(row["video"], int(row["track_id"])): row for row in cross241["outcomes"]}
    if got241 != wanted241 or any(cross241_map[k].get("decision") != "REMOVE" for k in wanted241):
        raise AssertionError("V241 primary and independent reviewer do not both confirm the two removals")
    got243 = set()
    for row in primary243["candidates"]:
        key = (row.get("video"), int(row.get("track_id", -1)))
        if key in wanted243 and row.get("decision") == "REMOVE":
            got243.add(key)
    cross243_map = {(row["video"], int(row["track_id"])): row for row in cross243["cases"]}
    if got243 != wanted243 or any(cross243_map[k].get("decision") != "REMOVE" for k in wanted243):
        raise AssertionError("V243 primary and independent reviewer do not both confirm the two removals")
    # The apparent HUST003 motorcycle-on-person candidate was explicitly cross-checked KEEP.
    if cross241_map.get(("hust_003", 16039), {}).get("decision") != "KEEP":
        raise AssertionError("The ambiguous HUST003 candidate must remain preserved")


def row_matches(row, track_id, box):
    return row.get("class") == "motorcycle" and row.get("track_id") == track_id and row.get("xyxy") == box


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 244:
        raise AssertionError("V244 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    # Check full-track observations and ensure no relationship metadata points at a removed motorcycle ID.
    observed = {key: {} for key in TARGETS}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record["detections"]:
                    key = (path.stem, row.get("track_id"))
                    if key in TARGETS and row.get("class") == "motorcycle":
                        observed[key][frame] = row["xyxy"]
                    if row.get("rider_vehicle_track_id") in {key[1] for key in TARGETS if key[0] == path.stem}:
                        raise AssertionError(f"Unexpected rider-vehicle reference to proposed false track at {path.stem}:{frame}")
                    if row.get("bicycle_rider_track_id") in {key[1] for key in TARGETS if key[0] == path.stem}:
                        raise AssertionError(f"Unexpected bicycle-rider reference to proposed false track at {path.stem}:{frame}")
    for key, frames in TARGETS.items():
        if observed[key] != frames:
            raise AssertionError({"key": key, "observed": observed[key], "expected": frames})

    OUTPUT.mkdir(parents=True)
    frames_checked = input_boxes = output_boxes = removed_count = 0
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
                if (video, None) in TARGETS:
                    raise AssertionError("Invalid target key")
                for (target_video, track_id), target_frames in TARGETS.items():
                    if target_video != video or frame not in target_frames:
                        continue
                    matches = [row for row in updated["detections"] if row_matches(row, track_id, target_frames[frame])]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected exact single target row {video} ID{track_id} f{frame}")
                    updated["detections"].remove(matches[0])
                    removed_rows.append({"video": video, "frame": frame, "row": matches[0]})
                    removed_count += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                output_boxes += len(updated["detections"])
                frames_checked += 1

    if frames_checked != EXPECTED_FRAMES or input_boxes != EXPECTED_INPUT_BOXES or output_boxes != EXPECTED_INPUT_BOXES - EXPECTED_REMOVE_COUNT or removed_count != EXPECTED_REMOVE_COUNT:
        raise AssertionError({"frames": frames_checked, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed": removed_count})

    # Independently reconstruct all output rows and confirm only the exact 18 reviewed fingerprints were removed.
    reconstructed = 0
    target_set = {(video, frame, tid, tuple(box)) for (video, tid), rows in TARGETS.items() for frame, box in rows.items()}
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (line_before, line_after) in enumerate(zip(before, after)):
                old = json.loads(line_before)
                expected = copy.deepcopy(old)
                expected["detections"] = [row for row in expected["detections"] if not (
                    (path.stem, frame, row.get("track_id"), tuple(row.get("xyxy", []))) in target_set
                    and row.get("class") == "motorcycle")]
                if expected != json.loads(line_after):
                    raise AssertionError(f"Unexpected output difference at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = {
        "target_version": 245, "source_version": 244,
        "reviewed_batches": ["motorcycle_on_person_review_v241_batch1", "motorcycle_on_person_review_v243_batch1"],
        "removed_rows": removed_rows,
        "evidence": "Four short motorcycle-class tracklets were removed only after visual review plus independent cross-check: two follow pedestrians and two sit on a fixed red/orange post/panel. The V241 HUST003 ID16039 candidate was explicitly cross-checked as a real scooter tail and is preserved.",
        "integrity": "Only the 18 exact reviewed motorcycle rows were removed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "false_motorcycle_short_track_decision_v245.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 245, "parent_version": 244,
        "repair": "remove_four_independently_crosschecked_false_short_motorcycle_tracks",
        "counts": {"videos": len(files), "frames": frames_checked, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": removed_count},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(target_set)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V244 integrity passed", "primary and independent reviews agree for all four tracks",
                   "ambiguous HUST003 real motorcycle retained", "relationship references checked",
                   "all 26,667 frames reconstructed"],
        "notes": "These are cleaned pseudo-labels, not ground truth; ambiguous tracks remain unchanged.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
