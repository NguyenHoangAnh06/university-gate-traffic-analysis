"""Remove three independently cross-checked short motorcycle-on-pedestrian tracks."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v248"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v249"
TARGETS = {
    ("vutm_001", 18985): {
        637: ([684.0, 264.5, 711.0, 317.5], 0.4187),
        638: ([684.0, 263.8, 712.0, 315.8], 0.5527),
    },
    ("vutm_001", 47449): {
        1638: ([879.0, 396.0, 903.0, 445.0], 0.543),
    },
    ("huce_002", 28147): {
        1487: ([871.5, 686.0, 897.5, 724.0], 0.4456),
        1488: ([862.5, 683.0, 899.5, 720.0], 0.4092),
        1489: ([859.0, 680.0, 901.0, 717.0], 0.5293),
        1490: ([858.0, 676.0, 902.0, 714.0], 0.5908),
        1491: ([861.0, 673.5, 903.0, 710.5], 0.5776),
    },
}
REMOVE_COUNT = sum(len(rows) for rows in TARGETS.values())
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162087


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_reviews():
    b1 = GAP / "motorcycle_on_person_review_v247_batch1"
    b2 = GAP / "motorcycle_on_person_review_v247_batch1"
    primary1 = read(b1 / "review_outcomes_agent03.json")
    cross1 = read(b1 / "crosscheck_agent01_id18985.json")
    primary2 = read(b2 / "review_outcomes_agent03_21_40.json")
    cross2 = read(b2 / "crosscheck_agent02_removals_21_40.json")
    v241_cross = read(GAP / "motorcycle_on_person_review_v241_batch1" / "crosscheck_agent01_removals.json")
    if primary1.get("labels_edited") not in (False, None) or cross1.get("labels_edited") is not False:
        raise AssertionError("V247 batch1 review #1–20 must be read-only")
    if primary2.get("labels_edited") not in (False, None) or cross2.get("labels_edited") is not False or cross2.get("read_only") is not True:
        raise AssertionError("V247 batch1 review #21–40 must be read-only")
    p1 = {(x["video"], int(x["track_id"])): x for x in primary1["outcomes"]}
    c1 = (cross1.get("video"), int(cross1.get("track_id", -1)))
    p2 = {(x["video"], int(x["track_id"])): x for x in primary2["outcomes"]}
    c2 = {(x["video"], int(x["track_id"])): x for x in cross2["crosschecks"]}
    first = ("vutm_001", 18985)
    if p1[first].get("decision") != "REMOVE" or c1 != first or cross1.get("verdict") != "REMOVE":
        raise AssertionError("VUTM001 ID18985 is not confirmed by both reviewers")
    for key in (("vutm_001", 47449), ("huce_002", 28147)):
        if p2[key].get("decision") != "REMOVE" or c2[key].get("verdict") != "CONFIRM_REMOVE":
            raise AssertionError(f"Target {key} is not confirmed by both reviewers")
        primary_rows = {int(x["frame"]): x["xyxy"] for x in p2[key].get("row_fingerprints", [])}
        cross_rows = {int(x["frame"]): x["xyxy"] for x in c2[key].get("row_fingerprints", [])}
        expected = {f: box for f, (box, _) in TARGETS[key].items()}
        if primary_rows != expected or cross_rows != expected:
            raise AssertionError({"key": key, "primary": primary_rows, "cross": cross_rows, "expected": expected})
    # Guard against a previous camera/rider ambiguity being mistaken for pedestrian noise.
    v241_cases = {(x["video"], int(x["track_id"])): x for x in v241_cross["outcomes"]}
    if v241_cases.get(("hust_003", 16039), {}).get("decision") != "KEEP":
        raise AssertionError("HUST003 ID16039 was independently confirmed as a real scooter and must be kept")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 248:
        raise AssertionError("V248 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    observed = {key: {} for key in TARGETS}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                rows = json.loads(line)["detections"]
                link_ids = {tid for video, tid in TARGETS if video == path.stem}
                for row in rows:
                    key = (path.stem, row.get("track_id"))
                    if key in TARGETS and row.get("class") == "motorcycle":
                        observed[key][frame] = (row["xyxy"], row["conf"])
                    if row.get("rider_vehicle_track_id") in link_ids or row.get("bicycle_rider_track_id") in link_ids:
                        raise AssertionError(f"Unexpected rider relationship points to false motorcycle at {path.stem}:{frame}")
    if observed != TARGETS:
        raise AssertionError({"observed": observed, "expected": TARGETS})

    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed = []
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                input_boxes += len(record["detections"])
                updated = copy.deepcopy(record)
                target = [(tid, specs[frame]) for (target_video, tid), specs in TARGETS.items()
                          if target_video == video and frame in specs]
                if target:
                    if len(target) != 1:
                        raise AssertionError(f"Ambiguous track target at {video}:{frame}")
                    track_id, (box, conf) = target[0]
                    matches = [r for r in updated["detections"] if r.get("class") == "motorcycle" and r.get("track_id") == track_id and r.get("xyxy") == box and r.get("conf") == conf]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact removal row at {video}:{frame}")
                    updated["detections"].remove(matches[0])
                    removed.append({"video": video, "frame": frame, "row": matches[0]})
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                output_boxes += len(updated["detections"])
                frames += 1
    if (frames, input_boxes, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - REMOVE_COUNT, REMOVE_COUNT):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed": len(removed)})

    exact = {(video, frame, track_id, tuple(box), conf)
             for (video, track_id), rows in TARGETS.items()
             for frame, (box, conf) in rows.items()}
    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                old = json.loads(a)
                expected = copy.deepcopy(old)
                expected["detections"] = [r for r in expected["detections"] if not (
                    (path.stem, frame, r.get("track_id"), tuple(r.get("xyxy", [])), r.get("conf")) in exact
                    and r.get("class") == "motorcycle")]
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = {
        "target_version": 249, "source_version": 248,
        "review_batches": ["motorcycle_on_person_review_v247_batch1 #1–20", "motorcycle_on_person_review_v247_batch1 #21–40"],
        "removed_rows": removed,
        "review_files": [
            str((GAP / "motorcycle_on_person_review_v247_batch1" / name).relative_to(PROJECT))
            for name in ("review_outcomes_agent03.json", "crosscheck_agent01_id18985.json",
                         "review_outcomes_agent03_21_40.json", "crosscheck_agent02_removals_21_40.json")
        ],
        "evidence": "Two independent reviewers confirmed each short motorcycle-class track follows a pedestrian; nearby true scooters/riders are separate. HUST003 ID16039, separately reviewed, is a real scooter tail and remains kept.",
        "integrity": "Only the eight exact reviewed motorcycle rows were removed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "false_motorcycle_short_track_decision_v249.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 249, "parent_version": 248,
        "repair": "remove_three_independently_crosschecked_short_motorcycle_pedestrian_false_tracks",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed, "exact_removed_fingerprints": len(exact)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V248 integrity passed", "primary and independent reviews agree for all three tracks",
                   "known true scooter candidate kept", "relationship references checked", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label cleanup; ambiguous tracks remain unchanged; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
