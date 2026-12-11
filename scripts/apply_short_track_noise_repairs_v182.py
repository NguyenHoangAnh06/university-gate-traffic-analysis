"""Remove exact fixed-background and cross-class duplicate rows from V180."""

import copy
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v180"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v182"
STAGING = ROOT / "botsort_by_class_60_repaired_v182.partial"
REVIEW_ROOT = ROOT / "gap_redetection_review"
BATCH = REVIEW_ROOT / "short_track_noise_review_v181_batch1"
DECISION_FILE = REVIEW_ROOT / "short_track_noise_decision_v182.json"


ROW_SPECS = [
    # HUST003: motorcycle boxes lie on a stationary pink gatehouse fixture.
    {"video": "hust_003", "frame": 918, "class": "motorcycle", "track_id": 11053,
     "xyxy": [163.8, 386.2, 185.2, 403.2], "conf": 0.4358},
    {"video": "hust_003", "frame": 919, "class": "motorcycle", "track_id": 11053,
     "xyxy": [164.0, 383.0, 187.0, 401.0], "conf": 0.171},
    # HUCE002: false motorcycle box on the car hood; retain car ID1148.
    {"video": "huce_002", "frame": 1137, "class": "motorcycle", "track_id": 22267,
     "xyxy": [0.6, 995.0, 194.6, 1077.0], "conf": 0.3345,
     "reason": "The motorcycle box lies on a dark passenger-car hood and duplicates car ID1148; retain the car box."},
    # NEU001: untracked car rows duplicate green shuttle/truck ID250.
    {"video": "neu_001", "frame": 206, "class": "car", "track_id": None,
     "xyxy": [0.2, 483.5, 137.5, 601.5], "conf": 0.1981,
     "reason": "Untracked car box duplicates green shuttle/truck ID250 in the same frame."},
    {"video": "neu_001", "frame": 207, "class": "car", "track_id": None,
     "xyxy": [1.1, 487.5, 142.0, 604.5], "conf": 0.3557,
     "reason": "Untracked car box duplicates green shuttle/truck ID250 in the same frame."},
    # PTIT001: wrong-class truck rows duplicate passenger-car ID6392.
    {"video": "ptit_001", "frame": 1926, "class": "truck", "track_id": 298,
     "xyxy": [453.1, 426.1, 476.0, 446.6], "conf": 0.4514,
     "reason": "Truck ID298 duplicates passenger-car ID6392 at near-identical coordinates; retain the car track."},
    {"video": "ptit_001", "frame": 1927, "class": "truck", "track_id": 298,
     "xyxy": [456.4, 425.7, 477.8, 447.0], "conf": 0.3398,
     "reason": "Truck ID298 duplicates passenger-car ID6392 at near-identical coordinates; retain the car track."},
    {"video": "ptit_001", "frame": 1928, "class": "truck", "track_id": 298,
     "xyxy": [456.4, 425.9, 479.6, 447.2], "conf": 0.2974,
     "reason": "Truck ID298 duplicates passenger-car ID6392 at near-identical coordinates; retain the car track."},
    # HUST002: wrong-class truck rows duplicate silver passenger-car ID626.
    {"video": "hust_002", "frame": 238, "class": "truck", "track_id": 142,
     "xyxy": [0.1, 229.2, 95.2, 270.2], "conf": 0.4609,
     "reason": "Truck ID142 duplicates passenger-car ID626 on the silver car; retain the car hypothesis."},
    {"video": "hust_002", "frame": 240, "class": "truck", "track_id": 142,
     "xyxy": [0.0, 229.2, 94.9, 270.5], "conf": 0.2942,
     "reason": "Truck ID142 duplicates passenger-car ID626 on the silver car; retain the car hypothesis."},
    # NEU003: motorcycle ID25111 duplicates bicycle ID353.
    {"video": "neu_003", "frame": 618, "class": "motorcycle", "track_id": 25111,
     "xyxy": [404.5, 969.5, 521.5, 1074.0], "conf": 0.646,
     "reason": "Motorcycle ID25111 duplicates bicycle ID353 at near-identical coordinates; retain the bicycle row."},
    {"video": "neu_003", "frame": 619, "class": "motorcycle", "track_id": 25111,
     "xyxy": [426.0, 977.0, 546.0, 1079.0], "conf": 0.6826,
     "reason": "Motorcycle ID25111 duplicates bicycle ID353 at near-identical coordinates; retain the bicycle row."},
    # HUCE002: motorcycle ID27109 duplicates the dark sedan/car ID1148.
    {"video": "huce_002", "frame": 1422, "class": "motorcycle", "track_id": 27109,
     "xyxy": [1.0, 889.0, 360.0, 1075.0], "conf": 0.1853,
     "reason": "Motorcycle ID27109 duplicates the dark sedan hood in car ID1148; retain the car row."},
    {"video": "huce_002", "frame": 1423, "class": "motorcycle", "track_id": 27109,
     "xyxy": [1.0, 895.0, 363.5, 1076.0], "conf": 0.1447,
     "reason": "Motorcycle ID27109 duplicates the dark sedan hood in car ID1148; retain the car row."},
    {"video": "huce_002", "frame": 1424, "class": "motorcycle", "track_id": 27109,
     "xyxy": [1.0, 894.0, 359.8, 1076.0], "conf": 0.1329,
     "reason": "Motorcycle ID27109 duplicates the dark sedan hood in car ID1148; retain the car row."},
    {"video": "huce_002", "frame": 1425, "class": "motorcycle", "track_id": 27109,
     "xyxy": [1.0, 898.0, 351.5, 1076.0], "conf": 0.1437,
     "reason": "Motorcycle ID27109 duplicates the dark sedan hood in car ID1148; retain the car row."},
]
REASON = "Independent visual review confirmed a fixed-background or exact cross-class duplicate detection."

VERDICTS = {
    1: ("KEEP", "A small road user is visible beside the curb."),
    2: ("HOLD", "Tiny person-like shape near traffic; reviewers disagree and it is retained."),
    3: ("HOLD", "Very small figure in a crowd; no deletion-safe evidence."),
    4: ("KEEP", "Rider/person is visible on the approaching scooter."),
    5: ("KEEP", "A rider/pedestrian is visible among traffic."),
    6: ("HOLD", "Small distant motorcycle candidate; retained due limited detail."),
    7: ("DELETE", "Both boxes fall on the same fixed pink fixture by the gatehouse; adjacent frames confirm no motorcycle is present."),
    8: ("KEEP", "A live person is visible near the storefront."),
    9: ("HOLD", "Tiny distant person box; insufficient detail."),
    10: ("HOLD", "Severely clipped left-edge vehicle candidate; not safe to delete."),
    11: ("HOLD", "Small boxes at the frame edge; could be a cropped vehicle, retained."),
    12: ("DELETE", "The singleton motorcycle box lies on a dark car hood and duplicates car ID1148; remove the motorcycle row."),
    13: ("KEEP", "Live pedestrians are visible at the crossing."),
    14: ("HOLD", "Only a narrow left-edge motorcycle box is visible."),
    15: ("KEEP", "A motorcycle/rider is visible beside the roadside pole."),
    16: ("KEEP", "A cyclist/bicycle moves through traffic across three frames."),
    17: ("HOLD", "A bicycle-like shape near the guard kiosk may be parked or part of the structure."),
    18: ("KEEP", "The detection tracks the front of a moving green shuttle; two near-identical untracked car hypotheses are removed."),
    19: ("KEEP", "A real white van/truck moves behind the tree."),
    20: ("KEEP", "A bus moves across the frame; its large boxes follow the vehicle."),
}


def build_operations():
    result = defaultdict(list)
    for spec in ROW_SPECS:
        path = SOURCE / f"{spec['video']}.jsonl"
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame == spec["frame"]:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {spec['video']}:{frame}")
                    matches = [row for row in record["detections"]
                               if row.get("class") == spec["class"]
                               and row.get("track_id") == spec["track_id"]
                               and row.get("xyxy") == spec["xyxy"]
                               and row.get("conf") == spec["conf"]]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact row at {spec['video']}:{frame}, got {len(matches)}")
                    result[(spec["video"], frame)].append({
                        "video": spec["video"], "frame": frame, "class": spec["class"],
                        "track_id": spec["track_id"], "exact_xyxy": matches[0]["xyxy"],
                        "exact_conf": matches[0]["conf"], "reason": spec.get("reason", REASON),
                    })
                    break
            else:
                raise AssertionError(f"Source frame missing: {spec['video']}:{spec['frame']}")
    if sum(map(len, result.values())) != 16 or len(result) != 16:
        raise AssertionError("Expected 16 unique exact source rows across 16 frame pairs")
    return result


def apply_exact(record, video, frame, operations):
    remove = set()
    for op in operations.get((video, frame), []):
        matches = [i for i, row in enumerate(record["detections"])
                   if row.get("class") == op["class"] and row.get("track_id") == op["track_id"]
                   and row.get("xyxy") == op["exact_xyxy"] and row.get("conf") == op["exact_conf"]]
        if len(matches) != 1 or matches[0] in remove:
            raise AssertionError(f"Exact row missing/ambiguous at {video}:{frame}: {op}")
        remove.add(matches[0])
    if remove:
        record["detections"] = [row for i, row in enumerate(record["detections"]) if i not in remove]
    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
    return record, len(remove)


def candidate_outcomes():
    path = BATCH / "review_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(VERDICTS):
        raise AssertionError("V181 candidate set differs from the reviewed batch")
    outcomes = []
    for index, row in sorted(by_index.items()):
        verdict, evidence = VERDICTS[index]
        row["verdict"] = verdict
        row["evidence"] = evidence
        outcomes.append({
            "review_index": index, "video": row["video"], "class": row["class"],
            "track_id": row["track_id"], "frames": row["frames"],
            "verdict": verdict, "evidence": evidence,
        })
    return path, candidates, outcomes


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V182 output or staging exists; refusing to overwrite")
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError("Expected 13 source videos")
    source_integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_integrity.get("status") != "passed":
        raise AssertionError("V180 integrity audit is not passed")
    operations = build_operations()
    source_audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8"))
    expected_frames = int(source_audit["frames"])
    expected_input = int(source_audit["output_boxes"])
    if (expected_frames, expected_input) != (26667, 2163858):
        raise AssertionError(f"Unexpected V180 totals: {(expected_frames, expected_input)}")

    STAGING.mkdir()
    frames = before = after = removed = 0
    changed = set()
    try:
        for src_path in source_files:
            video = src_path.stem
            with src_path.open(encoding="utf-8") as src, (STAGING / src_path.name).open(
                "w", encoding="utf-8", newline="\n"
            ) as dst:
                for frame, line in enumerate(src):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {video}:{frame}")
                    before += len(record["detections"])
                    record, removed_now = apply_exact(record, video, frame, operations)
                    removed += removed_now
                    if removed_now:
                        changed.add((video, frame))
                    after += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        if (frames, before, removed, after, len(changed)) != (expected_frames, expected_input, 16, expected_input - 16, 16):
            raise AssertionError("V182 totals differ from the exact reviewed manifest")

        checked = checked_boxes = 0
        for src_path in source_files:
            video = src_path.stem
            with src_path.open(encoding="utf-8") as src, (STAGING / src_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    expected_record, _ = apply_exact(copy.deepcopy(json.loads(before_line)), video, frame, operations)
                    after_record = json.loads(after_line)
                    if expected_record != after_record:
                        raise AssertionError(f"Unapproved change at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after_record["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed for {video}")
        if (checked, checked_boxes) != (frames, after):
            raise AssertionError("Independent reconstruction totals differ")

        audit = {
            "status": "passed", "version": 182, "parent_version": 180,
            "videos": len(source_files), "frames": frames, "input_boxes": before,
            "output_boxes": after, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "only the 16 exact reviewed false/duplicate detections listed in the manifest were removed",
                "all 13 videos and 26,667 canonical frames were retained",
                "all other detections, IDs, classes, confidences, coordinates and metadata match V180",
                "independent reconstruction from V180 and the exact manifest passed",
            ],
        }
        (STAGING / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (STAGING / "integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

        candidate_path, candidates, outcomes = candidate_outcomes()
        decision = {
            "source_version": 180, "target_version": 182,
            "review_batch": "short_track_noise_review_v181_batch1",
            "method": "Reviewed 20 risk-ranked 1-5-box tracklets and 20 high-IoU cross-class track-pair candidates. Removed only exact fixed-background and wrong-class duplicate hypotheses confirmed by independent visual review; ambiguous candidates were held or retained.",
            "reviewed_short_tracks_count": 20,
            "reviewed_candidates": outcomes,
            "reviewed_suppressions": [row for rows in operations.values() for row in rows],
            "expected_frame_count": expected_frames,
            "expected_input_box_count": expected_input,
            "expected_removed_rows": 16,
            "expected_output_box_count": expected_input - 16,
            "expected_changed_video_frame_pairs": 16,
            "integrity_audit": audit,
        }
        STAGING.rename(OUTPUT)
        candidate_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
        (BATCH / "review_outcomes.json").write_text(json.dumps({"version": 181, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8")
        (BATCH / "review_notes.md").write_text(
            "# V181 short-track review\n\n"
            "Reviewed 20 risk-ranked 1-5-box candidates with source frames and adjacent context, plus 20 high-IoU cross-class track pairs. Removed confirmed fixed-background detections and exact wrong-class duplicates in PTIT001, HUST002, NEU003, HUCE002, HUST003 and NEU001.\n\n"
            "Ambiguous tiny, edge-clipped, parked-object, occluded or class-uncertain candidates were kept or held because a real road user could not be ruled out.\n",
            encoding="utf-8",
        )
        DECISION_FILE.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": "passed", "output": str(OUTPUT), **audit}, ensure_ascii=False, indent=2))
    except Exception:
        raise


if __name__ == "__main__":
    main()
