"""Apply exact, visually reviewed V173 box removals to create V174."""
import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v173"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v174"
STAGING = ROOT / "botsort_by_class_60_repaired_v174.partial"
REVIEW_ROOT = ROOT / "gap_redetection_review"
BATCH = REVIEW_ROOT / "short_track_noise_review_v174_batch1"
CANDIDATES_FILE = BATCH / "review_candidates.json"
OUTCOMES_FILE = BATCH / "review_outcomes.json"
DECISION_FILE = REVIEW_ROOT / "short_track_noise_decision_v174.json"


# Exact reviewed detections to remove. Coordinates and IDs are scoped to the
# source JSONL. The source confidence is captured and checked before mutation.
SPECS = []


def add(video, frame, label, track_id, xyxy, reason):
    SPECS.append({
        "video": video, "frame": frame, "class": label,
        "track_id": track_id, "xyxy": xyxy, "reason": reason,
    })


# Short truck fragment fixed on the HUST003 gatehouse roof/panel.
for frame, xyxy in [
    (1517, [0.1, 413.8, 80.6, 460.2]),
    (1518, [0.1, 413.0, 79.1, 460.0]),
    (1519, [0.2, 413.0, 81.4, 459.0]),
    (1520, [0.1, 412.2, 81.8, 457.8]),
]:
    add("hust_003", frame, "truck", 214, xyxy,
        "The four-frame truck box stays on the same fixed gatehouse roof/panel; the crop shows no truck body, cab or wheels.")

# Short truck fragment fixed on the VUTM001 roadside refuse/cart object.
for frame, xyxy in [
    (875, [1200.0, 975.0, 1320.0, 1079.0]),
    (876, [1200.0, 979.0, 1320.0, 1079.0]),
    (877, [1202.0, 983.0, 1320.0, 1079.0]),
    (878, [1203.0, 986.5, 1321.0, 1078.0]),
]:
    add("vutm_001", frame, "truck", 238, xyxy,
        "The box remains at one roadside coordinate across four frames and covers a refuse/cart pile; no truck silhouette is visible.")

# Recurrent false vehicle classes on a fixed information panel in NEU001.
for frame, xyxy in [
    (1583, [1034.0, 575.0, 1138.0, 711.0]),
    (1584, [1032.0, 575.0, 1136.0, 711.0]),
    (1585, [1033.0, 574.0, 1135.0, 669.0]),
]:
    add("neu_001", frame, "truck", 946, xyxy,
        "Exact cross-class duplicate on a stationary information/poster panel; the corresponding bus-class rows are also false.")
for frame, xyxy in [
    (1584, [1032.0, 575.0, 1136.0, 711.0]),
    (1585, [1032.0, 574.0, 1136.0, 714.0]),
    (1586, [1032.0, 575.0, 1136.0, 735.0]),
    (1587, [1032.0, 575.0, 1136.0, 727.0]),
    (1588, [1032.0, 576.0, 1134.0, 732.0]),
]:
    add("neu_001", frame, "bus", 249, xyxy,
        "The five-frame bus hypothesis is fixed on the same information/poster panel, with no bus silhouette in the source crops.")

# Wrong-class duplicate of the continuously tracked blue bus at the frame edge.
add("neu_001", 314, "car", 698, [0.1, 461.0, 125.9, 619.0],
    "Single-frame car row exactly duplicates the continuing bus ID69 on the same blue bus; preserve bus ID69.")

# Wrong-class, untracked truck duplicates of a small continuing bus.
for frame, xyxy in [
    (1784, [188.5, 484.5, 239.8, 534.5]),
    (1785, [186.0, 487.0, 237.2, 537.0]),
]:
    add("neu_003", frame, "truck", None, xyxy,
        "Untracked truck row duplicates the same distant vehicle as bus ID81; retain bus ID81.")

# Wrong-class, untracked duplicates of the moving shuttle/bus track.
for frame, xyxy in [
    (1730, [1456.0, 397.2, 1582.0, 467.2]),
    (1732, [1490.0, 396.0, 1578.0, 464.0]),
]:
    add("hust_003", frame, "truck", None, xyxy,
        "Untracked truck row exactly duplicates bus ID111 on the moving blue shuttle; retain the bus row.")

# Cross-class duplicates of established car tracks in VUTM002.
add("vutm_002", 556, "truck", 76, [1790.0, 105.3, 1858.0, 160.2],
    "One-frame truck row exactly duplicates the red SUV tracked as car ID752; preserve car ID752.")
add("vutm_002", 2231, "car", 2540, [1528.0, 29.2, 1560.0, 60.5],
    "Single-frame car row exactly duplicates truck ID490 at the clipped top edge; preserve the 122-frame truck track.")

# Remove only the exact duplicate at f756; retain truck ID400's other rows for
# separate review because their broader identity with the shuttle is uncertain.
add("hust_002", 756, "truck", 400, [1558.0, 409.0, 1848.0, 543.0],
    "At f756 only, truck ID400 exactly duplicates the moving shuttle tracked as bus ID183; other truck ID400 frames are untouched.")


VERDICTS = {
    1: ("KEEP", "A small person-sized road user is visible near the sidewalk; one-frame duration alone is not enough to call noise."),
    2: ("KEEP", "A human-shaped road user is visible among moving traffic; retain the one-frame detection."),
    3: ("HOLD", "The motorcycle candidate is only 31 pixels in area and far away; the crop is too small to decide safely."),
    4: ("KEEP", "A small person-shaped object is visible at the image edge over two consecutive frames."),
    5: ("HOLD", "A possible person is partly lost among traffic and foliage; keep pending stronger evidence."),
    6: ("HOLD", "A person-sized shape appears beside the tree/gate in two separated observations; likely occluded, not a fixed artifact."),
    7: ("HOLD", "The night scene is strongly overexposed and the crop does not resolve the one-frame person candidate."),
    8: ("HOLD", "The low-light person box overlaps glare and traffic; there is not enough evidence to suppress it."),
    9: ("HOLD", "The tiny distant person candidate is hard to distinguish from other road users; retain it."),
    10: ("HOLD", "The night car candidate overlaps headlight glare and nearby traffic; retain pending clearer evidence."),
    11: ("HOLD", "The very small car candidate may be a real road user; the two-frame crop is inconclusive."),
    12: ("KEEP", "A real motorcycle/rider is visible in the moving traffic stream."),
    13: ("HOLD", "The person candidate is partly occluded by nearby traffic; preserve it."),
    14: ("KEEP", "A person is visible beside the gate/fence in both observations."),
    15: ("KEEP", "The box covers a rider/person overlapping a motorcycle; retain the human label."),
    16: ("HOLD", "A partial wheel/frame-like feature is clipped by the left edge and mixed with a flowerbed; class and object are uncertain."),
    17: ("HOLD", "The small bicycle candidate is blurred and partly overlapped by roadside objects; retain it."),
    18: ("CLEAR_FALSE_TRUCK_FIXED_GATEHOUSE", "Four boxes stay on the stationary white gatehouse roof/panel; source crops show no truck body, cab or wheels."),
    19: ("CLEAR_FALSE_TRUCK_FIXED_ROADSIDE_OBJECT", "Four boxes stay at the same roadside location over a stationary refuse/cart pile; no truck silhouette is visible."),
    20: ("KEEP", "The bus body is clearly visible and moves through all three observed frames."),
}


def build_operations():
    by_video = defaultdict(list)
    for spec in SPECS:
        by_video[spec["video"]].append(spec)
    operations = []
    for video, specs in by_video.items():
        wanted_frames = {int(s["frame"]) for s in specs}
        source_rows = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted_frames:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical source frame {video}:{frame}")
                    source_rows[frame] = record["detections"]
        for spec in specs:
            frame = int(spec["frame"])
            matches = [row for row in source_rows[frame]
                       if row.get("class") == spec["class"]
                       and row.get("track_id") == spec["track_id"]
                       and row.get("xyxy") == spec["xyxy"]]
            if len(matches) != 1:
                raise AssertionError(f"Expected one exact row at {video}:{frame}: {spec}; found {len(matches)}")
            row = matches[0]
            operations.append({
                "video": video, "frame": frame, "class": spec["class"],
                "track_id": spec["track_id"], "exact_xyxy": row["xyxy"],
                "exact_conf": row["conf"], "reason": spec["reason"],
            })
    identities = [(o["video"], o["frame"], o["class"], o["track_id"], tuple(o["exact_xyxy"])) for o in operations]
    if len(identities) != len(set(identities)):
        raise AssertionError("Duplicate row in reviewed removal manifest")
    return operations


def apply(record, video, frame, operations):
    detections = record["detections"]
    remove_indexes = set()
    for operation in operations.get((video, frame), []):
        matches = [i for i, row in enumerate(detections)
                   if row.get("class") == operation["class"]
                   and row.get("track_id") == operation["track_id"]
                   and row.get("xyxy") == operation["exact_xyxy"]
                   and row.get("conf") == operation["exact_conf"]]
        if len(matches) != 1:
            raise AssertionError(f"Exact source row missing/ambiguous at {video}:{frame}: {operation}")
        if matches[0] in remove_indexes:
            raise AssertionError(f"Duplicate operation at {video}:{frame}: {operation}")
        remove_indexes.add(matches[0])
    if remove_indexes:
        record["detections"] = [row for i, row in enumerate(detections) if i not in remove_indexes]
    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
    return record, len(remove_indexes)


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V174 output or staging")
    candidate_rows = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    if len(candidate_rows) != 20 or set(VERDICTS) != {int(row["review_index"]) for row in candidate_rows}:
        raise AssertionError("V174 review batch does not contain the expected 20 candidates")
    for row in candidate_rows:
        verdict, evidence = VERDICTS[int(row["review_index"])]
        row["verdict"] = verdict
        row["evidence"] = evidence
    CANDIDATES_FILE.write_text(json.dumps(candidate_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    operations_list = build_operations()
    operations = defaultdict(list)
    for operation in operations_list:
        operations[(operation["video"], int(operation["frame"]))].append(operation)
    input_audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8"))
    expected_input = int(input_audit["output_boxes"])
    expected_frames = int(input_audit["frames"])
    expected_removed = len(operations_list)
    expected_changed_pairs = len(operations)
    decision = {
        "source_version": 173,
        "target_version": 174,
        "review_batch": "short_track_noise_review_v174_batch1",
        "method": "Risk-ranked 1-5-box visual review, fixed-background inspection across neighboring frames, and source-frame cross-class duplicate review. Only exact, evidence-backed rows were removed; ambiguous candidates were retained.",
        "reviewed_short_tracks_count": 20,
        "clear_false_short_tracks": [
            {"review_index": 18, "video": "hust_003", "track_id": 214, "frames": [1517, 1518, 1519, 1520], "verdict": VERDICTS[18][0]},
            {"review_index": 19, "video": "vutm_001", "track_id": 238, "frames": [875, 876, 877, 878], "verdict": VERDICTS[19][0]},
        ],
        "reviewed_candidates": [
            {"review_index": int(row["review_index"]), "video": row["video"], "class": row["class"],
             "track_id": row["track_id"], "frames": row["frames"],
             "verdict": row["verdict"], "evidence": row["evidence"]}
            for row in candidate_rows
        ],
        "reviewed_suppressions": operations_list,
        "expected_frame_count": expected_frames,
        "expected_input_box_count": expected_input,
        "expected_removed_rows": expected_removed,
        "expected_output_box_count": expected_input - expected_removed,
        "expected_changed_video_frame_pairs": expected_changed_pairs,
    }
    DECISION_FILE.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTCOMES_FILE.write_text(json.dumps(decision["reviewed_candidates"], ensure_ascii=False, indent=2), encoding="utf-8")

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(source_files)}")
    STAGING.mkdir()
    frames = before_boxes = after_boxes = removed = 0
    changed = set()
    try:
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(
                "w", encoding="utf-8", newline="\n"
            ) as dst:
                for frame, line in enumerate(src):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {video}:{frame}")
                    before_boxes += len(record["detections"])
                    record, removed_now = apply(record, video, frame, operations)
                    removed += removed_now
                    if removed_now:
                        changed.add((video, frame))
                    after_boxes += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        expected = (expected_frames, expected_input, expected_removed,
                    expected_input - expected_removed, expected_changed_pairs)
        actual = (frames, before_boxes, removed, after_boxes, len(changed))
        if actual != expected:
            raise AssertionError(f"Unexpected V174 totals: {actual} != {expected}")

        checked = checked_boxes = 0
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before = json.loads(before_line)
                    expected_record, _ = apply(copy.deepcopy(before), video, frame, operations)
                    after = json.loads(after_line)
                    if expected_record != after:
                        raise AssertionError(f"Unapproved change at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed for {video}")
        if (checked, checked_boxes) != (frames, after_boxes):
            raise AssertionError("Independent reconstruction totals differ")

        audit = {
            "status": "passed", "version": 174, "parent_version": 173,
            "videos": len(source_files), "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "only the 24 exact reviewed detections in the decision manifest were removed",
                "all 13 videos and canonical frame mappings were retained",
                "all other detections, IDs, classes, confidences, coordinates and metadata match V173",
                "independent reconstruction from V173 and the decision manifest passed",
            ],
        }
        for name in ("audit.json", "integrity_audit.json"):
            (STAGING / name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        STAGING.replace(OUTPUT)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    except Exception:
        if STAGING.exists():
            shutil.rmtree(STAGING)
        raise


if __name__ == "__main__":
    main()
