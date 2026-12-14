"""Apply exact V176 reviewed short-track and fixed-background suppressions."""
import copy
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v175"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v176"
STAGING = ROOT / "botsort_by_class_60_repaired_v176.partial"
REVIEW_ROOT = ROOT / "gap_redetection_review"
BATCH = REVIEW_ROOT / "short_track_noise_review_v176_batch1"
CANDIDATES_FILE = BATCH / "review_candidates.json"
PANEL_MANIFEST = BATCH / "neu001_panel_false_manifest_v176.csv"
OUTCOMES_FILE = BATCH / "review_outcomes.json"
DECISION_FILE = REVIEW_ROOT / "short_track_noise_decision_v176.json"


VERDICTS = {
    1: ("HOLD", "Distant person-like shape; two frames are not enough to separate it from the road scene."),
    2: ("KEEP", "A person/rider is visible among the dense traffic; short duration alone is not noise evidence."),
    3: ("KEEP", "A real motorcycle is visible in the traffic stream."),
    4: ("HOLD", "Tiny single-frame motorcycle candidate in a sparse portrait view; retain pending clearer evidence."),
    5: ("KEEP", "Person-like target is present in the crowded intersection."),
    6: ("HOLD", "Motorcycle-like detections occur around parked bikes/roofline before and after this row; independent reviews disagree, so keep."),
    7: ("KEEP", "A person is visible beside the gate/barrier."),
    8: ("HOLD", "Small partly occluded person-like target; no safe deletion evidence."),
    9: ("HOLD", "Small motorcycle-like object by the gate; it may be parked, so retain."),
    10: ("HOLD", "Tiny car candidate in a single frame; retain pending clearer evidence."),
    11: ("KEEP", "A real car is visible in the traffic stream."),
    12: ("KEEP", "A person is visible in the crossing scene."),
    13: ("CLEAR_FALSE_MOTORCYCLE_ON_WHITE_CAR_DETAIL", "Frames 940 to 942 place the tiny motorcycle boxes on the same white SUV seam/reflection; neighboring frames show no motorcycle occupying that location. Two independent reviews confirm this exact 3-row false positive."),
    14: ("KEEP", "A real parked/ridden motorcycle is visible by the crossing."),
    15: ("KEEP", "A real standing person is visible at the roadside."),
    16: ("CLEAR_FALSE_TRUCK_FIXED_KIOSK", "The box is on the fixed blue kiosk/information panel and is part of the reviewed NEU001 panel false-positive cluster."),
    17: ("CLEAR_FALSE_BICYCLE_SIGN_ICON", "The one-frame bicycle box overlaps a fixed crossing-sign/guardhouse graphic; neighboring frames show no corresponding bicycle. Independent visual reviews confirm the exact row."),
    18: ("KEEP", "A bicycle is partly occluded by the tree; retain the real object."),
    19: ("KEEP", "A real moving van/truck is visible in both frames."),
    20: ("KEEP", "A real bus/minibus moves behind foliage across four frames."),
}


EXTRA_SPECS = [
    {
        "video": "huce_003", "frame": 940, "class": "motorcycle", "track_id": 11083,
        "xyxy": [1766.0, 802.5, 1782.0, 824.5], "conf": 0.353,
        "reason": "Confirmed exact false motorcycle detection on the white SUV seam/reflection; no motorcycle silhouette at this image location.",
    },
    {
        "video": "huce_003", "frame": 941, "class": "motorcycle", "track_id": 11083,
        "xyxy": [1768.0, 796.5, 1784.0, 824.5], "conf": 0.1884,
        "reason": "Confirmed exact false motorcycle detection on the white SUV seam/reflection; no motorcycle silhouette at this image location.",
    },
    {
        "video": "huce_003", "frame": 942, "class": "motorcycle", "track_id": 11083,
        "xyxy": [1769.0, 806.0, 1783.0, 824.0], "conf": 0.2069,
        "reason": "Confirmed exact false motorcycle detection on the white SUV seam/reflection; no motorcycle silhouette at this image location.",
    },
    {
        "video": "hust_003", "frame": 740, "class": "bicycle", "track_id": 713,
        "xyxy": [658.0, 452.5, 692.0, 480.5], "conf": 0.5273,
        "reason": "Confirmed false bicycle detection on a fixed sign/guardhouse graphic; adjacent frames show no bicycle in this position.",
    },
]


def read_panel_manifest():
    operations = []
    with PANEL_MANIFEST.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["video"] != "neu_001" or row["class"] not in {"truck", "bus"}:
                raise AssertionError(f"Unexpected row in kiosk manifest: {row}")
            frame = int(row["frame"])
            track_id = int(row["track_id"]) if row["track_id"] else None
            xyxy = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            operations.append({
                "video": "neu_001", "frame": frame, "class": row["class"],
                "track_id": track_id, "xyxy": xyxy, "conf": float(row["conf"]),
                "reason": "Conservative exact spatial/temporal whitelist of truck/bus detections on the fixed kiosk panel; disputed edge clips and other classes are excluded.",
                "panel_iou": float(row["iou_panel_roi"]),
                "panel_center": [float(row["center_x"]), float(row["center_y"])],
            })
    if len(operations) != 76:
        raise AssertionError(f"Expected 76 exact kiosk rows, found {len(operations)}")
    if len({int(row["frame"]) for row in operations}) != 74:
        raise AssertionError("Unexpected number of kiosk frame pairs")
    return operations


def source_exact_operations():
    specs = read_panel_manifest() + EXTRA_SPECS
    by_video = defaultdict(list)
    for spec in specs:
        by_video[spec["video"]].append(spec)
    operations = []
    for video, rows in by_video.items():
        wanted = {int(row["frame"]) for row in rows}
        source_rows = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical source frame {video}:{frame}")
                    source_rows[frame] = record["detections"]
        for spec in rows:
            frame = int(spec["frame"])
            matches = [row for row in source_rows[frame]
                       if row.get("class") == spec["class"]
                       and row.get("track_id") == spec["track_id"]
                       and row.get("xyxy") == spec["xyxy"]
                       and row.get("conf") == spec["conf"]]
            if len(matches) != 1:
                raise AssertionError(f"Expected one exact source row at {video}:{frame}: {spec}; found {len(matches)}")
            row = matches[0]
            operation = {
                "video": video, "frame": frame, "class": spec["class"],
                "track_id": spec["track_id"], "exact_xyxy": row["xyxy"],
                "exact_conf": row["conf"], "reason": spec["reason"],
            }
            if "panel_iou" in spec:
                operation["panel_iou"] = spec["panel_iou"]
                operation["panel_center"] = spec["panel_center"]
            operations.append(operation)
    identities = [(o["video"], o["frame"], o["class"], o["track_id"], tuple(o["exact_xyxy"])) for o in operations]
    if len(identities) != len(set(identities)):
        raise AssertionError("Duplicate row in V176 removal manifest")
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
            raise AssertionError(f"Duplicate removal at {video}:{frame}: {operation}")
        remove_indexes.add(matches[0])
    if remove_indexes:
        record["detections"] = [row for i, row in enumerate(detections) if i not in remove_indexes]
    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate track ID at {video}:{frame}")
    return record, len(remove_indexes)


def main():
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite V176 output")
    if STAGING.exists():
        allowed = {path.name for path in SOURCE.glob("*.jsonl")} | {"audit.json", "integrity_audit.json"}
        unexpected = [path.name for path in STAGING.iterdir() if path.name not in allowed or not path.is_file()]
        if unexpected:
            raise FileExistsError(f"Unexpected contents in V176 staging directory: {unexpected}")
    candidates = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(VERDICTS):
        raise AssertionError("V176 candidate set differs from the reviewed batch")
    for index, row in by_index.items():
        row["verdict"], row["evidence"] = VERDICTS[index]
    CANDIDATES_FILE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    operations_list = source_exact_operations()
    operations = defaultdict(list)
    for operation in operations_list:
        operations[(operation["video"], int(operation["frame"]))].append(operation)
    input_audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8"))
    expected_input = int(input_audit["output_boxes"])
    expected_frames = int(input_audit["frames"])
    expected_removed = len(operations_list)
    expected_changed_pairs = len(operations)
    decision = {
        "source_version": 175,
        "target_version": 176,
        "review_batch": "short_track_noise_review_v176_batch1",
        "method": "Risk-ranked visual review of 20 new 1-5-box tracklets, temporal neighboring-frame checks for sign/vehicle-like boxes, and a conservative exact kiosk whitelist. Only visually confirmed rows are suppressed; uncertain candidates are retained.",
        "reviewed_short_tracks_count": 20,
        "clear_false_short_tracks": [
            {"review_index": 13, "video": "huce_003", "track_id": 11083, "frames": [940, 941, 942], "verdict": VERDICTS[13][0]},
            {"review_index": 16, "video": "neu_001", "track_id": 298, "frames": [295, 296], "verdict": VERDICTS[16][0]},
            {"review_index": 17, "video": "hust_003", "track_id": 713, "frames": [740], "verdict": VERDICTS[17][0]},
        ],
        "reviewed_candidates": [
            {"review_index": index, "video": row["video"], "class": row["class"],
             "track_id": row["track_id"], "frames": row["frames"],
             "verdict": row["verdict"], "evidence": row["evidence"]}
            for index, row in sorted(by_index.items())
        ],
        "reviewed_suppressions": operations_list,
        "panel_roi_rule": {
            "video": "neu_001", "panel_roi_xyxy": [1024, 518, 1128, 601],
            "selection": "Conservative exact truck/bus row whitelist on the fixed blue kiosk, including 74 rows from the reviewed low-ambiguity frame groups plus the two exact duplicate-class boxes at f542 confirmed in the temporal sweep. Excludes the borderline f260/f261 clips, all truck ID322 rows, the wider f296 box over pedestrians, and all other classes.",
            "manifest_rows": 76,
            "changed_panel_frame_pairs": 74,
        },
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
    STAGING.mkdir(exist_ok=True)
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
            raise AssertionError(f"Unexpected V176 totals: {actual} != {expected}")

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
            "status": "passed", "version": 176, "parent_version": 175,
            "videos": len(source_files), "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "only the exact 80 reviewed detections in the decision manifest were removed",
                "all 13 videos and canonical frame mappings were retained",
                "all other detections, IDs, classes, confidences, coordinates and metadata match V175",
                "independent reconstruction from V175 and the decision manifest passed",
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
