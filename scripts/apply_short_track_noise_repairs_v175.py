"""Apply exact V175 short-track, fixed-panel and cross-class repairs."""
import copy
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v174"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v175"
STAGING = ROOT / "botsort_by_class_60_repaired_v175.partial"
REVIEW_ROOT = ROOT / "gap_redetection_review"
BATCH = REVIEW_ROOT / "short_track_noise_review_v175_batch1"
CANDIDATES_FILE = BATCH / "review_candidates.json"
PANEL_MANIFEST = BATCH / "neu001_panel_false_manifest.csv"
OUTCOMES_FILE = BATCH / "review_outcomes.json"
DECISION_FILE = REVIEW_ROOT / "short_track_noise_decision_v175.json"


VERDICTS = {
    1: ("KEEP", "A tiny motorcycle is visible in the roadway; short duration alone is not noise evidence."),
    2: ("HOLD", "A small motorcycle-like object is mixed with dense traffic; keep pending clearer evidence."),
    3: ("KEEP", "A real person/rider is visible among moving traffic."),
    4: ("KEEP", "A motorcycle/rider is visible in the traffic stream."),
    5: ("HOLD", "The small motorcycle candidate is adjacent to a bus and other road users; identity is uncertain."),
    6: ("HOLD", "A person-sized object is near the gate/post; nearby pedestrians traverse the same area and the crop does not prove a fixed-background false positive."),
    7: ("HOLD", "Night glare makes the small person candidate unclear."),
    8: ("KEEP", "The box overlaps a moving motorcycle/rider in traffic."),
    9: ("KEEP", "A distant motorcycle is visible in the road scene."),
    10: ("HOLD", "The tiny car candidate is not resolved well enough to delete."),
    11: ("HOLD", "A small car candidate is partly hidden in dense traffic; retain it."),
    12: ("KEEP", "A real motorcycle/rider is present beside the vehicle cluster."),
    13: ("CLEAR_FALSE_PERSON_PRINTED_PORTRAIT", "The person box covers a woman's printed portrait/sign detail, not a live person. Only this exact row is removed; nearby portrait-region tracklets remain held for separate review."),
    14: ("HOLD", "The narrow box is close to a pole/sign and passing traffic; no clear motorcycle silhouette is isolated."),
    15: ("KEEP", "A person is visible beside the roadway and nearby vehicles."),
    16: ("CLEAR_WRONG_CLASS_DUPLICATE_OF_MOTORCYCLE", "At VUTM002 f1760 the one-frame bicycle row duplicates motorcycle ID54853 at IoU≈0.974; the continuing motorcycle track is retained."),
    17: ("KEEP", "The box covers a parked bicycle/object beside the building entrance."),
    18: ("CLEAR_FALSE_TRUCK_FIXED_KIOSK_CLUSTER", "The exact panel manifest shows truck/bus detections centered on the same fixed kiosk/information panel across 152 frame pairs. Two independent reviews confirmed no truck or bus silhouette. The filter excludes real car ID56, truck ID322, low-overlap edge clips and all other classes."),
    19: ("HOLD", "The box covers the top/sign area of a real red truck at the frame edge; the vehicle is present but localization is incomplete."),
    20: ("KEEP", "Bus ID111 is a real bus/shuttle behind the fence; the box changes as it moves. Duplicate truck hypotheses were removed separately."),
}


EXTRA_SPECS = [
    {
        "video": "huce_003", "frame": 1274, "class": "person", "track_id": 37284,
        "xyxy": [1712.0, 623.0, 1764.0, 712.0], "conf": 0.3389,
        "reason": "The person box covers a woman's printed portrait/sign detail; no live person is present in this exact box.",
    },
    {
        "video": "vutm_002", "frame": 1760, "class": "bicycle", "track_id": 2579,
        "xyxy": [1564.0, 248.2, 1588.0, 286.2], "conf": 0.5449,
        "reason": "One-frame bicycle duplicate of motorcycle ID54853 (IoU≈0.974); keep the continuing motorcycle row.",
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
                "reason": "Two independent source-frame reviews confirm a fixed kiosk-panel false vehicle hypothesis. Exact whitelist uses the kiosk ROI and excludes car ID56, truck ID322, edge clips and other classes.",
                "panel_iou": float(row["iou_panel_roi"]),
                "panel_center": [float(row["center_x"]), float(row["center_y"])],
            })
    if len(operations) != 164:
        raise AssertionError(f"Expected 164 exact kiosk rows, found {len(operations)}")
    if len({int(row["frame"]) for row in operations}) != 152:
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
        raise AssertionError("Duplicate row in V175 removal manifest")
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
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("Refusing to overwrite V175 output or staging")
    candidates = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(VERDICTS):
        raise AssertionError("V175 candidate set differs from the reviewed batch")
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
        "source_version": 174,
        "target_version": 175,
        "review_batch": "short_track_noise_review_v175_batch1",
        "method": "Risk-ranked 1–5-box visual review, exact cross-class duplicate scan, and a two-reviewer fixed-panel temporal ROI whitelist. All edits are exact row suppressions; uncertain cases are retained.",
        "reviewed_short_tracks_count": 20,
        "clear_false_short_tracks": [
            {"review_index": 13, "video": "huce_003", "track_id": 37284, "frames": [1274], "verdict": VERDICTS[13][0]},
            {"review_index": 18, "video": "neu_001", "track_id": 388, "frames": [442, 443, 444, 445], "verdict": VERDICTS[18][0]},
        ],
        "reviewed_candidates": [
            {"review_index": index, "video": row["video"], "class": row["class"],
             "track_id": row["track_id"], "frames": row["frames"],
             "verdict": row["verdict"], "evidence": row["evidence"]}
            for index, row in sorted(by_index.items())
        ],
        "reviewed_suppressions": operations_list,
        "panel_roi_rule": {
            "video": "neu_001", "frame_range": [303, 543],
            "classes": ["truck", "bus"], "panel_roi_xyxy": [1024, 518, 1128, 601],
            "selection": "exact two-reviewer whitelist of rows centered on or IoU >= 0.40 with the fixed kiosk panel; excludes car ID56, truck ID322, low-overlap edge clips, and all non-truck/bus rows",
            "manifest_rows": 164,
            "changed_panel_frame_pairs": 152,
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
            raise AssertionError(f"Unexpected V175 totals: {actual} != {expected}")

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
            "status": "passed", "version": 175, "parent_version": 174,
            "videos": len(source_files), "frames": frames, "input_boxes": before_boxes,
            "output_boxes": after_boxes, "removed_boxes": removed,
            "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name,
            "checks": [
                "only the exact 166 reviewed detections in the decision manifest were removed",
                "all 13 videos and canonical frame mappings were retained",
                "all other detections, IDs, classes, confidences, coordinates and metadata match V174",
                "independent reconstruction from V174 and the decision manifest passed",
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
