"""Create exact-frame nested-box decisions from the V122 cross-video review."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v122"
CANDIDATES = GAP / "nested_same_class_track_pairs_v122.json"
OUTPUT = GAP / "nested_same_class_track_pairs_v122_review_decision.json"


def ranges(*items):
    return sorted({n for item in items for n in (range(item[0], item[1] + 1) if isinstance(item, tuple) else [item])})


REVIEWED = [
    {"video": "vutm_002", "keep": 4531, "drop": 3793,
     "frames": ranges((72, 124), (126, 152), (154, 157), (159, 160), (164, 167), 182, (184, 188), (192, 193)),
     "status": "high_confidence", "case": 1,
     "reason": "Same motorcycle; smaller orange box stays on its lower body while nearby parked motorcycles remain separate."},
    {"video": "vutm_001", "keep": 75001, "drop": 66493,
     "frames": ranges((2430, 2453), (2455, 2456), 2458, (2461, 2464), 2466, (2471, 2485),
                       2490, (2505, 2507), (2520, 2525), (2533, 2542)),
     "status": "medium_high_confidence", "case": 2,
     "reason": "Same dark parked motorcycle under the umbrella in this local interval; suppress only the reviewed nested frames."},
    {"video": "vutm_002", "keep": 50659, "drop": 49837,
     "frames": ranges((1566, 1585), (1588, 1589), (1595, 1597)),
     "status": "high_confidence", "case": 4,
     "reason": "Same motorcycle; small orange crop consistently marks a left/lower portion of the larger green box."},
    {"video": "vutm_002", "keep": 29635, "drop": 19369,
     "frames": ranges((951, 968)),
     "status": "high_confidence", "case": 6,
     "reason": "Same dark parked motorcycle in the umbrella-side row; the smaller box is a duplicate crop."},
    {"video": "neu_001", "keep": 3613, "drop": 4561,
     "frames": ranges((97, 98), (102, 111), (113, 114)),
     "status": "high_confidence", "case": 8,
     "reason": "Same scooter/rider; smaller orange box is nested within the broader green box."},
    {"video": "neu_001", "keep": 8149, "drop": 14437,
     "frames": ranges((391, 400), (402, 404), 406),
     "status": "high_confidence", "case": 9,
     "reason": "Same motorcycle and rider with a white delivery bag; orange covers the rear/lower portion."},
    {"video": "vutm_001", "keep": 41731, "drop": 45397,
     "frames": ranges(1579, (1581, 1593)),
     "status": "high_confidence", "case": 11,
     "reason": "Same rear-facing motorcycle; smaller orange box is a partial crop."},
    {"video": "vutm_001", "keep": 56191, "drop": 56785,
     "frames": ranges((1978, 1991)),
     "status": "high_confidence", "case": 12,
     "reason": "Same motorcycle beside the building; orange crop remains on the same vehicle body."},
    {"video": "vutm_002", "keep": 51049, "drop": 52873,
     "frames": ranges((1648, 1661)),
     "status": "high_confidence", "case": 13,
     "reason": "Same rear-facing motorcycle and rider; smaller box covers the rear portion."},
    {"video": "hust_002", "keep": 17875, "drop": 17653,
     "frames": ranges((1625, 1634), 1636, (1638, 1639)),
     "status": "high_confidence", "case": 16,
     "reason": "Same roadside motorcycle and rider; smaller box is contained within the full-object box."},
]


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(area(inner), 1.0)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    candidates = {
        (video, row["larger_track_id"], row["smaller_track_id"]): row
        for video, items in data["videos"].items() for row in items
    }
    reviewed, planned = [], set()
    for spec in REVIEWED:
        video, keep_id, drop_id = spec["video"], spec["keep"], spec["drop"]
        key = (video, keep_id, drop_id)
        if key not in candidates:
            raise AssertionError(f"Missing reviewed candidate {key}")
        candidate = candidates[key]
        frames = spec["frames"]
        if frames != sorted(set(frames)) or not set(frames).issubset(candidate["nested_frames_list"]):
            missing = sorted(set(frames) - set(candidate["nested_frames_list"]))
            raise AssertionError(f"Invalid reviewed frames for {key}: {missing}")
        for frame in frames:
            operation = (video, frame, drop_id)
            if operation in planned:
                raise AssertionError(f"Duplicate planned removal {operation}")
            planned.add(operation)
        reviewed.append({
            "video": video, "class": candidate["class"],
            "keep_track_id": keep_id, "drop_track_id": drop_id,
            "frames": frames, "expected_nested_frames": len(frames),
            "audit_matched_frames": candidate["nested_frames"],
            "visual_review_status": spec["status"], "case_number": spec["case"],
            "reason": spec["reason"],
            "evidence": [
                "gap_redetection_review/nested_same_class_followup_v122/review_cases.json",
                "gap_redetection_review/nested_same_class_followup_v122/page_01.jpg",
                "gap_redetection_review/nested_same_class_followup_v122/page_02.jpg",
                "gap_redetection_review/nested_same_class_followup_v122/page_03.jpg",
                "gap_redetection_review/nested_same_class_followup_v122/page_04.jpg",
            ],
            "frame_rule": "Suppress only visually approved smaller boxes on the exact listed nested frames.",
        })

    frame_plans = defaultdict(list)
    for item in reviewed:
        for frame in item["frames"]:
            frame_plans[(item["video"], frame)].append(item)
    requested_frames = defaultdict(set)
    for video, frame in frame_plans:
        requested_frames[video].add(frame)
    source_records = {}
    for video, wanted in requested_frames.items():
        found = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                if frame_index in wanted:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame_index:
                        raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                    found[frame_index] = record["detections"]
        if set(found) != wanted:
            raise AssertionError(f"Missing reviewed frames in {video}")
        source_records[video] = found
    for (video, frame), specs in frame_plans.items():
        detections = source_records[video][frame]
        keep_ids = [item["keep_track_id"] for item in specs]
        drop_ids = [item["drop_track_id"] for item in specs]
        if len(set(keep_ids)) != len(keep_ids) or len(set(drop_ids)) != len(drop_ids):
            raise AssertionError(f"Overlapping or duplicate reviewed pair at {video}:{frame}")
        if set(keep_ids) & set(drop_ids):
            raise AssertionError(f"A reviewed keeper is also marked for removal at {video}:{frame}")
        for item in specs:
            keep_rows = [row for row in detections if row.get("track_id") == item["keep_track_id"]]
            drop_rows = [row for row in detections if row.get("track_id") == item["drop_track_id"]]
            if len(keep_rows) != 1 or len(drop_rows) != 1:
                raise AssertionError(f"Track multiplicity mismatch at {video}:{frame}")
            if keep_rows[0].get("class") != item["class"] or drop_rows[0].get("class") != item["class"]:
                raise AssertionError(f"Class mismatch at {video}:{frame}")
            ratio = area(keep_rows[0]["xyxy"]) / max(area(drop_rows[0]["xyxy"]), 1.0)
            if coverage(drop_rows[0]["xyxy"], keep_rows[0]["xyxy"]) < 0.90 or ratio < 1.20:
                raise AssertionError(f"Geometry changed since review at {video}:{frame}")

    remaps = []
    for item in reviewed:
        for frame in item["frames"]:
            for index, row in enumerate(source_records[item["video"]][frame]):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == item["drop_track_id"]:
                        remaps.append({
                            "video": item["video"], "frame": frame, "row_index": index,
                            "person_track_id": row.get("track_id"), "field": field,
                            "from_track_id": item["drop_track_id"], "to_track_id": item["keep_track_id"],
                        })
    remaps.sort(key=lambda row: (row["video"], row["frame"], row["row_index"], row["field"]))
    changed = len({(item["video"], frame) for item in reviewed for frame in item["frames"]})
    decision = {
        "source_version": 122, "target_version": 123,
        "reviewed_pairs": reviewed, "association_remaps": remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": changed,
        "not_applied": [
            {"video": "vutm_002", "keep_track_id": 2485, "drop_track_id": 4789,
             "reason": "Orange box isolates a separate motorcycle inside an overbroad cluster box."},
            {"video": "vutm_001", "keep_track_id": 86497, "drop_track_id": 87337,
             "reason": "Crowded parked-bike row; identity remains ambiguous."},
            {"video": "vutm_002", "keep_track_id": 30289, "drop_track_id": 27217,
             "reason": "Large box spans multiple scooters; preserve the smaller tight annotation."},
            {"video": "neu_003", "keep_track_id": 60421, "drop_track_id": 65569,
             "reason": "Distinct nearby motorcycles."},
            {"video": "vutm_002", "keep_track_id": 7789, "drop_track_id": 6523,
             "reason": "Distinct motorcycles; green box spans an adjacent scene region."},
            {"video": "vutm_002", "keep_track_id": 28669, "drop_track_id": 27217,
             "reason": "Large box spans a multi-scooter cluster; preserve smaller tight annotation."},
        ],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_pairs": len(reviewed),
        "rows_to_remove": len(planned), "changed_video_frame_pairs": changed,
        "rider_associations_to_remap": len(remaps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
