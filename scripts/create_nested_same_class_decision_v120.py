"""Create V120 exact-frame suppression decisions from the V119 visual review."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v119"
CANDIDATES = GAP / "nested_same_class_track_pairs_v119.json"
OUTPUT = GAP / "nested_same_class_track_pairs_v119_review_decision.json"


def ranges(*items):
    return sorted({n for item in items for n in (range(item[0], item[1] + 1) if isinstance(item, tuple) else [item])})


REVIEWED = [
    {"video": "hust_002", "keep": 3877, "drop": 2803,
     "frames": ranges((418, 422), (425, 431), (434, 435), (438, 442), (444, 445),
                       (447, 450), (454, 455), (457, 472)),
     "status": "high_confidence", "case": 1,
     "reason": "Same motorcycle; orange stays on its front/central body within green."},
    {"video": "neu_003", "keep": 12979, "drop": 13627,
     "frames": ranges((310, 317), (319, 320), (324, 330)),
     "status": "high_confidence", "case": 3,
     "reason": "Same moving motorcycle; boxes follow aligned motion and orange covers lower/rear body."},
    {"video": "vutm_001", "keep": 77095, "drop": 83347,
     "frames": ranges((2699, 2703), (2705, 2731), 2741, (2745, 2761), 2763,
                       (2767, 2787), 2792, (2798, 2799), (2801, 2826), (2845, 2854),
                       (2859, 2861), (2863, 2870)),
     "status": "high_confidence", "case": 4,
     "reason": "Same parked/partly occluded scooter; nearby parked bikes stay outside the smaller crop."},
    {"video": "vutm_001", "keep": 88993, "drop": 78349,
     "frames": ranges((2924, 2941), (2943, 2950), (2973, 2980)),
     "status": "medium_high_confidence", "case": 5,
     "reason": "Same parked motorcycle under the umbrella; target remains stable in this local interval."},
    {"video": "vutm_001", "keep": 66493, "drop": 78349,
     "frames": ranges((2551, 2554), (2562, 2573)),
     "status": "medium_high_confidence", "case": 7,
     "reason": "Same parked dark motorcycle under umbrella; partial crop stays on that target."},
    {"video": "vutm_002", "keep": 38653, "drop": 19369, "frames": None,
     "status": "high_confidence", "case": 8,
     "reason": "Same stationary scooter in the fence/umbrella cluster across the disjoint nested intervals."},
    {"video": "vutm_002", "keep": 38653, "drop": 49837,
     "frames": ranges((1526, 1539), (1542, 1545), (1560, 1563)),
     "status": "high_confidence", "case": 10,
     "reason": "Same dark parked scooter under umbrella; orange box is a partial crop."},
    {"video": "vutm_002", "keep": 75259, "drop": 73081,
     "frames": ranges((2228, 2238), (2240, 2249)),
     "status": "high_confidence", "case": 11,
     "reason": "Same central dark motorcycle; orange remains on its upper/rear section."},
]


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
            raise AssertionError(f"Missing candidate {key}")
        candidate = candidates[key]
        frames = candidate["nested_frames_list"] if spec["frames"] is None else spec["frames"]
        if frames != sorted(set(frames)) or not set(frames).issubset(candidate["nested_frames_list"]):
            raise AssertionError(f"Invalid frames for {key}")
        for frame in frames:
            operation = (video, frame, drop_id)
            if operation in planned:
                raise AssertionError(f"Duplicate planned removal: {operation}")
            planned.add(operation)
        reviewed.append({
            "video": video, "class": candidate["class"],
            "keep_track_id": keep_id, "drop_track_id": drop_id,
            "frames": frames, "expected_nested_frames": len(frames),
            "audit_matched_frames": candidate["nested_frames"],
            "visual_review_status": spec["status"], "case_number": spec["case"],
            "reason": spec["reason"],
            "evidence": [
                "gap_redetection_review/nested_same_class_followup_v119/review_cases.json",
                "gap_redetection_review/nested_same_class_followup_v119/page_01.jpg",
                "gap_redetection_review/nested_same_class_followup_v119/page_02.jpg",
                "gap_redetection_review/nested_same_class_followup_v119/page_03.jpg",
            ],
            "frame_rule": "Suppress only the visually approved nested-box observations; leave non-nested or ambiguous frames untouched.",
        })

    source_records = {}
    for video in {item["video"] for item in reviewed}:
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            source_records[video] = [json.loads(line) for line in stream]
    remaps = []
    for item in reviewed:
        for frame in item["frames"]:
            rows = source_records[item["video"]][frame]["detections"]
            for index, row in enumerate(rows):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == item["drop_track_id"]:
                        remaps.append({
                            "video": item["video"], "frame": frame, "row_index": index,
                            "person_track_id": row.get("track_id"), "field": field,
                            "from_track_id": item["drop_track_id"], "to_track_id": item["keep_track_id"],
                        })
    remaps.sort(key=lambda row: (row["video"], row["frame"], row["row_index"], row["field"]))
    decision = {
        "source_version": 119, "target_version": 120,
        "reviewed_pairs": reviewed, "association_remaps": remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": len({(video, frame) for video, frame, _ in planned}),
        "not_applied": [
            {"video": "neu_003", "keep_track_id": 21925, "drop_track_id": 23791,
             "reason": "Small box appears to switch to an adjacent motorcycle."},
            {"video": "vutm_001", "keep_track_id": 73, "drop_track_id": 19297,
             "reason": "Distinct adjacent motorcycles."},
            {"video": "vutm_002", "keep_track_id": 11011, "drop_track_id": 7897,
             "reason": "Potential target switch from adjacent scooter to central motorcycle."},
        ],
    }
    if len(reviewed) != 8:
        raise AssertionError(f"Expected 8 reviewed pairs, got {len(reviewed)}")
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_pairs": len(reviewed),
        "rows_to_remove": len(planned),
        "changed_video_frame_pairs": decision["expected_changed_video_frame_pairs"],
        "rider_associations_to_remap": len(remaps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
