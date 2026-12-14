"""Create V121 decisions from the V120 visual follow-up review."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v120"
CANDIDATES = GAP / "nested_same_class_track_pairs_v120.json"
OUTPUT = GAP / "nested_same_class_track_pairs_v120_review_decision.json"


def ranges(*items):
    return sorted({n for item in items for n in (range(item[0], item[1] + 1) if isinstance(item, tuple) else [item])})


REVIEWED = [
    {"video": "vutm_001", "keep": 80359, "drop": 78349,
     "frames": ranges(2592, (2595, 2613), (2635, 2640), (2642, 2652), 2657, (2663, 2675)),
     "status": "high_confidence", "case": 1,
     "reason": "Same parked motorcycle under the umbrella; small green box is a partial duplicate."},
    {"video": "vutm_001", "keep": 77095, "drop": 88927,
     "frames": ranges((2921, 2940), 2946),
     "status": "medium_high_confidence", "case": 5,
     "reason": "Same parked motorcycle; orange crop stays on the target in the approved frames."},
    {"video": "vutm_001", "keep": 77095, "drop": 80479,
     "frames": ranges(2595, (2598, 2602), (2610, 2619), (2627, 2631)),
     "status": "high_confidence", "case": 6,
     "reason": "Same lower white scooter; the two reviewed pairs refer to separate motorcycles."},
    {"video": "vutm_002", "keep": 4897, "drop": 8005,
     "frames": ranges(243, 244, (246, 280), (284, 289)),
     "status": "high_confidence", "case": 7,
     "reason": "Same parked motorcycle; partial box follows the same bike with short gaps preserved."},
    {"video": "vutm_002", "keep": 75259, "drop": 73105,
     "frames": ranges((2230, 2239), (2243, 2249)),
     "status": "high_confidence", "case": 11,
     "reason": "Same central motorcycle; orange crop remains on the same target."},
    {"video": "vutm_001", "keep": 84157, "drop": 78349,
     "frames": ranges(2729, (2730, 2731), (2741, 2756), 2758, 2762, (2767, 2786), 2788,
                       (2792, 2804), 2808, (2811, 2819), (2821, 2824), 2827, 2828,
                       2836, 2837, (2839, 2842), (2844, 2856), (2858, 2877), 2883, 2884, 2886),
     "status": "high_confidence", "case": 12,
     "reason": "Same stationary motorcycle; larger track 84157 and smaller partial track 78349 overlap on the target."},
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
        frames = spec["frames"]
        if frames != sorted(set(frames)) or not set(frames).issubset(candidate["nested_frames_list"]):
            missing = sorted(set(frames) - set(candidate["nested_frames_list"]))
            raise AssertionError(f"Invalid reviewed frames for {key}: {missing}")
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
                "gap_redetection_review/nested_same_class_followup_v120/review_cases.json",
                "gap_redetection_review/nested_same_class_followup_v120/page_01.jpg",
                "gap_redetection_review/nested_same_class_followup_v120/page_02.jpg",
                "gap_redetection_review/nested_same_class_followup_v120/page_03.jpg",
                "gap_redetection_review/vutm001_large_id_chain_v120/track_id_chain.jpg",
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
    changed_frame_pairs = len({(video, frame) for video, frame, _ in planned})
    decision = {
        "source_version": 120, "target_version": 121,
        "reviewed_pairs": reviewed, "association_remaps": remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": changed_frame_pairs,
        "not_applied": [
            {"video": "vutm_001", "keep_track_id": 67459, "drop_track_id": 63553,
             "reason": "Distinct parked motorcycles."},
            {"video": "vutm_001", "keep_track_id": 72343, "drop_track_id": 66493,
             "reason": "Target identity remains ambiguous."},
            {"video": "vutm_001", "keep_track_id": 86821, "drop_track_id": 65947,
             "reason": "Possible adjacent motorcycle; visual evidence is insufficient."},
            {"video": "vutm_002", "keep_track_id": 4765, "drop_track_id": 3541,
             "reason": "Distinct or ambiguous parked motorcycles."},
            {"video": "vutm_002", "keep_track_id": 1525, "drop_track_id": 54421,
             "reason": "Target identity remains ambiguous."},
            {"video": "vutm_002", "keep_track_id": 1861, "drop_track_id": 60775,
             "reason": "Distinct parked motorcycles."},
        ],
    }
    if len(reviewed) != 6:
        raise AssertionError(f"Expected 6 reviewed pairs, got {len(reviewed)}")
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_pairs": len(reviewed),
        "rows_to_remove": len(planned), "changed_video_frame_pairs": changed_frame_pairs,
        "rider_associations_to_remap": len(remaps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
