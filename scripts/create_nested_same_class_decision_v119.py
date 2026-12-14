"""Create the V119 exact-frame nested-box decisions from visual review."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v118"
CANDIDATES = GAP / "nested_same_class_track_pairs_v118.json"
OUTPUT = GAP / "nested_same_class_track_pairs_v118_review_decision.json"


def ranges(*items):
    return sorted({n for item in items for n in (range(item[0], item[1] + 1) if isinstance(item, tuple) else [item])})


REVIEWED = [
    {"video": "huce_001", "keep": 949, "drop": 331, "frames": ranges((61, 64), (69, 70), (73, 81)),
     "status": "high_confidence", "case": 1, "reason": "Same moving motorcycle; orange follows the same lower/body segment."},
    {"video": "hust_001", "keep": 1808, "drop": 1814, "frames": ranges(507, (509, 517), (519, 522), (525, 526)),
     "status": "high_confidence", "case": 2, "reason": "Same small car; orange consistently covers its right/front portion."},
    {"video": "hust_001", "keep": 1250, "drop": 1154, "frames": ranges(317, (331, 340), (342, 345)),
     "status": "high_confidence", "case": 3, "reason": "Same small moving car; orange follows the right side of the green box."},
    {"video": "neu_001", "keep": 42955, "drop": 45829, "frames": ranges((1077, 1089), (1091, 1092), (1094, 1095)),
     "status": "high_confidence", "case": 4, "reason": "Same motorcycle with matching silhouette and motion."},
    {"video": "neu_001", "keep": 27415, "drop": 31141, "frames": ranges((766, 780)),
     "status": "high_confidence", "case": 6, "reason": "Same motorcycle; orange tracks its lower/front-right section."},
    {"video": "neu_001", "keep": 58729, "drop": 59923, "frames": ranges((1358, 1369), (1371, 1373)),
     "status": "high_confidence", "case": 7, "reason": "Same central motorcycle; orange is a tight lower-right crop."},
    {"video": "neu_001", "keep": 8533, "drop": 15871, "frames": ranges((439, 447), (450, 455)),
     "status": "high_confidence", "case": 8, "reason": "Same truncated motorcycle at image-left; both boxes move together."},
    {"video": "neu_002", "keep": 60361, "drop": 60193,
     "frames": [1534, 1535, 1536, 1537, 1538, 1539, 1540, 1541, 1542, 1544, 1545, 1549, 1551, 1552, 1553, 1555, 1556],
     "status": "high_confidence", "case": 9, "reason": "Same central scooter; orange is a tight crop within green."},
    {"video": "neu_002", "keep": 41239, "drop": 42097, "frames": ranges((1061, 1076)),
     "status": "high_confidence", "case": 11, "reason": "Same front-facing scooter; orange covers the same target."},
    {"video": "neu_002", "keep": 21355, "drop": 21493,
     "frames": ranges((489, 492), (505, 513), (562, 564)),
     "status": "medium_high_confidence", "case": 12, "reason": "Same scooter across occlusion; suppress only the candidate's exact nested intervals."},
    {"video": "neu_002", "keep": 48931, "drop": 47821,
     "frames": ranges(1274, 1275, (1277, 1289)),
     "status": "high_confidence", "case": 13, "reason": "Same scooter; orange remains inside the green box on the same target."},
    {"video": "neu_002", "keep": 26053, "drop": 25981,
     "frames": ranges((629, 634), (640, 648)),
     "status": "medium_high_confidence", "case": 14, "reason": "Same scooter; orange tracks the front/side within the broader rider-and-bike box."},
    {"video": "neu_003", "keep": 39049, "drop": 40465, "frames": ranges((872, 888)),
     "status": "high_confidence", "case": 15, "reason": "Same scooter; orange is a tight crop of the same body."},
    {"video": "neu_003", "keep": 58741, "drop": 57793,
     "frames": ranges((1298, 1310), (1312, 1315)),
     "status": "high_confidence", "case": 16, "reason": "Same motorcycle; four-box overlap review confirms this is distinct from the other pair in this scene."},
    {"video": "neu_003", "keep": 59209, "drop": 57733,
     "frames": ranges((1306, 1316), 1318, (1320, 1323)),
     "status": "high_confidence", "case": 17, "reason": "Same motorcycle; four-box overlap review confirms a separate target from the other pair."},
    {"video": "vutm_002", "keep": 10819, "drop": 12853,
     "frames": ranges((429, 430), (437, 446), 452, 455, (492, 493), 532),
     "status": "high_confidence", "case": 19, "reason": "Same parked scooter by the fence; target persists through the disjoint nested frames."},
    {"video": "vutm_002", "keep": 9589, "drop": 12013,
     "frames": ranges((374, 385), (387, 390)),
     "status": "high_confidence", "case": 22, "reason": "Same parked scooter under umbrella; orange is a partial crop of that bike."},
    {"video": "vutm_002", "keep": 11011, "drop": 9289, "frames": ranges((332, 346)),
     "status": "high_confidence", "case": 25, "reason": "Same dark scooter and rider; orange remains inside green over the span."},
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    candidates = {
        (video, item["larger_track_id"], item["smaller_track_id"]): item
        for video, items in data["videos"].items() for item in items
    }
    reviewed_pairs, planned = [], set()
    for spec in REVIEWED:
        video, keep_id, drop_id = spec["video"], spec["keep"], spec["drop"]
        key = (video, keep_id, drop_id)
        if key not in candidates:
            raise AssertionError(f"No candidate for {key}")
        candidate = candidates[key]
        frames = candidate["nested_frames_list"] if spec["frames"] is None else spec["frames"]
        if frames != sorted(set(frames)) or not set(frames).issubset(candidate["nested_frames_list"]):
            raise AssertionError(f"Invalid reviewed frames for {key}")
        for frame in frames:
            operation = (video, frame, drop_id)
            if operation in planned:
                raise AssertionError(f"Duplicate planned removal: {operation}")
            planned.add(operation)
        reviewed_pairs.append({
            "video": video, "class": candidate["class"],
            "keep_track_id": keep_id, "drop_track_id": drop_id,
            "frames": frames, "expected_nested_frames": len(frames),
            "audit_matched_frames": candidate["nested_frames"],
            "visual_review_status": spec["status"], "case_number": spec["case"],
            "reason": spec["reason"],
            "evidence": [
                "gap_redetection_review/nested_same_class_followup_v118/review_cases.json",
                "gap_redetection_review/nested_same_class_followup_v118/page_01.jpg",
                "gap_redetection_review/nested_same_class_followup_v118/page_02.jpg",
                "gap_redetection_review/nested_same_class_followup_v118/page_03.jpg",
                "gap_redetection_review/nested_same_class_followup_v118/page_04.jpg",
                "gap_redetection_review/nested_same_class_followup_v118/page_05.jpg",
                "gap_redetection_review/nested_same_class_followup_v118/page_06.jpg",
                "gap_redetection_review/nested_same_class_followup_v118/page_07.jpg",
            ],
            "frame_rule": "Suppress only visually approved observations that also meet the nested-box geometry threshold; preserve other observations and IDs.",
        })

    frame_records = {}
    for video in {item["video"] for item in reviewed_pairs}:
        path = SOURCE / f"{video}.jsonl"
        with path.open(encoding="utf-8") as stream:
            frame_records[video] = [json.loads(line) for line in stream]
    remaps = []
    for item in reviewed_pairs:
        for frame in item["frames"]:
            rows = frame_records[item["video"]][frame]["detections"]
            for row_index, row in enumerate(rows):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == item["drop_track_id"]:
                        remaps.append({
                            "video": item["video"], "frame": frame, "row_index": row_index,
                            "person_track_id": row.get("track_id"), "field": field,
                            "from_track_id": item["drop_track_id"], "to_track_id": item["keep_track_id"],
                        })
    remaps.sort(key=lambda row: (row["video"], row["frame"], row["row_index"], row["field"]))

    decision = {
        "source_version": 118, "target_version": 119,
        "reviewed_pairs": reviewed_pairs, "association_remaps": remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": len({(v, f) for v, f, _ in planned}),
        "not_applied": [
            {"video": "neu_001", "keep_track_id": 56, "drop_track_id": 1610, "reason": "Night-scene target correspondence remains ambiguous."},
            {"video": "neu_002", "keep_track_id": 62845, "drop_track_id": 68497, "reason": "Distinct adjacent motorcycles."},
            {"video": "vutm_001", "keep_track_id": 74371, "drop_track_id": 68371, "reason": "Distinct adjacent motorcycles."},
            {"video": "vutm_002", "keep_track_id": 21325, "drop_track_id": 22651, "reason": "Likely adjacent targets by umbrella; correspondence is uncertain."},
            {"video": "vutm_002", "keep_track_id": 61873, "drop_track_id": 56557, "reason": "Distinct motorcycles beside the building."},
            {"video": "vutm_002", "keep_track_id": 12601, "drop_track_id": 13285, "reason": "Distinct adjacent motorcycles."},
            {"video": "vutm_002", "keep_track_id": 23005, "drop_track_id": 29509, "reason": "Crowded area; orange and green likely target different motorcycles."},
        ],
    }
    if len(reviewed_pairs) != 18:
        raise AssertionError(f"Expected 18 reviewed pairs, got {len(reviewed_pairs)}")
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_pairs": len(reviewed_pairs),
        "rows_to_remove": len(planned),
        "changed_video_frame_pairs": decision["expected_changed_video_frame_pairs"],
        "rider_associations_to_remap": len(remaps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
