"""Create the reviewed V118 exact-frame nested-box decision from V117 review."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v117"
CANDIDATES = GAP / "nested_same_class_track_pairs_v117.json"
OUTPUT = GAP / "nested_same_class_track_pairs_v117_review_decision.json"


def intervals(*ranges):
    """Expand inclusive (start, end) ranges and individual frame numbers."""
    return sorted({
        value
        for item in ranges
        for value in (range(item[0], item[1] + 1) if isinstance(item, tuple) else [item])
    })


REVIEWED = [
    {"video": "huce_001", "keep": 2167, "drop": 2539, "frames": None,
     "status": "high_confidence", "case": 1,
     "reason": "Same moving motorcycle; orange box stays on its lower body within green."},
    {"video": "hust_001", "keep": 1886, "drop": 2168,
     "frames": intervals(586, (588, 596), (599, 602), (605, 609)),
     "status": "high_confidence", "case": 2,
     "reason": "Same car; orange consistently marks its right/front portion."},
    {"video": "hust_001", "keep": 1886, "drop": 1814,
     "frames": intervals((536, 539), (546, 553), (561, 566)),
     "status": "high_confidence", "case": 3,
     "reason": "Same car's earlier partial-box tracklet; suppress only the approved nested frames."},
    {"video": "hust_002", "keep": 4837, "drop": 3835,
     "frames": intervals(522, (530, 531), 534, (545, 553), 556, 565, (571, 575),
                          577, (589, 591), 596, (599, 603), (610, 611), (635, 638)),
     "status": "medium_high_confidence", "case": 4,
     "reason": "Same motorcycle; smaller box stays on its left/front section, no second target inside it."},
    {"video": "hust_002", "keep": 16525, "drop": 17935,
     "frames": intervals((1628, 1644), 1650),
     "status": "high_confidence", "case": 6,
     "reason": "Same motorcycle; orange box consistently covers its left/front half."},
    {"video": "neu_001", "keep": 42487, "drop": 43627,
     "frames": intervals((1036, 1040), (1044, 1049), (1051, 1056), (1058, 1059),
                          (1065, 1070), (1074, 1082), (1087, 1090)),
     "status": "high_confidence", "case": 7,
     "reason": "Same moving motorcycle; the boxes share its movement and silhouette."},
    {"video": "neu_001", "keep": 8149, "drop": 17341,
     "frames": [472, 473, 477, 478, 479, 480, 481, 482, 483, 484, 489, 490, 491,
                506, 507, 508, 509, 512, 513, 514, 530],
     "status": "high_confidence", "case": 9,
     "reason": "Same central motorcycle; nearby bikes move separately outside the nested crop."},
    {"video": "neu_002", "keep": 21493, "drop": 24511, "frames": None,
     "status": "high_confidence", "case": 10,
     "reason": "Same motorcycle; orange is a tighter crop of the same body."},
    {"video": "neu_002", "keep": 64027, "drop": 64015, "frames": None,
     "status": "medium_high_confidence", "case": 11,
     "reason": "Same motorcycle; broad green box includes rider/body context while orange tracks the scooter."},
    {"video": "neu_003", "keep": 56287, "drop": 57667, "frames": None,
     "status": "high_confidence", "case": 12,
     "reason": "Same scooter; orange stays inside green on the same target."},
    {"video": "neu_003", "keep": 80989, "drop": 83887, "frames": None,
     "status": "high_confidence", "case": 13,
     "reason": "Same rear/central motorcycle crop throughout the reviewed span."},
    {"video": "neu_003", "keep": 52777, "drop": 54019, "frames": None,
     "status": "high_confidence", "case": 14,
     "reason": "Same scooter/rider; orange is a tight rear/central crop."},
    {"video": "vutm_001", "keep": 62797, "drop": 58903, "frames": None,
     "status": "medium_high_confidence", "case": 16,
     "reason": "Same black scooter at left; adjacent parked motorcycles remain outside the orange crop."},
    {"video": "vutm_001", "keep": 90487, "drop": 78349, "frames": None,
     "status": "high_confidence", "case": 17,
     "reason": "Same dark scooter under umbrella in this local interval; do not merge full tracks."},
    {"video": "vutm_001", "keep": 88699, "drop": 90463,
     "frames": intervals((2985, 2993), (2995, 3004)),
     "status": "high_confidence", "case": 18,
     "reason": "Same blue-covered parked scooter by fence; orange box marks its partial body."},
    {"video": "vutm_002", "keep": 67771, "drop": 78841, "frames": None,
     "status": "high_confidence", "case": 19,
     "reason": "Same red scooter/rider; suppress only the disjoint nested frames in the audit."},
    {"video": "vutm_002", "keep": 2485, "drop": 5965, "frames": None,
     "status": "high_confidence", "case": 20,
     "reason": "Same dark parked scooter beneath umbrella among surrounding bikes."},
    {"video": "vutm_002", "keep": 16993, "drop": 16813,
     "frames": intervals((545, 547), (549, 560), (563, 564), (566, 567)),
     "status": "high_confidence", "case": 21,
     "reason": "Same rear-facing motorcycle; orange box is its repeated rear crop."},
    {"video": "vutm_002", "keep": 44683, "drop": 58717, "frames": None,
     "status": "high_confidence", "case": 22,
     "reason": "Same white scooter by fence/umbrella; other parked scooters remain distinct."},
    {"video": "vutm_002", "keep": 79987, "drop": 78361, "frames": None,
     "status": "high_confidence", "case": 23,
     "reason": "Same rear-facing motorcycle/rider; use only the audit's exact nested frames."},
    {"video": "vutm_002", "keep": 35773, "drop": 19369, "frames": None,
     "status": "high_confidence", "case": 24,
     "reason": "Same parked scooter under umbrella; remove the repeated partial crop locally."},
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    candidate_data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    by_pair = {}
    for video, items in candidate_data["videos"].items():
        for item in items:
            by_pair[(video, item["larger_track_id"], item["smaller_track_id"])] = item

    reviewed_pairs = []
    planned = set()
    for spec in REVIEWED:
        video, keep_id, drop_id = spec["video"], spec["keep"], spec["drop"]
        key = (video, keep_id, drop_id)
        if key not in by_pair:
            raise AssertionError(f"No audited candidate for {key}")
        candidate = by_pair[key]
        candidate_frames = candidate["nested_frames_list"]
        frames = candidate_frames if spec["frames"] is None else spec["frames"]
        if frames != sorted(set(frames)) or not set(frames).issubset(candidate_frames):
            raise AssertionError(f"Invalid reviewed frame list for {key}")
        for frame in frames:
            op = (video, frame, drop_id)
            if op in planned:
                raise AssertionError(f"Duplicate planned row: {op}")
            planned.add(op)
        reviewed_pairs.append({
            "video": video, "class": candidate["class"],
            "keep_track_id": keep_id, "drop_track_id": drop_id,
            "frames": frames, "expected_nested_frames": len(frames),
            "audit_matched_frames": candidate["nested_frames"],
            "visual_review_status": spec["status"],
            "reason": spec["reason"], "case_number": spec["case"],
            "evidence": [
                "gap_redetection_review/nested_same_class_followup_v117/review_cases.json",
                "gap_redetection_review/nested_same_class_followup_v117/page_01.jpg",
                "gap_redetection_review/nested_same_class_followup_v117/page_02.jpg",
                "gap_redetection_review/nested_same_class_followup_v117/page_03.jpg",
                "gap_redetection_review/nested_same_class_followup_v117/page_04.jpg",
                "gap_redetection_review/nested_same_class_followup_v117/page_05.jpg",
                "gap_redetection_review/nested_same_class_followup_v117/page_06.jpg",
            ],
            "frame_rule": "Remove only the visually approved smaller-box rows that also pass the exact geometry threshold; leave all other observations untouched.",
        })

    decisions_by_video_frame = {}
    for item in reviewed_pairs:
        for frame in item["frames"]:
            decisions_by_video_frame.setdefault((item["video"], frame), []).append(item)
    remaps = []
    cache = {}
    for (video, frame), items in decisions_by_video_frame.items():
        path = SOURCE / f"{video}.jsonl"
        if video not in cache:
            cache[video] = [json.loads(line) for line in path.open(encoding="utf-8")]
        rows = cache[video][frame]["detections"]
        for item in items:
            for row_index, row in enumerate(rows):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == item["drop_track_id"]:
                        remaps.append({
                            "video": video, "frame": frame, "row_index": row_index,
                            "person_track_id": row.get("track_id"), "field": field,
                            "from_track_id": item["drop_track_id"],
                            "to_track_id": item["keep_track_id"],
                        })
    remaps.sort(key=lambda x: (x["video"], x["frame"], x["row_index"], x["field"]))

    decision = {
        "source_version": 117, "target_version": 118,
        "reviewed_pairs": reviewed_pairs, "association_remaps": remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": len({(v, f) for v, f, _ in planned}),
        "not_applied": [
            {"video": "hust_002", "keep_track_id": 626, "drop_track_id": 1124,
             "reason": "Distinct adjacent cars."},
            {"video": "neu_001", "keep_track_id": 56, "drop_track_id": 3050,
             "reason": "Uncertain crowded night-scene car boxes; retain pending reviewer."},
            {"video": "vutm_001", "keep_track_id": 55855, "drop_track_id": 56791,
             "reason": "Ambiguous bikes/occlusion beneath umbrellas."},
        ],
    }
    if len(reviewed_pairs) != 21:
        raise AssertionError(f"Expected 21 reviewed pairs, got {len(reviewed_pairs)}")
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_pairs": len(reviewed_pairs),
        "rows_to_remove": len(planned),
        "changed_video_frame_pairs": decision["expected_changed_video_frame_pairs"],
        "rider_associations_to_remap": len(remaps),
        "per_video": {v: sum(1 for x in planned if x[0] == v) for v in sorted({x[0] for x in planned})},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
