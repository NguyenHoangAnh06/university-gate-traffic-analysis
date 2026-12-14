"""Create the reviewed V117 exact-frame nested-box decision from the audit."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v116"
CANDIDATES = GAP / "nested_same_class_track_pairs_v116.json"
OUTPUT = GAP / "nested_same_class_track_pairs_v116_review_decision.json"

# Every pair below was judged visually to be the same vehicle with a smaller
# partial box. Where the reviewer identified only a strict subset of frames,
# list those frames explicitly; otherwise the candidate audit's exact nested
# frame list was reviewed and approved.
REVIEWED = [
    {"video": "huce_001", "keep": 7723, "drop": 8245,
     "frames": [569, 570, 572, 573, 574, 575, 576, 577, 580, 582, 583, 584, 586, 587],
     "status": "high_confidence", "case": 1,
     "reason": "Same motorcycle; the orange box follows its rear/central body inside the green box."},
    {"video": "hust_002", "keep": 20, "drop": 92,
     "frames": [20, 21, 22, 23, 25, 29, 32, 34, 35, 36, 37, 38, 39],
     "status": "high_confidence", "case": 2,
     "reason": "Same white car; the smaller box covers its windshield/roof patch."},
    {"video": "neu_001", "keep": 799, "drop": 4825,
     "frames": [105, 110, 113, 114, 115, 118, 119, 121, 122, 123, 124, 126, 127, 128],
     "status": "high_confidence", "case": 3,
     "reason": "Same moving motorcycle; other scooters pass outside the reviewed target."},
    {"video": "neu_002", "keep": 25183, "drop": 25735,
     "frames": [623, 624, 625, 628, 629, *range(631, 642), 643],
     "status": "high_confidence", "case": 5,
     "reason": "Same motorcycle; orange box stays on its body inside the green outline."},
    {"video": "neu_002", "keep": 26389, "drop": 27019,
     "frames": [*range(663, 666), *range(668, 672), *range(673, 677), 679, *range(681, 687)],
     "status": "high_confidence", "case": 6,
     "reason": "Same motorcycle; neighboring scooters are separate from this nested partial box."},
    {"video": "neu_002", "keep": 43963, "drop": 44731,
     "frames": [*range(1153, 1158), *range(1160, 1164), *range(1165, 1170), *range(1171, 1175)],
     "status": "high_confidence", "case": 7,
     "reason": "Same central motorcycle; the adjacent motorcycle remains separate."},
    {"video": "neu_002", "keep": 54013, "drop": 60031,
     "frames": [1533, 1534, 1537, 1540, 1547],
     "status": "medium_confidence", "case": 8,
     "reason": "Likely same central motorcycle; suppress only the five visually checked nested frames."},
    {"video": "neu_003", "keep": 13657, "drop": 14497,
     "frames": None, "status": "high_confidence", "case": 10,
     "reason": "Same scooter/rider; orange box stays on its rear/central section."},
    {"video": "neu_003", "keep": 73213, "drop": 73849,
     "frames": None, "status": "high_confidence", "case": 11,
     "reason": "Same scooter; orange box is a tighter crop of the same body."},
    {"video": "neu_003", "keep": 64087, "drop": 65563,
     "frames": None, "status": "medium_high_confidence", "case": 12,
     "reason": "Same approaching motorcycle/rider; orange box covers its rear/central part."},
    {"video": "vutm_001", "keep": 77959, "drop": 78895,
     "frames": None, "status": "high_confidence", "case": 15,
     "reason": "Same small motorcycle segment inside the broader green box; surrounding bikes remain distinct."},
    {"video": "vutm_001", "keep": 14503, "drop": 16423,
     "frames": None, "status": "high_confidence", "case": 17,
     "reason": "Same moving motorcycle; the orange box follows its lower/front-wheel section."},
    {"video": "vutm_001", "keep": 48133, "drop": 45397,
     "frames": [*range(1653, 1670), 1671, 1672, 1673],
     "status": "high_confidence", "case": 18,
     "reason": "Same motorcycle/rider; orange box is a consistent smaller crop."},
    {"video": "vutm_002", "keep": 59599, "drop": 62947,
     "frames": None, "status": "high_confidence", "case": 20,
     "reason": "Same rear-facing motorcycle; orange box covers a partial rear section."},
    {"video": "vutm_002", "keep": 63829, "drop": 66889,
     "frames": [*range(2003, 2022), 2023, 2024, 2025],
     "status": "high_confidence", "case": 21,
     "reason": "Same rear-facing motorcycle/rider; preserve its rider link on the keeper ID."},
    {"video": "vutm_002", "keep": 73495, "drop": 77251,
     "frames": None, "status": "high_confidence", "case": 22,
     "reason": "Same dark scooter/rider; orange box is the repeated partial detection."},
    {"video": "vutm_002", "keep": 36553, "drop": 40225,
     "frames": None, "status": "high_confidence", "case": 23,
     "reason": "Same scooter/rider; orange box marks the same bike inside green."},
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    candidate_data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    by_pair = {}
    for video, items in candidate_data["videos"].items():
        for item in items:
            key = (video, item["larger_track_id"], item["smaller_track_id"])
            by_pair[key] = item

    reviewed_pairs = []
    used = set()
    planned = set()
    for spec in REVIEWED:
        video, keep_id, drop_id = spec["video"], spec["keep"], spec["drop"]
        key = (video, keep_id, drop_id)
        if key in used or key not in by_pair:
            raise AssertionError(f"Missing or repeated candidate pair: {key}")
        used.add(key)
        candidate = by_pair[key]
        candidate_frames = candidate["nested_frames_list"]
        frames = candidate_frames if spec["frames"] is None else spec["frames"]
        if frames != sorted(set(frames)) or not set(frames).issubset(candidate_frames):
            raise AssertionError(f"Invalid reviewed frames for {key}")
        for frame in frames:
            op = (video, frame, drop_id)
            if op in planned:
                raise AssertionError(f"Duplicate planned deletion: {op}")
            planned.add(op)
        reviewed_pairs.append({
            "video": video,
            "class": candidate["class"],
            "keep_track_id": keep_id,
            "drop_track_id": drop_id,
            "frames": frames,
            "expected_nested_frames": len(frames),
            "audit_matched_frames": candidate["nested_frames"],
            "visual_review_status": spec["status"],
            "reason": spec["reason"],
            "case_number": spec["case"],
            "evidence": [
                "gap_redetection_review/nested_same_class_followup_v116/review_cases.json",
                "gap_redetection_review/nested_same_class_followup_v116/page_01.jpg",
                "gap_redetection_review/nested_same_class_followup_v116/page_02.jpg",
                "gap_redetection_review/nested_same_class_followup_v116/page_03.jpg",
                "gap_redetection_review/nested_same_class_followup_v116/page_04.jpg",
                "gap_redetection_review/nested_same_class_followup_v116/page_05.jpg",
                "gap_redetection_review/nested_same_class_followup_v116/page_06.jpg",
            ],
            "frame_rule": "Remove only visually approved observations that also pass the strict nested-box geometry threshold; preserve all other track observations.",
        })

    pair_by_video = {}
    for item in reviewed_pairs:
        pair_by_video.setdefault(item["video"], []).append(item)
    remaps = []
    for video, items in pair_by_video.items():
        frames_to_pairs = {}
        for item in items:
            for frame in item["frames"]:
                frames_to_pairs.setdefault(frame, []).append(item)
        source_path = SOURCE / f"{video}.jsonl"
        frame_records = {}
        with source_path.open(encoding="utf-8") as src:
            for frame_index, line in enumerate(src):
                if frame_index in frames_to_pairs:
                    frame_records[frame_index] = json.loads(line)
        for frame, specs in frames_to_pairs.items():
            rows = frame_records[frame]["detections"]
            for item in specs:
                drop_id, keep_id = item["drop_track_id"], item["keep_track_id"]
                for row_index, row in enumerate(rows):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        if row.get(field) == drop_id:
                            remaps.append({
                                "video": video,
                                "frame": frame,
                                "row_index": row_index,
                                "person_track_id": row.get("track_id"),
                                "field": field,
                                "from_track_id": drop_id,
                                "to_track_id": keep_id,
                            })

    decision = {
        "source_version": 116,
        "target_version": 117,
        "reviewed_pairs": reviewed_pairs,
        "association_remaps": remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": len({(v, f) for v, f, _ in planned}),
        "not_applied": [
            {"video": "neu_001", "keep_track_id": 54349, "drop_track_id": 50851,
             "reason": "Distinct adjacent motorcycles."},
            {"video": "neu_002", "keep_track_id": 62845, "drop_track_id": 67651,
             "reason": "Distinct adjacent motorcycles; green box spans both targets."},
            {"video": "vutm_001", "keep_track_id": 73, "drop_track_id": 7585,
             "reason": "Distinct adjacent scooters."},
            {"video": "vutm_001", "keep_track_id": 88261, "drop_track_id": 78349,
             "reason": "Crowded parking row; visual identity/target shift remains ambiguous."},
            {"video": "vutm_001", "keep_track_id": 73, "drop_track_id": 4969,
             "reason": "Distinct adjacent motorcycles."},
            {"video": "vutm_002", "keep_track_id": 21325, "drop_track_id": 20971,
             "reason": "Visual identity is uncertain; do not suppress on geometry alone."},
        ],
    }
    if len(reviewed_pairs) != 17 or len(planned) != 322 or len(remaps) != 35:
        raise AssertionError(
            f"Unexpected decision scope: pairs={len(reviewed_pairs)}, rows={len(planned)}, remaps={len(remaps)}"
        )
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT),
        "reviewed_pairs": len(reviewed_pairs),
        "rows_to_remove": len(planned),
        "changed_video_frame_pairs": decision["expected_changed_video_frame_pairs"],
        "rider_associations_to_remap": len(remaps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
