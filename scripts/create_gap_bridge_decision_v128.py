"""Prepare independent-review-approved local gap bridges from V127."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v127"
REPORT = GAP / "long_gap_reacquisition_all_classes_v127.json"
OUTPUT = GAP / "gap_bridge_decision_v128.json"

CASES = [
    {"video": "vutm_002", "class": "motorcycle", "old": 7897, "alt": 11011,
     "left": 332, "start": 333, "end": 365, "right": 366,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same dark scooter/rider through the gap. The old box is a nested partial view in the larger alternate box on co-present frames; only bridge the gap, do not merge full lifetimes."},
    {"video": "vutm_001", "class": "person", "old": 59538, "alt": 50346,
     "left": 1173, "start": 1174, "end": 1225, "right": 1226,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same rider/person on the green scooter at a stable location; the IDs are not co-present anywhere in the video."},
    {"video": "vutm_002", "class": "person", "old": 71370, "alt": 70272,
     "left": 1990, "start": 1991, "end": 2029, "right": 2030,
     "status": "medium_high_confidence_same_object_local_bridge",
     "reason": "Same person in a white top near the left edge follows a smooth path through the gap. The IDs co-occur outside the interval, so keep the remap local."},
    {"video": "huce_003", "class": "person", "old": 38886, "alt": 40134,
     "left": 1382, "start": 1383, "end": 1414, "right": 1415,
     "status": "medium_high_confidence_same_object_local_bridge",
     "reason": "Same rider/person moves through the gap; the alternate and old boxes nearly coincide at the boundaries. IDs co-occur outside the interval, so keep the remap local."},
    {"video": "vutm_001", "class": "motorcycle", "old": 3145, "alt": 81127,
     "left": 2642, "start": 2643, "end": 2695, "right": 2696,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same white/dark scooter. Co-present boxes outside the gap are a large full-bike box and a smaller nested partial box; do not merge full lifetimes."},
    {"video": "neu_002", "class": "motorcycle", "old": 63943, "alt": 61717,
     "left": 1636, "start": 1637, "end": 1650, "right": 1651,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same gray scooter carrying two riders; both IDs overlap on that one scooter outside the gap. The neighboring red scooter is separate; keep the remap local."},
    {"video": "neu_003", "class": "motorcycle", "old": 66685, "alt": 67687,
     "left": 1498, "start": 1499, "end": 1527, "right": 1528,
     "status": "medium_high_confidence_same_object_local_bridge",
     "reason": "Same rear-facing dark scooter near the curb with smooth box and motion continuity; no co-presence found."},
    {"video": "ptit_001", "class": "car", "old": 860, "alt": 1898,
     "left": 465, "start": 466, "end": 481, "right": 482,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same small silver/white car behind the gate. Boundary boxes overlap/nest; retain the co-present rows unchanged and remap only the gap."},
]

NOT_APPLIED = [
    ("neu_002", 10836, 8178, "Two pedestrians remain separated and co-present."),
    ("huce_002", 37692, 35310, "Two people are visible at once with separated boxes."),
    ("neu_003", 44094, 46320, "Two pedestrians co-occur before and after the gap."),
    ("neu_001", 22134, 33414, "Two nearby pedestrians have distinct boxes and trajectories."),
    ("huce_001", 28374, 31656, "Both IDs are visible at different positions before the gap."),
    ("hust_001", 51132, 51486, "Different pedestrians cross near the tree/pillar; target switch risk."),
    ("neu_001", 42241, 48049, "Alternate motorcycle box is broad and overlaps another bike; IDs co-occur outside gap."),
    ("hust_003", 24168, 25728, "Two people remain separately visible with different trajectories."),
    ("hust_002", 79, 985, "Adjacent parked motorcycles co-occur with separate boxes."),
    ("huce_001", 21577, 24577, "Moving motorcycle and parked motorcycle are different targets."),
    ("ptit_002", 5328, 5496, "Person identity is ambiguous; IDs co-occur before and after gap."),
    ("ptit_001", 1758, 2256, "Separate people are co-present on their own trajectories."),
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    requested = defaultdict(set)
    for case in CASES:
        matches = [gap for gap in report["videos"][case["video"]]["same_id_long_gaps"]
                   if gap["track_id"] == case["old"]
                   and gap["left_frame"] == case["left"]
                   and gap["right_frame"] == case["right"]
                   and gap["class"] == case["class"]]
        if len(matches) != 1:
            raise AssertionError(f"Could not uniquely recover reviewed gap for {case}")
        alternatives = [alt for alt in matches[0]["same_class_alternative_ids_inside_bridge"]
                        if alt["track_id"] == case["alt"]]
        if len(alternatives) != 1:
            raise AssertionError(f"Could not uniquely recover reviewed alternate for {case}")
        case["frames"] = sorted({int(row["frame"]) for row in alternatives[0]["frames"]})
        if len(case["frames"]) != alternatives[0]["hits"]:
            raise AssertionError(f"Candidate frame list/hit count mismatch for {case}")
        if any(frame <= case["left"] or frame >= case["right"] for frame in case["frames"]):
            raise AssertionError(f"Alternate frame fell outside the reviewed gap for {case}")
        requested[case["video"]].update({case["left"], case["right"], *case["frames"]})

    rows_by_video = {}
    for video, wanted in requested.items():
        found = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame at {video}:{frame}")
                    found[frame] = record["detections"]
        if set(found) != wanted:
            raise AssertionError(f"Missing requested frames in {video}")
        rows_by_video[video] = found

    bridges, associations = [], []
    seen_operations = set()
    for case in CASES:
        video, old, alt = case["video"], case["old"], case["alt"]
        for frame in (case["left"], case["right"]):
            if not any(row.get("track_id") == old for row in rows_by_video[video][frame]):
                raise AssertionError(f"Keeper absent at boundary {video}:{frame}:{old}")
        for frame in case["frames"]:
            rows = rows_by_video[video][frame]
            old_rows = [row for row in rows if row.get("track_id") == old]
            alt_rows = [row for row in rows if row.get("track_id") == alt]
            if old_rows or len(alt_rows) != 1 or alt_rows[0].get("class") != case["class"]:
                raise AssertionError(f"Bridge conflict at {video}:{frame}:{old}/{alt}")
            key = (video, frame, alt)
            if key in seen_operations:
                raise AssertionError(f"Duplicate bridge operation {key}")
            seen_operations.add(key)
            for row_index, row in enumerate(rows):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == alt:
                        associations.append({
                            "video": video, "frame": frame, "row_index": row_index,
                            "track_id": row.get("track_id"), "field": field,
                            "from_track_id": alt, "to_track_id": old,
                        })
        bridges.append({
            "video": video, "class": case["class"],
            "from_track_id": alt, "to_track_id": old,
            "left_frame": case["left"], "frames": case["frames"], "right_frame": case["right"],
            "expected_observations": len(case["frames"]),
            "visual_review_status": case["status"], "reason": case["reason"],
        })

    associations.sort(key=lambda row: (row["video"], row["frame"], row["row_index"], row["field"]))
    changed = {(case["video"], frame) for case in CASES for frame in case["frames"]}
    decision = {
        "source_version": 127, "target_version": 128,
        "reviewed_bridges": bridges, "reviewed_suppressions": [],
        "association_remaps": associations,
        "expected_remapped_observations": len(seen_operations),
        "expected_removed_rows": 0,
        "expected_changed_video_frame_pairs": len(changed),
        "not_applied": [
            {"video": video, "from_track_id": alt, "to_track_id": old, "reason": reason}
            for video, alt, old, reason in NOT_APPLIED
        ],
        "evidence": [
            "gap_redetection_review/internal_gap_visual_review_v127_round4/summary.json",
            "gap_redetection_review/internal_gap_visual_review_v127_round4/",
        ],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_bridges": len(bridges),
        "remapped_observations": len(seen_operations), "changed_frames": len(changed),
        "association_remaps": len(associations), "not_applied": len(NOT_APPLIED),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
