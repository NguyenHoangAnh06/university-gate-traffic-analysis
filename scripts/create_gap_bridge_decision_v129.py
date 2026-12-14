"""Prepare cross-reviewed local gap bridges from the V128 review round."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v128"
REPORT = GAP / "long_gap_reacquisition_all_classes_v128.json"
OUTPUT = GAP / "gap_bridge_decision_v129.json"

CASES = [
    {"video": "neu_001", "class": "motorcycle", "old": 8731, "alt": 9001,
     "left": 286, "start": 287, "end": 302, "right": 303,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same dark motorcycle with the bright headlight through the gap; the old ID is visible immediately before and after. The pair co-occurs outside the gap on the same bike, so remap only the local fragment."},
    {"video": "neu_002", "class": "motorcycle", "old": 67, "alt": 12889,
     "left": 228, "start": 229, "end": 260, "right": 261,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same dark scooter with riders near the sign; no co-presence found. Apply only to the 28 frames with an alternate detection and do not synthesize the four missing boxes."},
    {"video": "vutm_001", "class": "person", "old": 68454, "alt": 28032,
     "left": 1353, "start": 1354, "end": 1389, "right": 1390,
     "status": "high_confidence_same_object_local_bridge",
     "reason": "Same person riding/on the scooter through the gap. At both boundaries the green and orange person boxes overlap the same person next to motorcycle ID 24691; leave those co-present rows outside the gap unchanged."},
]

NOT_APPLIED = [
    ("vutm_002", "motorcycle", 4531, 10819, "Dense parked-bike cluster; both IDs co-occur in 50 frames and may be different nearby motorcycles."),
    ("vutm_002", "person", 72414, 70272, "ID 72414 is a separate pedestrian beside rider IDs 71370/70272; co-present through most of the gap."),
    ("huce_002", "person", 63072, 69672, "Two people remain visible at separated positions around both boundaries."),
    ("neu_002", "person", 82878, 85422, "Ambiguous people in a crowded scene with extended co-presence after reacquisition."),
    ("neu_003", "person", 72012, 74004, "Two pedestrians co-occur at both ends with separated boxes."),
    ("neu_001", "person", 79266, 82284, "Two adjacent people are visible together for many frames."),
    ("huce_003", "person", 27516, 28656, "Alternate often follows another person; boxes are distinct when both IDs appear."),
    ("vutm_001", "motorcycle", 64483, 88399, "Large box covers a parked-bike cluster while alternate is a tighter nearby motorcycle."),
    ("hust_001", "person", 1578, 4452, "Adjacent pedestrians co-occur before and after the gap."),
    ("huce_001", "person", 28950, 28368, "Multiple pedestrians are visible; boxes remain offset by 25–35 pixels."),
    ("neu_003", "motorcycle", 14479, 27889, "Separate motorcycles co-occur later with non-overlapping boxes."),
    ("hust_002", "motorcycle", 8725, 6073, "Nested boxes in a parked-bike cluster; broad and tight boxes may refer to different vehicles."),
    ("ptit_001", "person", 18306, 18576, "IDs are co-present for 72 frames and often occupy distinct positions."),
    ("hust_003", "person", 24906, 23376, "Two different pedestrians are visible on opposite sides of the gate booth."),
    ("huce_002", "motorcycle", 21391, 21427, "Separate foreground and background motorcycles remain visible together."),
    ("huce_003", "motorcycle", 20797, 20629, "Foreground red scooter and background dark scooter are different objects."),
    ("ptit_002", "person", 5706, 5634, "Very small adjacent people/boxes; identity remains ambiguous."),
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    requested = defaultdict(set)
    for case in CASES:
        gaps = [gap for gap in report["videos"][case["video"]]["same_id_long_gaps"]
                if gap["track_id"] == case["old"]
                and gap["left_frame"] == case["left"]
                and gap["right_frame"] == case["right"]
                and gap["class"] == case["class"]]
        if len(gaps) != 1:
            raise AssertionError(f"Could not uniquely recover reviewed gap: {case}")
        alts = [alt for alt in gaps[0]["same_class_alternative_ids_inside_bridge"]
                if alt["track_id"] == case["alt"]]
        if len(alts) != 1:
            raise AssertionError(f"Could not uniquely recover alternate track: {case}")
        case["frames"] = sorted({int(row["frame"]) for row in alts[0]["frames"]})
        if len(case["frames"]) != alts[0]["hits"]:
            raise AssertionError(f"Alternate frame list/hit count mismatch: {case}")
        if not case["frames"] or any(frame <= case["left"] or frame >= case["right"] for frame in case["frames"]):
            raise AssertionError(f"Alternate frames escape reviewed gap: {case}")
        requested[case["video"]].update({case["left"], case["right"], *case["frames"]})

    source_rows = {}
    for video, wanted in requested.items():
        found = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {video}:{frame}")
                    found[frame] = record["detections"]
        if set(found) != wanted:
            raise AssertionError(f"Missing reviewed source frame for {video}")
        source_rows[video] = found

    bridges, associations, operations = [], [], set()
    changed = set()
    for case in CASES:
        video, old, alt = case["video"], case["old"], case["alt"]
        for frame in (case["left"], case["right"]):
            if not any(row.get("track_id") == old for row in source_rows[video][frame]):
                raise AssertionError(f"Keeper absent at boundary {video}:{frame}:{old}")
        for frame in case["frames"]:
            rows = source_rows[video][frame]
            old_rows = [row for row in rows if row.get("track_id") == old]
            alt_rows = [row for row in rows if row.get("track_id") == alt]
            if old_rows or len(alt_rows) != 1 or alt_rows[0].get("class") != case["class"]:
                raise AssertionError(f"Bridge conflict at {video}:{frame}:{old}/{alt}")
            key = (video, frame, alt)
            if key in operations:
                raise AssertionError(f"Duplicate bridge operation {key}")
            operations.add(key)
            changed.add((video, frame))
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

    associations.sort(key=lambda r: (r["video"], r["frame"], r["row_index"], r["field"]))
    decision = {
        "source_version": 128, "target_version": 129,
        "reviewed_bridges": bridges, "reviewed_suppressions": [],
        "association_remaps": associations,
        "expected_remapped_observations": len(operations),
        "expected_removed_rows": 0,
        "expected_changed_video_frame_pairs": len(changed),
        "not_applied": [
            {"video": video, "class": klass, "from_track_id": alt, "to_track_id": old, "reason": reason}
            for video, klass, alt, old, reason in NOT_APPLIED
        ],
        "evidence": [
            "gap_redetection_review/internal_gap_visual_review_v128_round5/summary.json",
            "gap_redetection_review/internal_gap_visual_review_v128_round5/",
        ],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_bridges": len(bridges),
        "remapped_observations": len(operations), "changed_frames": len(changed),
        "association_remaps": len(associations), "held_cases": len(NOT_APPLIED),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
