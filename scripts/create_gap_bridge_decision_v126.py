"""Prepare reviewed bridge-only ID fixes from the V125 second review round."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v125"
OUTPUT = GAP / "gap_bridge_decision_v126.json"

CASES = [
    {"video": "vutm_002", "class": "motorcycle", "old": 55327, "alt": 55801,
     "left": 1761, "start": 1762, "end": 1803, "right": 1804,
     "reason": "Same parked blue-seat motorcycle; alternate ID tracks the same vehicle only while the old ID is missing."},
    {"video": "vutm_001", "class": "person", "old": 18072, "alt": 21438,
     "left": 467, "start": 468, "end": 510, "right": 511,
     "reason": "Same person beside/on the same scooter; bridge aligns with both endpoints. IDs co-occur outside this local interval, so do not merge full lifetimes."},
    {"video": "neu_003", "class": "person", "old": 37680, "alt": 38016,
     "left": 668, "start": 669, "end": 714, "right": 715,
     "reason": "Same moving pedestrian; alternate walks from the old ID's pre-gap position to its post-gap position."},
    {"video": "huce_002", "class": "person", "old": 43800, "alt": 41430,
     "left": 904, "start": 905, "end": 940, "right": 941,
     "reason": "Same man in a white shirt among parked bikes; alternate follows him through moderate occlusion."},
    {"video": "vutm_002", "class": "person", "old": 77160, "alt": 88062,
     "left": 2280, "start": 2281, "end": 2306, "right": 2307,
     "reason": "Same person in a green top beside the red wall; IDs overlap on the target at both endpoints."},
    {"video": "hust_002", "class": "motorcycle", "old": 11323, "alt": 10441,
     "left": 1148, "start": 1149, "end": 1165, "right": 1166,
     "reason": "Same stationary motorcycle under the awning; ID 10441 covers it throughout the ID 11323 dropout. On frames 1163–1165 the overlapping partial ID 10111 is removed so the remapped 11323 frame has only one box for this motorcycle."},
    {"video": "huce_001", "class": "motorcycle", "old": 5539, "alt": 5059,
     "left": 439, "start": 440, "end": 455, "right": 456,
     "reason": "Same rear-facing motorcycle moving upward/out of frame; alternate remains on the same vehicle during the old ID gap."},
    {"video": "ptit_002", "class": "car", "old": 1400, "alt": 1442,
     "left": 526, "start": 527, "end": 540, "right": 541,
     "reason": "Same distant car under the overpass; alternate follows its slight movement through the gap."},
    {"video": "hust_001", "class": "car", "old": 146, "alt": 9,
     "left": 47, "start": 48, "end": 60, "right": 61,
     "reason": "Same stationary vehicle; old and alternate boxes stay on the same vehicle across the short gap."},
    {"video": "ptit_001", "class": "person", "old": 1548, "alt": 2256,
     "left": 204, "start": 205, "end": 219, "right": 220,
     "reason": "Same small background pedestrian; old and alternate overlap at both endpoints and the alternate remains on that person through the gap."},
]

SUPPRESSIONS = [
    {"video": "hust_002", "class": "motorcycle", "keep": 10441, "drop": 10111,
     "frames": [1163, 1164, 1165],
     "reason": "Same parked motorcycle; on these three co-present frames the 10111 box is a small nested partial duplicate of the larger 10441 detection. Remove it before 10441 is locally remapped to 11323."},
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
    operations, associations = [], []
    requested = defaultdict(set)
    for case in CASES:
        frames = list(range(case["start"], case["end"] + 1))
        if len(frames) != case["end"] - case["start"] + 1:
            raise AssertionError("Invalid bridge range")
        requested[case["video"]].update({case["left"], case["right"], *frames})
    for spec in SUPPRESSIONS:
        requested[spec["video"]].update(spec["frames"])

    source_rows = {}
    for video, wanted in requested.items():
        found = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                if frame_index not in wanted:
                    continue
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame in {video}:{frame_index}")
                found[frame_index] = record["detections"]
        if set(found) != wanted:
            raise AssertionError(f"Missing requested frames in {video}")
        source_rows[video] = found

    planned = set()
    for case in CASES:
        frames = list(range(case["start"], case["end"] + 1))
        for frame in (case["left"], case["right"]):
            if not any(row.get("track_id") == case["old"] for row in source_rows[case["video"]][frame]):
                raise AssertionError(f"Old ID missing at bridge endpoint {case['video']}:{frame}")
        for frame in frames:
            detections = source_rows[case["video"]][frame]
            old_rows = [row for row in detections if row.get("track_id") == case["old"]]
            alt_rows = [row for row in detections if row.get("track_id") == case["alt"]]
            if old_rows or len(alt_rows) != 1 or alt_rows[0].get("class") != case["class"]:
                raise AssertionError(f"Bridge IDs/classes conflict at {case['video']}:{frame}")
            key = (case["video"], frame, case["alt"])
            if key in planned:
                raise AssertionError(f"Duplicate bridge remap operation {key}")
            planned.add(key)
            for row_index, row in enumerate(detections):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == case["alt"]:
                        associations.append({
                            "video": case["video"], "frame": frame, "row_index": row_index,
                            "track_id": row.get("track_id"), "field": field,
                            "from_track_id": case["alt"], "to_track_id": case["old"],
                        })
        operations.append({
            "video": case["video"], "class": case["class"],
            "from_track_id": case["alt"], "to_track_id": case["old"],
            "left_frame": case["left"], "frames": frames, "right_frame": case["right"],
            "expected_observations": len(frames),
            "visual_review_status": "medium_high_confidence_same_object" if case["video"] == "huce_002" else "high_confidence_same_object",
            "reason": case["reason"],
        })

    suppressions = []
    suppression_keys = set()
    for spec in SUPPRESSIONS:
        frames = sorted(set(spec["frames"]))
        for frame in frames:
            key = (spec["video"], frame, spec["drop"])
            if key in planned or key in suppression_keys:
                raise AssertionError(f"Conflicting bridge/suppression operation {key}")
            suppression_keys.add(key)
            rows = source_rows[spec["video"]][frame]
            keep = [row for row in rows if row.get("track_id") == spec["keep"]]
            drop = [row for row in rows if row.get("track_id") == spec["drop"]]
            if len(keep) != 1 or len(drop) != 1:
                raise AssertionError(f"Suppression pair missing at {spec['video']}:{frame}")
            if keep[0].get("class") != spec["class"] or drop[0].get("class") != spec["class"]:
                raise AssertionError(f"Suppression class mismatch at {spec['video']}:{frame}")
            ratio = area(keep[0]["xyxy"]) / max(area(drop[0]["xyxy"]), 1.0)
            if coverage(drop[0]["xyxy"], keep[0]["xyxy"]) < 0.90 or ratio < 1.20:
                raise AssertionError(f"Suppression geometry mismatch at {spec['video']}:{frame}")
            for row_index, row in enumerate(rows):
                for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                    if row.get(field) == spec["drop"]:
                        final_keeper = next((
                            case["old"] for case in CASES
                            if case["video"] == spec["video"]
                            and case["alt"] == spec["keep"]
                            and case["start"] <= frame <= case["end"]
                        ), spec["keep"])
                        associations.append({
                            "video": spec["video"], "frame": frame, "row_index": row_index,
                            "track_id": row.get("track_id"), "field": field,
                            "from_track_id": spec["drop"], "to_track_id": final_keeper,
                        })
        suppressions.append({
            "video": spec["video"], "class": spec["class"],
            "keep_track_id": spec["keep"], "drop_track_id": spec["drop"],
            "frames": frames, "expected_removed_rows": len(frames),
            "visual_review_status": "high_confidence_same_object",
            "reason": spec["reason"],
            "evidence": ["gap_redetection_review/internal_gap_visual_review_v125_round2/page_04.jpg",
                         "gap_redetection_review/nested_same_class_track_pairs_v125.json"],
        })

    associations.sort(key=lambda row: (row["video"], row["frame"], row["row_index"], row["field"]))
    changed_frames = len(
        {(case["video"], frame) for case in CASES for frame in range(case["start"], case["end"] + 1)}
        | {(spec["video"], frame) for spec in SUPPRESSIONS for frame in spec["frames"]}
    )
    decision = {
        "source_version": 125, "target_version": 126,
        "reviewed_bridges": operations,
        "reviewed_suppressions": suppressions,
        "association_remaps": associations,
        "expected_remapped_observations": len(planned),
        "expected_removed_rows": len(suppression_keys),
        "expected_changed_video_frame_pairs": changed_frames,
        "not_applied": [
            {"video": "neu_001", "from_track_id": 43938, "to_track_id": 82716,
             "reason": "Different pedestrians at reacquisition."},
            {"video": "neu_002", "from_track_id": 82578, "to_track_id": 82506,
             "reason": "Central pedestrian may be a different person; ambiguous."},
            {"video": "huce_003", "from_track_id": 21342, "to_track_id": 21432,
             "reason": "Target changes across the bridge."},
            {"video": "vutm_001", "from_track_id": 75001, "to_track_id": 66493,
             "reason": "Adjacent parked motorcycles co-occur with offset boxes."},
            {"video": "huce_001", "from_track_id": 29700, "to_track_id": 30678,
             "reason": "Nearby people and possible target switch."},
            {"video": "hust_001", "from_track_id": 53796, "to_track_id": 59718,
             "reason": "Two people co-occur with consistently offset boxes."},
            {"video": "neu_001", "from_track_id": 51115, "to_track_id": 48721,
             "reason": "Adjacent motorcycles co-occur and separate after the gap."},
            {"video": "neu_003", "from_track_id": 18535, "to_track_id": 19837,
             "reason": "Separate motorcycles co-occur before and after the bridge."},
            {"video": "huce_003", "from_track_id": 12019, "to_track_id": 12475,
             "reason": "Different motorcycles remain visible simultaneously."},
            {"video": "neu_002", "from_track_id": 26005, "to_track_id": 26857,
             "reason": "Reviewer opinions conflicted; leave unchanged pending stronger evidence."},
        ],
        "evidence": ["long_gap_reacquisition_all_classes_v125.json",
                     "gap_redetection_review/internal_gap_visual_review_v125_round2/"],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_bridges": len(operations),
        "remapped_observations": len(planned), "small_partial_rows_removed": len(suppression_keys),
        "changed_frames": changed_frames, "association_remaps": len(associations),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
