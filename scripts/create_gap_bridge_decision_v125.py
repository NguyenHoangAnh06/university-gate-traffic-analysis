"""Prepare reviewed local alternate-ID bridges for V125."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v124"
OUTPUT = GAP / "gap_bridge_decision_v125.json"

CASES = [
    {"video": "vutm_002", "class": "motorcycle", "old": 7993, "alt": 3793,
     "left": 233, "start": 234, "end": 277, "right": 278,
     "reason": "Same parked blue-seat motorcycle; alternate ID marks the same target during the old ID dropout. IDs co-occur only outside this bridge, so remap the 44 gap detections locally."},
    {"video": "vutm_001", "class": "person", "old": 126012, "alt": 127476,
     "left": 2466, "start": 2467, "end": 2502, "right": 2503,
     "reason": "Same green-shirt person seated on the same scooter; aligned boxes and endpoint co-occurrences confirm the local ID interruption."},
    {"video": "vutm_002", "class": "person", "old": 28878, "alt": 23082,
     "left": 869, "start": 870, "end": 896, "right": 897,
     "reason": "Same person/rider at the same position; alternate ID occupies the complete bridge, while full-lifetime co-occurrences require a local-only remap."},
    {"video": "neu_002", "class": "person", "old": 40566, "alt": 39846,
     "left": 636, "start": 637, "end": 660, "right": 661,
     "reason": "Likely same pedestrian by the barrier; endpoint boxes nearly coincide and alternate track follows the person through the gap."},
    {"video": "neu_003", "class": "motorcycle", "old": 46507, "alt": 46543,
     "left": 1034, "start": 1035, "end": 1071, "right": 1072,
     "reason": "Same stationary scooter by the stair/ramp and red-clothed rider; endpoint boxes and bridge detections remain on that target."},
    {"video": "hust_002", "class": "motorcycle", "old": 10441, "alt": 10111,
     "left": 1143, "start": 1144, "end": 1162, "right": 1163,
     "reason": "Same parked motorcycle; smaller alternate box remains on the same bike through the short gap and the persistent old ID resumes immediately after."},
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    operations, associations = [], []
    by_video = defaultdict(list)
    for case in CASES:
        case = dict(case)
        frames = list(range(case["start"], case["end"] + 1))
        if len(frames) != case["end"] - case["start"] + 1:
            raise AssertionError("Invalid bridge frame range")
        path = SOURCE / f"{case['video']}.jsonl"
        endpoint_seen = set()
        old_presence, alt_presence = set(), set()
        for frame_index, line in enumerate(path.open(encoding="utf-8")):
            if frame_index not in {case["left"], case["right"], *frames}:
                continue
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame_index:
                raise AssertionError(f"Noncanonical frame in {case['video']}:{frame_index}")
            rows = record["detections"]
            ids = [row.get("track_id") for row in rows if row.get("track_id") is not None]
            if len(ids) != len(set(ids)):
                raise AssertionError(f"Duplicate track ID in source at {case['video']}:{frame_index}")
            old_rows = [row for row in rows if row.get("track_id") == case["old"]]
            alt_rows = [row for row in rows if row.get("track_id") == case["alt"]]
            if old_rows:
                if len(old_rows) != 1 or old_rows[0].get("class") != case["class"]:
                    raise AssertionError(f"Unexpected old track at {case['video']}:{frame_index}")
                old_presence.add(frame_index)
            if alt_rows:
                if len(alt_rows) != 1 or alt_rows[0].get("class") != case["class"]:
                    raise AssertionError(f"Unexpected alternate track at {case['video']}:{frame_index}")
                alt_presence.add(frame_index)
            if frame_index in frames:
                if old_rows:
                    raise AssertionError(f"Old and alternate ID co-occur inside bridge at {case['video']}:{frame_index}")
                if not alt_rows:
                    raise AssertionError(f"Alternate ID is absent from reviewed bridge at {case['video']}:{frame_index}")
                for row_index, row in enumerate(rows):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        if row.get(field) == case["alt"]:
                            associations.append({
                                "video": case["video"], "frame": frame_index,
                                "row_index": row_index, "track_id": row.get("track_id"),
                                "field": field, "from_track_id": case["alt"], "to_track_id": case["old"],
                            })
            else:
                endpoint_seen.add(frame_index)
        if case["left"] not in old_presence or case["right"] not in old_presence:
            raise AssertionError(f"Old ID does not bracket bridge for {case['video']} {case['old']}/{case['alt']}")
        by_video[case["video"]].append({
            "video": case["video"], "class": case["class"],
            "from_track_id": case["alt"], "to_track_id": case["old"],
            "left_frame": case["left"], "frames": frames, "right_frame": case["right"],
            "expected_observations": len(frames),
            "visual_review_status": "high_confidence_same_object" if case["old"] != 40566 else "medium_high_confidence_same_object",
            "reason": case["reason"],
        })
    seen_ops = set()
    for case in CASES:
        for frame in range(case["start"], case["end"] + 1):
            key = (case["video"], frame, case["alt"])
            if key in seen_ops:
                raise AssertionError(f"Duplicate bridge remap operation {key}")
            seen_ops.add(key)
    decision = {
        "source_version": 124, "target_version": 125,
        "reviewed_bridges": [row for items in by_video.values() for row in items],
        "association_remaps": associations,
        "expected_remapped_observations": len(seen_ops),
        "expected_changed_video_frame_pairs": len({(video, frame) for video, frame, _ in seen_ops}),
        "not_applied": [
            {"video": "huce_002", "from_track_id": 58686, "to_track_id": 43326,
             "reason": "Different people occupy the bridge and the old ID endpoints."},
            {"video": "neu_003", "from_track_id": 94566, "to_track_id": 94446,
             "reason": "Different people on opposite sides of the sign."},
            {"video": "neu_001", "from_track_id": 99636, "to_track_id": 100830,
             "reason": "Adjacent pedestrians and possible target switch; ambiguous."},
            {"video": "huce_001", "from_track_id": 96, "to_track_id": 5922,
             "reason": "Alternate ID follows a separate pedestrian crossing the scene."},
            {"video": "vutm_001", "from_track_id": 77095, "to_track_id": 83347,
             "reason": "Crowded parked motorcycles; same-object identity is not clear."},
            {"video": "neu_002", "from_track_id": 26563, "to_track_id": 27637,
             "reason": "Edge-truncated old endpoint and intervening traffic make identity ambiguous."},
            {"video": "ptit_002", "from_track_id": 20640, "to_track_id": 20838,
             "reason": "Different people remain visible at the endpoints."},
            {"video": "huce_003", "from_track_id": 11161, "to_track_id": 12475,
             "reason": "Separate parked motorcycles on opposite sides of a white car."},
            {"video": "hust_002", "from_track_id": 2078, "to_track_id": 2972,
             "reason": "Separate foreground car and white SUV."},
            {"video": "hust_002", "from_track_id": 3798, "to_track_id": 3588,
             "reason": "Different pedestrians at the endpoints and across the bridge."},
        ],
        "evidence": ["gap_redetection_review/internal_gap_visual_review_v122_round1/summary.json",
                     "gap_redetection_review/internal_gap_visual_review_v122_round1/page_01.jpg",
                     "gap_redetection_review/internal_gap_visual_review_v122_round1/page_02.jpg",
                     "gap_redetection_review/internal_gap_visual_review_v122_round1/page_03.jpg"],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "reviewed_bridges": len(decision["reviewed_bridges"]),
        "remapped_observations": decision["expected_remapped_observations"],
        "changed_frames": decision["expected_changed_video_frame_pairs"],
        "association_remaps": len(associations),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
