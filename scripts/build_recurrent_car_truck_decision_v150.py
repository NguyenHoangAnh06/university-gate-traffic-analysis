"""Build exact V150 repairs for two visually reviewed car/truck aliases."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v149"
OUT = ROOT / "gap_redetection_review" / "car_truck_decision_v150.json"
REPAIR = "reviewed_recurrent_car_truck_merge_v150"

# video: (car ID, truck ID, keeper ID, allow selected larger box on partial occlusion)
REVIEWED = [
    ("hust_003", 920, 64, 64, None),
    ("vutm_002", 2948, 580, 2948, {2494}),
]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    remaps = []
    suppressions = []
    summaries = []
    changed = set()
    id_remaps = class_corrections = 0

    for video, car_id, truck_id, keeper_id, larger_alias_frames in REVIEWED:
        path = SOURCE / f"{video}.jsonl"
        tracks = defaultdict(dict)
        for frame, line in enumerate(path.open(encoding="utf-8")):
            record = json.loads(line)
            if int(record["canonical_frame_index"]) != frame:
                raise AssertionError(f"Noncanonical frame: {video}:{frame}")
            for row in record["detections"]:
                if row.get("track_id") in {car_id, truck_id}:
                    tracks[row["track_id"]][frame] = row
        car, truck = tracks[car_id], tracks[truck_id]
        if not car or not truck or any(r["class"] != "car" for r in car.values()):
            raise AssertionError(f"Reviewed car track is missing/changed: {video}:{car_id}")
        if any(r["class"] != "truck" for r in truck.values()):
            raise AssertionError(f"Reviewed truck track is missing/changed: {video}:{truck_id}")
        common = sorted(set(car) & set(truck))
        if len(common) < 7:
            raise AssertionError(f"Insufficient recurrent same-object evidence: {video}:{car_id}/{truck_id}")
        overlap = {f: iou(car[f]["xyxy"], truck[f]["xyxy"]) for f in common}
        min_gate = 0.60 if larger_alias_frames else 0.90
        if min(overlap.values()) < min_gate:
            raise AssertionError(f"Unreviewed low-overlap pair: {video}:{overlap}")
        if larger_alias_frames and (not larger_alias_frames.issubset(set(common))):
            raise AssertionError(f"Selected full-extent box frame is not co-present: {video}")

        loser_id = truck_id if keeper_id == car_id else car_id
        keeper_rows, loser_rows = tracks[keeper_id], tracks[loser_id]
        loser_class = "truck" if loser_id == truck_id else "car"
        for frame in common:
            if larger_alias_frames and frame in larger_alias_frames:
                # The truck box encloses the full, partly occluded white van;
                # suppress the smaller car crop and remap the larger box.
                large = truck[frame]
                small = car[frame]
                remaps.append({"video": video, "frame": frame, "from_class": "truck",
                    "to_class": "car", "from_id": truck_id, "to_id": car_id,
                    "exact_xyxy": large["xyxy"], "track_repair": REPAIR})
                suppressions.append({"video": video, "frame": frame, "class": "car",
                    "track_id": car_id, "exact_xyxy": small["xyxy"],
                    "reason": "smaller duplicate crops a partly occluded passenger van; keep the larger reviewed extent"})
                id_remaps += 1
                class_corrections += 1
            else:
                duplicate = loser_rows[frame]
                suppressions.append({"video": video, "frame": frame,
                    "class": duplicate["class"], "track_id": loser_id,
                    "exact_xyxy": duplicate["xyxy"],
                    "reason": "reviewed repeated same-vehicle class duplicate"})

        for frame, row in loser_rows.items():
            if frame in common:
                continue
            remaps.append({"video": video, "frame": frame, "from_class": row["class"],
                "to_class": "car", "from_id": loser_id, "to_id": keeper_id,
                "exact_xyxy": row["xyxy"], "track_repair": REPAIR})
            id_remaps += loser_id != keeper_id
            class_corrections += row["class"] != "car"

        for frame, row in keeper_rows.items():
            if row["class"] == "car":
                continue
            remaps.append({"video": video, "frame": frame, "from_class": row["class"],
                "to_class": "car", "from_id": keeper_id, "to_id": keeper_id,
                "exact_xyxy": row["xyxy"], "track_repair": REPAIR})
            class_corrections += 1

        summaries.append({
            "video": video, "car_track_id": car_id, "truck_track_id": truck_id,
            "keeper_track_id": keeper_id, "target_class": "car",
            "car_observations": len(car), "truck_observations": len(truck),
            "co_present_frames": common,
            "coframe_ious": {str(f): round(v, 6) for f, v in overlap.items()},
            "larger_box_override_frames": sorted(larger_alias_frames or []),
            "visual_review": "three source frames show the same passenger vehicle; truck label lacks a visible cargo body. For VUTM002 f2494, use the larger truck box because the car box covers only the visible part behind the road sign.",
        })

    changed = {(op["video"], op["frame"]) for op in remaps + suppressions}
    decision = {
        "source_version": 149, "target_version": 150,
        "method": "merge recurrent same-vehicle car/truck tracks using repeated IoU and continuous motion; choose car under the passenger-vehicle rule, retaining the longer track ID",
        "reviewed_track_pairs": summaries,
        "reviewed_class_remaps": remaps,
        "reviewed_suppressions": suppressions,
        "expected_track_id_remaps": id_remaps,
        "expected_class_and_id_corrections": class_corrections,
        "expected_removed_rows": len(suppressions),
        "expected_output_box_count": 2_164_293 - len(suppressions),
        "expected_changed_video_frame_pairs": len(changed),
        "review_summary": "HUST003 truck64/car920 are the same passenger van with 10 high-IoU co-detections. VUTM002 truck580/car2948 are the same white passenger van throughout 9 co-present frames; f2494 is partly occluded by a sign, so the larger reviewed truck box is kept under the longer car ID.",
        "held_candidates": ["other car/truck overlaps with tiny or ambiguous vehicle shape; preserve until further frame review"],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pairs": len(summaries), "id_remaps": id_remaps,
        "class_corrections": class_corrections, "removed_rows": len(suppressions),
        "output_boxes": decision["expected_output_box_count"],
        "changed_video_frame_pairs": len(changed), "decision": str(OUT)},
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
