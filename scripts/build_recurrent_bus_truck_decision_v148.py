"""Build exact V148 repairs for visually reviewed bus/truck aliases."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v147"
OUT = ROOT / "gap_redetection_review" / "class_confusion_decision_v148.json"
REPAIR = "reviewed_recurrent_bus_truck_merge_v148"

# video: (bus ID, truck ID, canonical ID, canonical class)
REVIEWED_PAIRS = {
    "hust_002": [(123, 340, 123, "bus"), (111, 310, 310, "bus"), (171, 394, 394, "bus")],
    "neu_001": [(297, 1150, 297, "bus")],
    "vutm_002": [(21, 52, 52, "bus")],
    "huce_002": [(45, 208, 45, "bus")],
    "ptit_001": [(15, 112, 15, "bus"), (9, 106, 106, "bus")],
    "hust_003": [(153, 298, 153, "bus")],
    "ptit_002": [(111, 568, 111, "bus")],
}
# Both tracks persist on a fixed advertising/sign structure in NEU001.
STATIC_FALSE_TRACKS = {"neu_001": {267, 988}}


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
    if len(list(SOURCE.glob("*.jsonl"))) != 13:
        raise AssertionError("V147 must contain exactly 13 video files")

    operations = defaultdict(dict)
    pair_summaries = []
    suppression_count = remap_count = correction_count = 0
    for video, specs in REVIEWED_PAIRS.items():
        path = SOURCE / f"{video}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        tracks = defaultdict(dict)
        for frame, line in enumerate(path.open(encoding="utf-8")):
            record = json.loads(line)
            if int(record["canonical_frame_index"]) != frame:
                raise AssertionError(f"Noncanonical frame: {video}:{frame}")
            for row in record["detections"]:
                tid = row.get("track_id")
                if tid is not None:
                    tracks[tid][frame] = row

        for bus_id, truck_id, keeper_id, target_class in specs:
            if keeper_id not in (bus_id, truck_id) or target_class != "bus":
                raise AssertionError(f"Invalid reviewed keeper: {video}:{bus_id}/{truck_id}")
            if not tracks[bus_id] or not tracks[truck_id]:
                raise AssertionError(f"Reviewed track missing: {video}:{bus_id}/{truck_id}")
            bus_rows, truck_rows = tracks[bus_id], tracks[truck_id]
            if any(row["class"] != "bus" for row in bus_rows.values()):
                raise AssertionError(f"Bus track changes class: {video}:{bus_id}")
            if any(row["class"] != "truck" for row in truck_rows.values()):
                raise AssertionError(f"Truck track changes class: {video}:{truck_id}")
            common = sorted(set(bus_rows) & set(truck_rows))
            if len(common) < 2:
                raise AssertionError(f"Pair is no longer a recurrent alias: {video}:{bus_id}/{truck_id}")
            overlaps = [iou(bus_rows[f]["xyxy"], truck_rows[f]["xyxy"]) for f in common]
            if min(overlaps) < 0.90:
                raise AssertionError(f"Reviewed same-vehicle pair has a low-IoU coframe: {video}:{bus_id}/{truck_id}")

            loser_id = truck_id if keeper_id == bus_id else bus_id
            loser_rows = tracks[loser_id]
            keeper_rows = tracks[keeper_id]
            overlap_set = set(common)
            operations_by_frame = operations[video]

            for frame in common:
                loser = loser_rows[frame]
                key = (loser_id, loser["class"], tuple(loser["xyxy"]))
                if key in operations_by_frame.setdefault(frame, {}):
                    raise AssertionError(f"Conflicting row action at {video}:{frame}:{loser_id}")
                operations_by_frame[frame][key] = {"kind": "suppress", "row": loser}
                suppression_count += 1

            for frame, row in loser_rows.items():
                if frame in overlap_set:
                    continue
                keeper = keeper_rows.get(frame)
                if keeper is not None:
                    raise AssertionError(f"Unexpected co-present keeper outside reviewed overlap at {video}:{frame}")
                key = (loser_id, row["class"], tuple(row["xyxy"]))
                if key in operations_by_frame.setdefault(frame, {}):
                    raise AssertionError(f"Conflicting row action at {video}:{frame}:{loser_id}")
                operations_by_frame[frame][key] = {
                    "kind": "remap", "row": row, "to_id": keeper_id,
                    "to_class": target_class, "track_repair": REPAIR,
                }
                remap_count += 1
                correction_count += row["class"] != target_class

            for frame, row in keeper_rows.items():
                if row["class"] == target_class:
                    continue
                key = (keeper_id, row["class"], tuple(row["xyxy"]))
                if key in operations_by_frame.setdefault(frame, {}):
                    raise AssertionError(f"Conflicting keeper correction at {video}:{frame}:{keeper_id}")
                operations_by_frame[frame][key] = {
                    "kind": "remap", "row": row, "to_id": keeper_id,
                    "to_class": target_class, "track_repair": REPAIR,
                }
                correction_count += 1

            pair_summaries.append({
                "video": video, "bus_track_id": bus_id, "truck_track_id": truck_id,
                "keeper_track_id": keeper_id, "target_class": target_class,
                "bus_observations": len(bus_rows), "truck_observations": len(truck_rows),
                "co_present_frames": common, "min_coframe_iou": round(min(overlaps), 6),
                "median_coframe_iou": round(sorted(overlaps)[len(overlaps)//2], 6),
                "visual_review": "same passenger vehicle in source-frame 3-point sequence; repeated duplicate-class boxes",
            })

    for video, ids in STATIC_FALSE_TRACKS.items():
        path = SOURCE / f"{video}.jsonl"
        found = defaultdict(list)
        for frame, line in enumerate(path.open(encoding="utf-8")):
            record = json.loads(line)
            for row in record["detections"]:
                if row.get("track_id") in ids:
                    found[row["track_id"]].append((frame, row))
        if set(found) != ids:
            raise AssertionError(f"Static false tracks missing/changed in {video}: {set(found)}")
        all_boxes = []
        for tid, rows in found.items():
            if len(rows) < 5:
                raise AssertionError(f"Stationary track evidence too short: {video}:{tid}")
            for frame, row in rows:
                all_boxes.append(row["xyxy"])
                key = (tid, row["class"], tuple(row["xyxy"]))
                slot = operations[video].setdefault(frame, {})
                if key in slot:
                    raise AssertionError(f"Static suppression conflicts with another operation: {video}:{frame}")
                slot[key] = {"kind": "suppress", "row": row}
                suppression_count += 1
        centers = [((b[0]+b[2])/2, (b[1]+b[3])/2) for b in all_boxes]
        median_center = (median(p[0] for p in centers), median(p[1] for p in centers))
        drift = max(((p[0]-median_center[0])**2 + (p[1]-median_center[1])**2)**0.5 for p in centers)
        if drift > 28:
            raise AssertionError(f"Static sign tracks drift too far to remove as fixed-object aliases: {drift}")

    remaps = []
    suppressions = []
    changed = set()
    for video, frames in operations.items():
        for frame, rows in frames.items():
            changed.add((video, frame))
            for (track_id, label, box), action in rows.items():
                if action["kind"] == "suppress":
                    suppressions.append({"video": video, "frame": frame, "class": label,
                                         "track_id": track_id, "exact_xyxy": list(box),
                                         "reason": "reviewed recurrent duplicate track or fixed-sign false positive"})
                else:
                    row = action["row"]
                    remaps.append({"video": video, "frame": frame, "from_class": label,
                                   "to_class": action["to_class"], "from_id": track_id,
                                   "to_id": action["to_id"], "exact_xyxy": row["xyxy"],
                                   "track_repair": action["track_repair"]})

    expected_output = 2_164_348 - suppression_count
    decision = {
        "source_version": 147, "target_version": 148,
        "method": "merge visually reviewed recurrent bus/truck predictions for the same passenger vehicle; remove exact duplicate coframe boxes; remove reviewed fixed sign aliases",
        "reviewed_track_pairs": pair_summaries,
        "reviewed_static_false_tracks": [{"video": v, "track_ids": sorted(ids),
            "reason": "low-confidence truck/bus boxes remain on the same tall advertising sign at a fixed location across the full tracks"}
            for v, ids in STATIC_FALSE_TRACKS.items()],
        "reviewed_class_remaps": remaps,
        "reviewed_suppressions": suppressions,
        "expected_track_id_remaps": remap_count,
        "expected_class_and_id_corrections": correction_count,
        "expected_removed_rows": suppression_count,
        "expected_output_box_count": expected_output,
        "expected_changed_video_frame_pairs": len(changed),
        "review_summary": "3-frame source sequences reviewed for all 10 persistent same-vehicle pairs in 7 videos. NEU001 bus267/truck988 are the same stationary advertising-sign false positive and were confirmed across both track spans. The shorter or less stable duplicate is suppressed; non-overlap detections are remapped to the longer continuous keeper.",
        "uncertain_pairs_held": ["bicycle/motorcycle pairs", "motorcycle/person rider candidates", "class conflicts whose body type remains ambiguous"],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pairs": len(pair_summaries), "videos": len({p['video'] for p in pair_summaries}),
                      "id_remaps": remap_count, "class_corrections": correction_count,
                      "removed_rows": suppression_count, "output_boxes": expected_output,
                      "changed_video_frame_pairs": len(changed), "decision": str(OUT)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
