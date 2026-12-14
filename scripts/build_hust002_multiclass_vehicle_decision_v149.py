"""Build exact V149 repair for a reviewed three-class alias of one MPV."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v148"
OUT = ROOT / "gap_redetection_review" / "multiclass_vehicle_decision_v149.json"
VIDEO = "hust_002"
KEEPER_ID = 394
ALIAS_ID = 2768
REPAIR = "reviewed_multiclass_mpv_merge_v149"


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
    path = SOURCE / f"{VIDEO}.jsonl"
    tracks = defaultdict(dict)
    for frame, line in enumerate(path.open(encoding="utf-8")):
        record = json.loads(line)
        if int(record["canonical_frame_index"]) != frame:
            raise AssertionError(f"Noncanonical frame: {VIDEO}:{frame}")
        for row in record["detections"]:
            if row.get("track_id") in {KEEPER_ID, ALIAS_ID}:
                tracks[row["track_id"]][frame] = row

    keeper, alias = tracks[KEEPER_ID], tracks[ALIAS_ID]
    if not keeper or not alias:
        raise AssertionError("Reviewed MPV tracks are missing from V148")
    if any(row["class"] != "bus" for row in keeper.values()):
        raise AssertionError("V148 keeper 394 is not consistently bus")
    if any(row["class"] != "car" for row in alias.values()):
        raise AssertionError("Alias 2768 is not consistently car")
    common = sorted(set(keeper) & set(alias))
    if len(common) < 3:
        raise AssertionError(f"Expected recurrent car/bus co-detections, found {common}")
    overlaps = {frame: iou(keeper[frame]["xyxy"], alias[frame]["xyxy"]) for frame in common}
    if min(overlaps.values()) < 0.90:
        raise AssertionError(f"Same-vehicle overlap is not sufficiently strong: {overlaps}")

    remaps = []
    suppressions = []
    changed = set()
    corrections = 0
    id_remaps = 0
    for frame, row in keeper.items():
        remaps.append({"video": VIDEO, "frame": frame, "from_class": row["class"],
                       "to_class": "car", "from_id": KEEPER_ID, "to_id": KEEPER_ID,
                       "exact_xyxy": row["xyxy"], "track_repair": REPAIR})
        corrections += row["class"] != "car"
        changed.add((VIDEO, frame))
    for frame, row in alias.items():
        if frame in overlaps:
            suppressions.append({"video": VIDEO, "frame": frame, "class": row["class"],
                                 "track_id": ALIAS_ID, "exact_xyxy": row["xyxy"],
                                 "reason": "near-identical box duplicates the longer same-vehicle track"})
        else:
            remaps.append({"video": VIDEO, "frame": frame, "from_class": row["class"],
                           "to_class": "car", "from_id": ALIAS_ID, "to_id": KEEPER_ID,
                           "exact_xyxy": row["xyxy"], "track_repair": REPAIR})
            id_remaps += 1
        changed.add((VIDEO, frame))

    decision = {
        "source_version": 148, "target_version": 149,
        "method": "merge recurrent high-IoU cross-class tracks for the same passenger MPV; choose car per annotation guideline and retain the longer ID",
        "reviewed_track_merge": {
            "video": VIDEO, "keeper_id": KEEPER_ID, "keeper_class_before": "bus",
            "alias_id": ALIAS_ID, "alias_class": "car", "target_id": KEEPER_ID,
            "target_class": "car", "keeper_observations": len(keeper),
            "alias_observations": len(alias), "co_present_frames": common,
            "coframe_ious": {str(frame): round(value, 6) for frame, value in overlaps.items()},
            "source_review": "three sampled source frames show the same white passenger MPV moving continuously; a third bus-class box on the same vehicle is also coincident at f726-727. Per annotation guideline, passenger vans/MPVs are car.",
            "visual_reference": "near_identical_box_pairs_v147_review/page_03.jpg",
        },
        "reviewed_class_remaps": remaps,
        "reviewed_suppressions": suppressions,
        "expected_track_id_remaps": id_remaps,
        "expected_class_and_id_corrections": corrections,
        "expected_removed_rows": len(suppressions),
        "expected_output_box_count": 2_164_296 - len(suppressions),
        "expected_changed_video_frame_pairs": len(changed),
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"keeper_observations": len(keeper), "alias_observations": len(alias),
                      "co_present_frames": common, "coframe_ious": overlaps,
                      "id_remaps": id_remaps, "class_corrections": corrections,
                      "removed_rows": len(suppressions), "output_boxes": decision["expected_output_box_count"],
                      "changed_video_frame_pairs": len(changed), "decision": str(OUT)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
