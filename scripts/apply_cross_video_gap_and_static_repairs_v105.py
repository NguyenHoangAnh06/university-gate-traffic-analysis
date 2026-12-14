"""Apply four source-verified ID-gap repairs and two fixed-sign false tracks."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v104"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v105"

# Full alternate lifetimes inspected against source imagery and checked for any
# same-frame co-detections. Lifecycle sheets are in the neighboring folder.
MERGES = [
    {"video": "vutm_002", "class": "motorcycle", "from_id": 10771, "to_id": 7855, "count": 58, "first": 323, "last": 393, "bridge": [370, 395]},
    {"video": "hust_002", "class": "motorcycle", "from_id": 12937, "to_id": 14413, "count": 124, "first": 1232, "last": 1378, "bridge": [1366, 1380]},
    {"video": "neu_002", "class": "person", "from_id": 35106, "to_id": 36528, "count": 28, "first": 538, "last": 580, "bridge": [568, 581]},
    {"video": "vutm_001", "class": "person", "from_id": 81162, "to_id": 77946, "count": 9, "first": 1586, "last": 1594, "bridge": [1584, 1595]},
]

# All observations in each short track were inspected at their canonical 10 FPS
# frame and target a fixed sign support, not a person.
REMOVALS = [
    {"video": "hust_003", "class": "person", "track_id": 8436, "frames": [235, 236, 237], "reason": "fixed red/white sign support behind the tree"},
    {"video": "hust_003", "class": "person", "track_id": 38754, "frames": [1322, 1323, 1324, 1325, 1326], "reason": "fixed roadside sign/fixture support behind the tree"},
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise RuntimeError(f"Expected 13 source videos, got {len(paths)}")
    OUTPUT.mkdir(parents=True)

    merges_by_video = defaultdict(list)
    removals_by_video = defaultdict(list)
    for item in MERGES:
        merges_by_video[item["video"]].append(item)
    for item in REMOVALS:
        removals_by_video[item["video"]].append(item)

    videos = frames = input_boxes = output_boxes = changed = removed = 0
    merge_frames = defaultdict(list)
    removed_frames = defaultdict(list)
    for source_path in paths:
        video = source_path.stem
        videos += 1
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise RuntimeError(f"Noncanonical frame at {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                tids = [r.get("track_id") for r in rows]
                for merge in merges_by_video[video]:
                    if merge["from_id"] in tids and merge["to_id"] in tids:
                        raise RuntimeError(f"Same-frame ID collision before merge at {video}:{frame_index}: {merge}")
                    if tids.count(merge["from_id"]) > 1 or tids.count(merge["to_id"]) > 1:
                        raise RuntimeError(f"Repeated ID within frame before merge at {video}:{frame_index}: {merge}")

                kept = []
                removals_seen = set()
                merges_seen = set()
                for row in rows:
                    removal = next((x for x in removals_by_video[video] if row.get("track_id") == x["track_id"]), None)
                    if removal is not None:
                        if row.get("class") != removal["class"] or frame_index not in removal["frames"]:
                            raise RuntimeError(f"Unexpected removal source at {video}:{frame_index}")
                        if removal["track_id"] in removals_seen:
                            raise RuntimeError(f"Repeated false track box in frame {video}:{frame_index}")
                        if row.get("rider_vehicle_track_id") is not None or row.get("bicycle_rider_track_id") is not None:
                            raise RuntimeError(f"Refusing to remove a linked person track: {video}:{frame_index}")
                        removals_seen.add(removal["track_id"])
                        removed_frames[(video, removal["track_id"])].append(frame_index)
                        removed += 1
                        continue

                    merge = next((x for x in merges_by_video[video] if row.get("track_id") == x["from_id"]), None)
                    if merge is not None:
                        if row.get("class") != merge["class"]:
                            raise RuntimeError(f"Unexpected merge class at {video}:{frame_index}: {row}")
                        if merge["from_id"] in merges_seen:
                            raise RuntimeError(f"Repeated source ID in frame {video}:{frame_index}")
                        merges_seen.add(merge["from_id"])
                        row["track_id"] = merge["to_id"]
                        merge_frames[(video, merge["from_id"])].append(frame_index)
                        changed += 1
                    kept.append(row)

                for merge in merges_by_video[video]:
                    if sum(r.get("track_id") == merge["to_id"] for r in kept) > 1:
                        raise RuntimeError(f"Duplicate canonical ID after merge at {video}:{frame_index}")
                record["detections"] = kept
                output_boxes += len(kept)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if (videos, frames, input_boxes) != (13, 26667, 2174238):
        raise RuntimeError(f"Unexpected source totals: {videos=} {frames=} {input_boxes=}")
    if changed != sum(x["count"] for x in MERGES) or removed != 8:
        raise RuntimeError(f"Unexpected edits: {changed=} {removed=}")
    for merge in MERGES:
        actual = merge_frames[(merge["video"], merge["from_id"])]
        if len(actual) != merge["count"] or actual[0] != merge["first"] or actual[-1] != merge["last"]:
            raise RuntimeError(f"Unexpected source ID lifetime for {merge}: {len(actual)} rows")
    for item in REMOVALS:
        if removed_frames[(item["video"], item["track_id"])] != item["frames"]:
            raise RuntimeError(f"Unexpected reviewed false-track frames for {item}")

    audit = {
        "status": "created_pending_integrity_audit",
        "version": 105,
        "parent_version": 104,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "merged_track_id_observations": changed,
        "removed_false_positive_observations": removed,
        "merges": [dict(x, changed_frames=merge_frames[(x["video"], x["from_id"])]) for x in MERGES],
        "removals": [dict(x, removed_frames=removed_frames[(x["video"], x["track_id"])]) for x in REMOVALS],
        "evidence": {
            "source_verified_lifecycle_review": "gap_redetection_review/high_coverage_reacquisition_v99/top15_lifecycle_source_review/",
            "new_full_lifetime_sheets": [
                "gap_redetection_review/high_coverage_reacquisition_v99/top15_lifecycle_source_review/vutm_002_10771_to_7855.jpg",
                "gap_redetection_review/high_coverage_reacquisition_v99/top15_lifecycle_source_review/hust_002_12937_to_14413.jpg",
                "gap_redetection_review/high_coverage_reacquisition_v99/top15_lifecycle_source_review/neu_002_35106_to_36528.jpg",
                "gap_redetection_review/high_coverage_reacquisition_v99/top15_lifecycle_source_review/vutm_001_81162_to_77946.jpg",
            ],
            "fixed_sign_review": "gap_redetection_review/short_track_furniture_scan_v102/",
        },
        "notes": "Four exact-source ID handoffs were remapped. Two short person tracks on fixed sign supports in HUST_003 were removed. All boxes and confidences for retained rows are unchanged; uncertain HUCE_002 pair 44898/46332 was deliberately held.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"videos": videos, "frames": frames, "input_boxes": input_boxes,
                      "output_boxes": output_boxes, "merged": changed, "removed": removed}, ensure_ascii=False))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
